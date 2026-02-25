"""
Hand-Gesture Controlled Map Viewer - Futuristic Display Prototype
Uses webcam + MediaPipe to control an interactive map with hand gestures.

Supports QGIS exports: GeoTIFF, PNG, JPG, TIFF, GeoJSON, MBTiles, OSM tiles
Gestures: Pinch zoom, swipe pan, two-hand rotation, fist tilt, point cursor
"""

import cv2
import mediapipe as mp
import numpy as np
import math
import time
import os
import sys
import argparse
import json
import sqlite3
import urllib.request
from collections import OrderedDict


# ═══════════════════════════════════════════════════════════════════════════════
#  MediaPipe Initialization
# ═══════════════════════════════════════════════════════════════════════════════

mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands_detector = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.7,
    min_tracking_confidence=0.5
)


# ═══════════════════════════════════════════════════════════════════════════════
#  Display & Gesture Configuration
# ═══════════════════════════════════════════════════════════════════════════════

UI_WIDTH = 1280
UI_HEIGHT = 720

# Futuristic Neon Color Palette (BGR)
C_CYAN       = (255, 230, 0)
C_GREEN      = (0, 255, 100)
C_BLUE       = (255, 100, 0)
C_MAGENTA    = (200, 0, 255)
C_ORANGE     = (0, 160, 255)
C_RED        = (60, 60, 255)
C_WHITE      = (240, 240, 240)
C_DIM        = (100, 100, 100)
C_DARK       = (15, 15, 20)
C_PANEL      = (25, 28, 32)
C_GRID       = (50, 45, 25)
C_CURSOR     = (0, 255, 200)
C_ACCENT     = (255, 200, 0)

# Gesture thresholds and sensitivities
PAN_SENSITIVITY    = 2.5
ZOOM_SENSITIVITY   = 0.015
ROTATE_SENSITIVITY = 0.8
TILT_SENSITIVITY   = 0.4
SMOOTHING          = 0.18
CLICK_COOLDOWN     = 0.4


# ═══════════════════════════════════════════════════════════════════════════════
#  MapState - View State Management
# ═══════════════════════════════════════════════════════════════════════════════

class MapState:
    """Tracks current map view: center position, zoom, rotation, and tilt.
    Uses smooth interpolation between target and current values."""

    def __init__(self, map_width, map_height):
        self.map_width = map_width
        self.map_height = map_height
        # Current view state (smoothed)
        self.cx = map_width / 2.0
        self.cy = map_height / 2.0
        self.zoom = 0.3
        self.rotation = 0.0
        self.tilt = 0.0
        # Target state (raw gesture input)
        self.t_cx = self.cx
        self.t_cy = self.cy
        self.t_zoom = self.zoom
        self.t_rotation = self.rotation
        self.t_tilt = self.tilt
        # Limits
        self.min_zoom = 0.05
        self.max_zoom = 15.0
        self.max_tilt = 55.0

    def pan(self, dx, dy):
        """Pan the map. Accounts for current rotation so movement feels natural."""
        scale = PAN_SENSITIVITY / max(self.zoom, 0.01)
        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        self.t_cx += (dx * cos_r + dy * sin_r) * scale
        self.t_cy += (-dx * sin_r + dy * cos_r) * scale

    def zoom_by(self, factor):
        self.t_zoom = np.clip(
            self.t_zoom * (1.0 + factor), self.min_zoom, self.max_zoom
        )

    def rotate_by(self, angle_deg):
        self.t_rotation += angle_deg * ROTATE_SENSITIVITY

    def tilt_by(self, delta):
        self.t_tilt = np.clip(
            self.t_tilt + delta * TILT_SENSITIVITY, 0, self.max_tilt
        )

    def reset(self):
        self.t_cx = self.map_width / 2.0
        self.t_cy = self.map_height / 2.0
        self.t_zoom = 0.3
        self.t_rotation = 0.0
        self.t_tilt = 0.0

    def update(self):
        """Smooth interpolation toward target values."""
        s = SMOOTHING
        self.cx += (self.t_cx - self.cx) * s
        self.cy += (self.t_cy - self.cy) * s
        self.zoom += (self.t_zoom - self.zoom) * s
        self.rotation += (self.t_rotation - self.rotation) * s
        self.tilt += (self.t_tilt - self.tilt) * s

    def get_transform(self):
        """Build 2x3 affine matrix: map coordinates -> screen coordinates."""
        M = cv2.getRotationMatrix2D(
            (self.cx, self.cy), -self.rotation, self.zoom
        )
        M[0, 2] += UI_WIDTH / 2 - self.cx
        M[1, 2] += UI_HEIGHT / 2 - self.cy
        return M


# ═══════════════════════════════════════════════════════════════════════════════
#  GestureEngine - Hand Gesture Recognition
# ═══════════════════════════════════════════════════════════════════════════════

class GestureEngine:
    """Detects and classifies hand gestures, translating them to map commands.

    Single hand:
        open palm + move  -> pan / swipe
        point (index)     -> cursor mode
        pinch             -> click / select
        fist + move       -> tilt perspective

    Two hands:
        spread / contract -> zoom in / out
        angle change      -> rotate view
    """

    def __init__(self):
        self.prev_palms = {}           # hand_idx -> (x, y)
        self.prev_two_hand_dist = None
        self.prev_two_hand_angle = None
        self.gesture_name = "IDLE"
        self.cursor_pos = None
        self.prev_pinch = False
        self.last_click_time = 0
        self.hand_poses = []

    # ── Helpers ───────────────────────────────────────────────────────────

    @staticmethod
    def _finger_extended(lm, finger):
        """Check if a finger is extended.
        finger: 0=thumb, 1=index, 2=middle, 3=ring, 4=pinky"""
        tips = [4, 8, 12, 16, 20]
        pips = [3, 6, 10, 14, 18]
        tip = lm.landmark[tips[finger]]
        pip_j = lm.landmark[pips[finger]]
        if finger == 0:
            wrist = lm.landmark[0]
            return abs(tip.x - wrist.x) > abs(pip_j.x - wrist.x)
        return tip.y < pip_j.y

    def _count_fingers(self, lm):
        return sum(1 for i in range(5) if self._finger_extended(lm, i))

    def _classify_pose(self, lm):
        """Classify hand into: open, point, pinch, fist, other."""
        fingers = self._count_fingers(lm)
        index_ext = self._finger_extended(lm, 1)
        thumb_tip = lm.landmark[4]
        index_tip = lm.landmark[8]
        pinch_dist = math.sqrt(
            (thumb_tip.x - index_tip.x) ** 2
            + (thumb_tip.y - index_tip.y) ** 2
        )
        if pinch_dist < 0.06:
            return "pinch"
        if fingers >= 4:
            return "open"
        if fingers <= 1 and not index_ext:
            return "fist"
        if index_ext and fingers <= 2:
            return "point"
        return "other"

    @staticmethod
    def _palm_center(lm):
        """Normalized palm centre (average of wrist + base knuckles)."""
        indices = [0, 5, 9, 13, 17]
        x = sum(lm.landmark[i].x for i in indices) / len(indices)
        y = sum(lm.landmark[i].y for i in indices) / len(indices)
        return x, y

    @staticmethod
    def _to_screen(nx, ny):
        """Normalized coords -> screen coords (mirror-flipped)."""
        sx = int((1 - nx) * UI_WIDTH)
        sy = int(ny * UI_HEIGHT)
        return np.clip(sx, 0, UI_WIDTH - 1), np.clip(sy, 0, UI_HEIGHT - 1)

    # ── Main processing ──────────────────────────────────────────────────

    def process(self, results, cam_w, cam_h):
        """Process a frame of hand detection results.
        Returns a command dict consumed by the main loop."""
        cmd = {
            "pan_dx": 0, "pan_dy": 0,
            "zoom_delta": 0,
            "rotate_delta": 0,
            "tilt_delta": 0,
            "cursor": None,
            "click": False,
            "gesture": "IDLE",
            "detail": "",
            "hands": [],
        }
        self.hand_poses = []

        if not results.multi_hand_landmarks:
            self.prev_palms = {}
            self.prev_two_hand_dist = None
            self.prev_two_hand_angle = None
            self.prev_pinch = False
            self.gesture_name = "NO HANDS"
            cmd["gesture"] = self.gesture_name
            return cmd

        hands_data = results.multi_hand_landmarks
        num_hands = len(hands_data)

        poses, palms = [], []
        for i, lm in enumerate(hands_data):
            pose = self._classify_pose(lm)
            poses.append(pose)
            pnx, pny = self._palm_center(lm)
            psx, psy = self._to_screen(pnx, pny)
            palms.append((psx, psy, pnx, pny))
            cmd["hands"].append({
                "pose": pose,
                "screen_pos": (psx, psy),
                "landmarks": lm,
            })
        self.hand_poses = poses

        # ── Two-hand gestures (zoom / rotate) ───────────────────────────
        if num_hands >= 2:
            p1, p2 = palms[0], palms[1]
            dist = math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
            angle = math.degrees(
                math.atan2(p2[1] - p1[1], p2[0] - p1[0])
            )

            if self.prev_two_hand_dist is not None:
                cmd["zoom_delta"] = (
                    (dist - self.prev_two_hand_dist) * ZOOM_SENSITIVITY
                )
            if self.prev_two_hand_angle is not None:
                ad = angle - self.prev_two_hand_angle
                if ad > 180:
                    ad -= 360
                if ad < -180:
                    ad += 360
                cmd["rotate_delta"] = ad

            self.prev_two_hand_dist = dist
            self.prev_two_hand_angle = angle

            if abs(cmd["zoom_delta"]) > abs(cmd["rotate_delta"] * 0.02):
                self.gesture_name = "ZOOM"
                direction = "IN" if cmd["zoom_delta"] > 0 else "OUT"
                cmd["detail"] = f"{direction} {abs(cmd['zoom_delta']):.2f}"
            else:
                self.gesture_name = "ROTATE"
                cmd["detail"] = f"{cmd['rotate_delta']:+.1f} deg"
            cmd["gesture"] = self.gesture_name
            # keep prev_palms updated for potential single-hand fallback
            self.prev_palms = {
                i: (palms[i][0], palms[i][1]) for i in range(num_hands)
            }
            return cmd

        # ── Single-hand gestures ─────────────────────────────────────────
        self.prev_two_hand_dist = None
        self.prev_two_hand_angle = None

        pose = poses[0]
        lm = hands_data[0]
        palm_sx, palm_sy = palms[0][0], palms[0][1]

        if pose == "open":
            if 0 in self.prev_palms:
                prev_x, prev_y = self.prev_palms[0]
                dx = palm_sx - prev_x
                dy = palm_sy - prev_y
                if abs(dx) > 2 or abs(dy) > 2:
                    cmd["pan_dx"] = -dx
                    cmd["pan_dy"] = -dy
                    self.gesture_name = "PAN"
                    cmd["detail"] = f"dx:{dx:+.0f} dy:{dy:+.0f}"
                else:
                    self.gesture_name = "READY"
            else:
                self.gesture_name = "READY"

        elif pose == "point":
            index_tip = lm.landmark[8]
            cx, cy = self._to_screen(index_tip.x, index_tip.y)
            cmd["cursor"] = (cx, cy)
            self.cursor_pos = (cx, cy)
            self.gesture_name = "POINT"
            cmd["detail"] = f"({cx}, {cy})"

        elif pose == "pinch":
            index_tip = lm.landmark[8]
            cx, cy = self._to_screen(index_tip.x, index_tip.y)
            cmd["cursor"] = (cx, cy)
            self.cursor_pos = (cx, cy)
            now = time.time()
            if not self.prev_pinch and now - self.last_click_time > CLICK_COOLDOWN:
                cmd["click"] = True
                self.last_click_time = now
            self.gesture_name = "SELECT"
            cmd["detail"] = "CLICK!" if cmd["click"] else "hold"

        elif pose == "fist":
            if 0 in self.prev_palms:
                prev_y = self.prev_palms[0][1]
                dy = palm_sy - prev_y
                if abs(dy) > 3:
                    cmd["tilt_delta"] = dy
                    self.gesture_name = "TILT"
                    cmd["detail"] = "DOWN" if dy > 0 else "UP"
                else:
                    self.gesture_name = "TILT READY"
            else:
                self.gesture_name = "TILT READY"
        else:
            self.gesture_name = "IDLE"

        self.prev_pinch = pose == "pinch"
        self.prev_palms = {0: (palm_sx, palm_sy)}
        cmd["gesture"] = self.gesture_name
        return cmd


# ═══════════════════════════════════════════════════════════════════════════════
#  Map Generation & Loading
# ═══════════════════════════════════════════════════════════════════════════════

def _multi_octave_noise(width, height, octaves=6, seed=42):
    """Generate multi-octave smooth noise for terrain heightmap."""
    rng = np.random.RandomState(seed)
    result = np.zeros((height, width), dtype=np.float32)
    amplitude = 1.0
    for i in range(octaves):
        freq = max(2, int(8 * (2 ** i)))
        gw = min(freq, width)
        gh = min(freq, height)
        grid = rng.rand(gh, gw).astype(np.float32)
        layer = cv2.resize(grid, (width, height), interpolation=cv2.INTER_CUBIC)
        result += layer * amplitude
        amplitude *= 0.5
    lo, hi = result.min(), result.max()
    return (result - lo) / (hi - lo + 1e-8)


def generate_demo_map(size=3072):
    """Generate a procedural satellite-style terrain map for demo mode."""
    print(f"Generating demo map ({size}x{size}) ...")
    t0 = time.time()

    terrain = _multi_octave_noise(size, size, octaves=7, seed=12345)
    map_img = np.zeros((size, size, 3), dtype=np.uint8)

    # Elevation colour bands (lo, hi, BGR colour)
    bands = [
        (0.00, 0.30, (150, 100, 30)),    # deep water
        (0.30, 0.38, (170, 130, 50)),     # shallow water
        (0.38, 0.42, (130, 200, 210)),    # beach / sand
        (0.42, 0.52, (50, 150, 60)),      # lowland grass
        (0.52, 0.62, (40, 120, 45)),      # forest
        (0.62, 0.72, (35, 90, 35)),       # dense forest
        (0.72, 0.80, (90, 100, 110)),     # rocky highland
        (0.80, 0.88, (140, 140, 150)),    # mountain
        (0.88, 1.01, (230, 235, 245)),    # snow
    ]
    for lo, hi, color in bands:
        mask = (terrain >= lo) & (terrain < hi)
        t_local = (terrain[mask] - lo) / (hi - lo + 1e-8)
        for c in range(3):
            map_img[:, :, c][mask] = np.clip(
                color[c] + (t_local * 20 - 10), 0, 255
            ).astype(np.uint8)

    # Coordinate grid
    spacing = size // 16
    for i in range(0, size, spacing):
        cv2.line(map_img, (i, 0), (i, size - 1), (80, 70, 50), 1)
        cv2.line(map_img, (0, i), (size - 1, i), (80, 70, 50), 1)
        lat = 90.0 - (i / size) * 180.0
        lon = -180.0 + (i / size) * 360.0
        cv2.putText(map_img, f"{lat:.0f}", (i + 4, 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 180), 1)
        cv2.putText(map_img, f"{lon:.0f}", (4, i + 18),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (200, 200, 180), 1)

    # Road-like features (edge detection on terrain)
    road_mask = (terrain > 0.42) & (terrain < 0.65)
    terrain_u8 = (terrain * 255).astype(np.uint8)
    edges = cv2.Canny(terrain_u8, 80, 160)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    road_pixels = (edges > 0) & road_mask
    map_img[road_pixels] = [60, 60, 80]

    # City markers at flat coastal areas
    rng = np.random.RandomState(999)
    city_positions = []
    for _ in range(50):
        cx, cy = rng.randint(100, size - 100), rng.randint(100, size - 100)
        if 0.40 < terrain[cy, cx] < 0.50:
            city_positions.append((cx, cy))
            bs = rng.randint(8, 25)
            cv2.rectangle(map_img, (cx - bs, cy - bs), (cx + bs, cy + bs),
                          (80, 80, 100), -1)
            cv2.rectangle(map_img, (cx - bs, cy - bs), (cx + bs, cy + bs),
                          (100, 100, 120), 1)

    names = [
        "Neo Tokyo", "Cyber Seoul", "Port Nova", "Arcadia", "Zenith",
        "Atlas Bay", "Quantum City", "Nexus Point", "Echo Harbor", "Prism",
        "Lumina", "Starfall", "Helix", "Meridian", "Onyx Gate",
    ]
    for i, (cx, cy) in enumerate(city_positions[:len(names)]):
        cv2.putText(map_img, names[i], (cx + 12, cy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 220), 1)
        cv2.circle(map_img, (cx, cy), 5, (0, 200, 255), -1)

    print(f"Demo map generated in {time.time() - t0:.1f}s")
    return map_img


def load_map_image(filepath):
    """Load a raster map image (PNG, JPG, TIFF, GeoTIFF).
    Large images are downscaled for interactive performance."""
    if not os.path.exists(filepath):
        print(f"Error: file not found: {filepath}")
        return None
    img = cv2.imread(filepath, cv2.IMREAD_COLOR)
    if img is None:
        print(f"Error: could not read image: {filepath}")
        return None
    MAX_DIM = 8192
    h, w = img.shape[:2]
    if max(h, w) > MAX_DIM:
        scale = MAX_DIM / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)),
                         interpolation=cv2.INTER_AREA)
        print(f"  Resized to {img.shape[1]}x{img.shape[0]} for performance")
    print(f"Loaded map image: {filepath} ({img.shape[1]}x{img.shape[0]})")
    return img


def load_geojson_map(filepath, width=3072, height=3072):
    """Parse a GeoJSON file and render its geometries onto a map image."""
    if not os.path.exists(filepath):
        print(f"Error: file not found: {filepath}")
        return None

    with open(filepath, "r") as f:
        data = json.load(f)

    coords_list = []

    def _extract(geometry):
        gtype = geometry.get("type", "")
        coords = geometry.get("coordinates", [])
        if gtype == "Point":
            coords_list.append(coords)
        elif gtype in ("LineString", "MultiPoint"):
            coords_list.extend(coords)
        elif gtype in ("Polygon", "MultiLineString"):
            for ring in coords:
                coords_list.extend(ring)
        elif gtype == "MultiPolygon":
            for polygon in coords:
                for ring in polygon:
                    coords_list.extend(ring)
        elif gtype == "GeometryCollection":
            for g in geometry.get("geometries", []):
                _extract(g)

    features = data.get("features", [data]) if "features" in data else [data]
    for feat in features:
        geom = feat.get("geometry", feat)
        if geom and "type" in geom:
            _extract(geom)

    if not coords_list:
        print("No coordinates found in GeoJSON")
        return None

    all_coords = np.array(coords_list)
    min_lon, min_lat = all_coords.min(axis=0)[:2]
    max_lon, max_lat = all_coords.max(axis=0)[:2]

    lon_range = max(max_lon - min_lon, 0.001) * 1.1
    lat_range = max(max_lat - min_lat, 0.001) * 1.1
    mid_lon = (min_lon + max_lon) / 2
    mid_lat = (min_lat + max_lat) / 2
    min_lon = mid_lon - lon_range / 2
    max_lon = mid_lon + lon_range / 2
    min_lat = mid_lat - lat_range / 2
    max_lat = mid_lat + lat_range / 2

    def to_px(lon, lat):
        x = int((lon - min_lon) / lon_range * (width - 1))
        y = int((1 - (lat - min_lat) / lat_range) * (height - 1))
        return x, y

    map_img = np.full((height, width, 3), (25, 25, 30), dtype=np.uint8)

    # Grid
    for i in range(20):
        t = i / 19
        lon = min_lon + t * lon_range
        lat = min_lat + t * lat_range
        px, _ = to_px(lon, min_lat)
        _, py = to_px(min_lon, lat)
        cv2.line(map_img, (px, 0), (px, height - 1), (40, 40, 45), 1)
        cv2.line(map_img, (0, py), (width - 1, py), (40, 40, 45), 1)
        cv2.putText(map_img, f"{lon:.2f}", (px + 2, height - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (80, 80, 90), 1)
        cv2.putText(map_img, f"{lat:.2f}", (3, py - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (80, 80, 90), 1)

    palette = [
        (255, 200, 0), (0, 255, 150), (200, 100, 255),
        (0, 200, 255), (255, 100, 100), (150, 255, 0),
    ]

    for fi, feat in enumerate(features):
        geom = feat.get("geometry", feat)
        if not geom or "type" not in geom:
            continue
        color = palette[fi % len(palette)]
        gtype = geom["type"]
        coords = geom["coordinates"]

        if gtype == "Point":
            px, py = to_px(coords[0], coords[1])
            cv2.circle(map_img, (px, py), 6, color, -1)
            cv2.circle(map_img, (px, py), 8, C_WHITE, 1)

        elif gtype == "LineString":
            pts = [to_px(c[0], c[1]) for c in coords]
            for j in range(len(pts) - 1):
                cv2.line(map_img, pts[j], pts[j + 1], color, 2)

        elif gtype == "Polygon":
            for ring in coords:
                pts = np.array([to_px(c[0], c[1]) for c in ring], np.int32)
                cv2.fillPoly(map_img, [pts],
                             tuple(c // 3 for c in color))
                cv2.polylines(map_img, [pts], True, color, 2)

        elif gtype == "MultiPolygon":
            for polygon in coords:
                for ring in polygon:
                    pts = np.array([to_px(c[0], c[1]) for c in ring],
                                   np.int32)
                    cv2.fillPoly(map_img, [pts],
                                 tuple(c // 3 for c in color))
                    cv2.polylines(map_img, [pts], True, color, 2)

        elif gtype == "MultiLineString":
            for line in coords:
                pts = [to_px(c[0], c[1]) for c in line]
                for j in range(len(pts) - 1):
                    cv2.line(map_img, pts[j], pts[j + 1], color, 2)

        elif gtype == "MultiPoint":
            for pt in coords:
                px, py = to_px(pt[0], pt[1])
                cv2.circle(map_img, (px, py), 5, color, -1)

        # Feature label
        props = feat.get("properties", {})
        name = (props.get("name") or props.get("NAME")
                or props.get("label", ""))
        if name:
            if gtype == "Point":
                lx, ly = to_px(coords[0], coords[1])
            else:
                flat = coords
                if gtype == "Polygon":
                    flat = coords[0]
                elif gtype == "MultiPolygon":
                    flat = coords[0][0]
                elif gtype in ("MultiLineString", "MultiPoint"):
                    flat = coords[0] if coords else [[0, 0]]
                if isinstance(flat[0], (list, tuple)):
                    xs = [c[0] for c in flat]
                    ys = [c[1] for c in flat]
                    lx, ly = to_px(sum(xs) / len(xs), sum(ys) / len(ys))
                else:
                    lx, ly = to_px(flat[0], flat[1])
            cv2.putText(map_img, str(name), (lx + 8, ly - 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (220, 220, 230), 1)

    print(f"Rendered GeoJSON: {filepath} ({len(features)} features)")
    return map_img


def load_mbtiles_map(filepath, target_zoom=None):
    """Load tiles from an MBTiles file and composite into one image."""
    if not os.path.exists(filepath):
        print(f"Error: file not found: {filepath}")
        return None

    conn = sqlite3.connect(filepath)
    cur = conn.cursor()

    cur.execute("SELECT DISTINCT zoom_level FROM tiles ORDER BY zoom_level")
    zooms = [r[0] for r in cur.fetchall()]
    if not zooms:
        print("No tiles found in MBTiles file")
        conn.close()
        return None

    z = (target_zoom if target_zoom in zooms
         else zooms[len(zooms) // 2])

    cur.execute(
        "SELECT MIN(tile_column), MAX(tile_column), "
        "MIN(tile_row), MAX(tile_row) "
        "FROM tiles WHERE zoom_level=?", (z,)
    )
    min_c, max_c, min_r, max_r = cur.fetchone()

    # Limit to 50x50 tiles max
    cols = min(max_c - min_c + 1, 50)
    rows = min(max_r - min_r + 1, 50)
    max_c = min_c + cols - 1
    max_r = min_r + rows - 1

    ts = 256
    img = np.full((rows * ts, cols * ts, 3), 30, dtype=np.uint8)
    loaded = 0

    cur.execute(
        "SELECT tile_column, tile_row, tile_data FROM tiles "
        "WHERE zoom_level=? AND tile_column BETWEEN ? AND ? "
        "AND tile_row BETWEEN ? AND ?",
        (z, min_c, max_c, min_r, max_r),
    )
    for col, row, data in cur:
        tile = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if tile is not None:
            px = (col - min_c) * ts
            py = (max_r - row) * ts          # TMS y-flip
            if (0 <= px < img.shape[1] - ts + 1
                    and 0 <= py < img.shape[0] - ts + 1):
                img[py:py + ts, px:px + ts] = tile[:ts, :ts]
                loaded += 1

    conn.close()
    print(f"MBTiles (zoom {z}): loaded {loaded} tiles, "
          f"composite {img.shape[1]}x{img.shape[0]}")
    return img


# ═══════════════════════════════════════════════════════════════════════════════
#  OSM Live Tile Source
# ═══════════════════════════════════════════════════════════════════════════════

class OSMTileSource:
    """Fetches and caches OpenStreetMap tiles for live map viewing."""

    def __init__(self, cache_size=256):
        self.cache = OrderedDict()
        self.cache_size = cache_size
        self.tile_size = 256
        self.center_lat = 35.6762       # default: Tokyo
        self.center_lon = 139.6503
        self.zoom_level = 4
        self.min_zoom = 1
        self.max_zoom = 18
        self._placeholder = self._make_placeholder()

    def _make_placeholder(self):
        t = np.full((self.tile_size, self.tile_size, 3),
                     (30, 30, 35), dtype=np.uint8)
        cv2.putText(t, "Loading...", (70, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 90), 1)
        cv2.rectangle(t, (0, 0), (255, 255), (50, 50, 55), 1)
        return t

    def _fetch_tile(self, z, x, y):
        key = (z, x, y)
        if key in self.cache:
            self.cache.move_to_end(key)
            return self.cache[key]
        try:
            url = f"https://tile.openstreetmap.org/{z}/{x}/{y}.png"
            req = urllib.request.Request(url, headers={
                "User-Agent": "HandGestureMapViewer/1.0 (prototype)"
            })
            resp = urllib.request.urlopen(req, timeout=3)
            arr = np.frombuffer(resp.read(), np.uint8)
            tile = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if tile is not None:
                self.cache[key] = tile
                if len(self.cache) > self.cache_size:
                    self.cache.popitem(last=False)
                return tile
        except Exception:
            pass
        return self._placeholder.copy()

    def _lat_lon_to_tile(self, lat, lon, z):
        n = 2 ** z
        x = int((lon + 180) / 360 * n)
        lat_r = math.radians(lat)
        y = int((1 - math.log(math.tan(lat_r) + 1 / math.cos(lat_r))
                 / math.pi) / 2 * n)
        return x, y

    def render_view(self, screen_w, screen_h):
        """Composite visible tiles into a screen-sized image."""
        z = self.zoom_level
        ts = self.tile_size
        cx, cy = self._lat_lon_to_tile(
            self.center_lat, self.center_lon, z
        )
        n = 2 ** z
        tiles_x = screen_w // ts + 3
        tiles_y = screen_h // ts + 3

        # Sub-tile offset for smooth panning
        x_frac = (self.center_lon + 180) / 360 * n - cx
        lat_r = math.radians(self.center_lat)
        y_frac = ((1 - math.log(math.tan(lat_r) + 1 / math.cos(lat_r))
                   / math.pi) / 2 * n - cy)
        off_x = int(x_frac * ts)
        off_y = int(y_frac * ts)

        comp_w = tiles_x * ts
        comp_h = tiles_y * ts
        comp = np.full((comp_h, comp_w, 3), (30, 30, 35), dtype=np.uint8)

        start_tx = cx - tiles_x // 2
        start_ty = cy - tiles_y // 2

        for dy in range(tiles_y):
            for dx in range(tiles_x):
                tx = (start_tx + dx) % n
                ty = start_ty + dy
                if ty < 0 or ty >= n:
                    continue
                tile = self._fetch_tile(z, tx, ty)
                px_pos = dx * ts
                py_pos = dy * ts
                h_t = min(ts, comp_h - py_pos)
                w_t = min(ts, comp_w - px_pos)
                if h_t > 0 and w_t > 0:
                    comp[py_pos:py_pos + h_t,
                         px_pos:px_pos + w_t] = tile[:h_t, :w_t]

        cx_px = (tiles_x // 2) * ts + off_x
        cy_px = (tiles_y // 2) * ts + off_y
        x1 = max(0, min(cx_px - screen_w // 2, comp_w - screen_w))
        y1 = max(0, min(cy_px - screen_h // 2, comp_h - screen_h))
        cropped = comp[y1:y1 + screen_h, x1:x1 + screen_w]

        if cropped.shape[:2] != (screen_h, screen_w):
            cropped = cv2.resize(cropped, (screen_w, screen_h))
        return cropped

    def pan(self, dx_px, dy_px):
        scale = 360.0 / (2 ** self.zoom_level * self.tile_size)
        self.center_lon = max(-180, min(180,
            self.center_lon + dx_px * scale))
        self.center_lat = max(-85, min(85,
            self.center_lat - dy_px * scale * 0.7))

    def zoom_in(self):
        if self.zoom_level < self.max_zoom:
            self.zoom_level += 1

    def zoom_out(self):
        if self.zoom_level > self.min_zoom:
            self.zoom_level -= 1


# ═══════════════════════════════════════════════════════════════════════════════
#  Map Rendering
# ═══════════════════════════════════════════════════════════════════════════════

def render_map_view(map_img, map_state):
    """Render the map through the current affine + perspective transform."""
    M = map_state.get_transform()
    view = cv2.warpAffine(
        map_img, M, (UI_WIDTH, UI_HEIGHT),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(15, 15, 20),
    )
    if map_state.tilt > 1.0:
        view = _apply_tilt(view, map_state.tilt)
    return view


def _apply_tilt(image, tilt_deg):
    """Perspective warp that simulates tilted 3-D viewing angle."""
    h, w = image.shape[:2]
    factor = tilt_deg / 90.0
    offset = int(w * factor * 0.25)
    y_shift = int(h * factor * 0.1)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [offset, y_shift],
        [w - offset, y_shift],
        [w, h],
        [0, h],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        image, M, (w, h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(15, 15, 20),
    )


# ═══════════════════════════════════════════════════════════════════════════════
#  Futuristic HUD Rendering
# ═══════════════════════════════════════════════════════════════════════════════

def _draw_scanlines(frame, intensity=8):
    """Subtle CRT scan-line overlay."""
    for y in range(0, UI_HEIGHT, 3):
        frame[y, :] = np.clip(
            frame[y, :].astype(np.int16) - intensity, 0, 255
        ).astype(np.uint8)


def _draw_corner_brackets(frame, x, y, w, h, color, size=15, thickness=2):
    """Sci-fi corner bracket decoration."""
    cv2.line(frame, (x, y), (x + size, y), color, thickness)
    cv2.line(frame, (x, y), (x, y + size), color, thickness)
    cv2.line(frame, (x + w, y), (x + w - size, y), color, thickness)
    cv2.line(frame, (x + w, y), (x + w, y + size), color, thickness)
    cv2.line(frame, (x, y + h), (x + size, y + h), color, thickness)
    cv2.line(frame, (x, y + h), (x, y + h - size), color, thickness)
    cv2.line(frame, (x + w, y + h), (x + w - size, y + h), color, thickness)
    cv2.line(frame, (x + w, y + h), (x + w, y + h - size), color, thickness)


def _draw_compass(frame, rotation, cx, cy, radius=40):
    """Animated compass rose that tracks map rotation."""
    cv2.circle(frame, (cx, cy), radius, C_CYAN, 1)
    cv2.circle(frame, (cx, cy), radius - 3, C_DIM, 1)

    for label, angle in [("N", 0), ("E", 90), ("S", 180), ("W", 270)]:
        rad = math.radians(angle - rotation)
        dx = int(math.sin(rad) * (radius - 12))
        dy = int(-math.cos(rad) * (radius - 12))
        color = C_RED if label == "N" else C_DIM
        cv2.putText(frame, label, (cx + dx - 5, cy + dy + 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    for angle in range(0, 360, 15):
        rad = math.radians(angle - rotation)
        inner_r = radius - 8 if angle % 45 == 0 else radius - 4
        x1 = int(cx + math.sin(rad) * inner_r)
        y1 = int(cy - math.cos(rad) * inner_r)
        x2 = int(cx + math.sin(rad) * radius)
        y2 = int(cy - math.cos(rad) * radius)
        cv2.line(frame, (x1, y1), (x2, y2),
                 C_CYAN if angle % 90 == 0 else C_DIM, 1)

    rad = math.radians(-rotation)
    px = int(cx + math.sin(rad) * (radius + 8))
    py = int(cy - math.cos(rad) * (radius + 8))
    cv2.circle(frame, (px, py), 3, C_RED, -1)


def _draw_minimap(frame, map_img, map_state, x, y, size=120):
    """Corner mini-map with current viewport indicator."""
    mini = cv2.resize(map_img, (size, size), interpolation=cv2.INTER_AREA)
    region = frame[y:y + size, x:x + size]
    if region.shape[:2] == (size, size):
        frame[y:y + size, x:x + size] = cv2.addWeighted(
            mini, 0.6, region, 0.4, 0
        )

    mw, mh = map_img.shape[1], map_img.shape[0]
    vw = UI_WIDTH / max(map_state.zoom, 0.01) / mw * size
    vh = UI_HEIGHT / max(map_state.zoom, 0.01) / mh * size
    vcx = map_state.cx / mw * size
    vcy = map_state.cy / mh * size
    rx1, ry1 = int(x + vcx - vw / 2), int(y + vcy - vh / 2)
    rx2, ry2 = int(x + vcx + vw / 2), int(y + vcy + vh / 2)
    cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), C_CYAN, 1)
    cv2.rectangle(frame, (x, y), (x + size, y + size), C_CYAN, 1)


def _draw_gesture_indicator(frame, gesture_name, detail, hands_info):
    """Left-bottom panel showing current gesture and hand skeleton."""
    gx, gy = 20, UI_HEIGHT - 110

    overlay = frame.copy()
    cv2.rectangle(overlay, (gx, gy), (gx + 200, gy + 70), C_PANEL, -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
    _draw_corner_brackets(frame, gx, gy, 200, 70, C_CYAN, 10, 1)

    color_map = {
        "PAN": C_GREEN, "ZOOM": C_ORANGE, "ROTATE": C_MAGENTA,
        "TILT": C_BLUE, "POINT": C_CYAN, "SELECT": C_RED,
        "READY": C_DIM, "IDLE": C_DIM, "NO HANDS": C_DIM,
        "TILT READY": C_DIM,
    }
    cv2.putText(frame, gesture_name, (gx + 10, gy + 28),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7,
                color_map.get(gesture_name, C_DIM), 2)
    if detail:
        cv2.putText(frame, detail, (gx + 10, gy + 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, C_DIM, 1)

    # Draw hand skeletons on the view
    for hand in hands_info:
        lm = hand.get("landmarks")
        if lm is None:
            continue
        for conn in mp_hands.HAND_CONNECTIONS:
            p1 = lm.landmark[conn[0]]
            p2 = lm.landmark[conn[1]]
            x1, y1 = int((1 - p1.x) * UI_WIDTH), int(p1.y * UI_HEIGHT)
            x2, y2 = int((1 - p2.x) * UI_WIDTH), int(p2.y * UI_HEIGHT)
            cv2.line(frame, (x1, y1), (x2, y2), C_CYAN, 1)
        for i in range(21):
            pt = lm.landmark[i]
            px = int((1 - pt.x) * UI_WIDTH)
            py_pt = int(pt.y * UI_HEIGHT)
            r = 4 if i in (4, 8, 12, 16, 20) else 2
            cv2.circle(frame, (px, py_pt), r, C_GREEN, -1)


def draw_hud(frame, map_state, gesture_cmd, fps, mode_name,
             osm_source=None, show_cam=False, cam_frame=None):
    """Draw the complete futuristic heads-up display."""
    t = time.time()

    _draw_scanlines(frame, 8)

    # ── Top bar ──────────────────────────────────────────────────────────
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (UI_WIDTH, 50), C_PANEL, -1)
    cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

    cv2.putText(frame, "GESTURE MAP VIEWER", (15, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, C_CYAN, 2)
    cv2.putText(frame, f"[{mode_name}]", (300, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, C_ORANGE, 1)

    fps_color = C_GREEN if fps > 20 else (C_ORANGE if fps > 10 else C_RED)
    cv2.putText(frame, f"FPS: {fps:.0f}", (UI_WIDTH - 120, 32),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, fps_color, 1)

    # ── Right panel: map data ────────────────────────────────────────────
    px, py = UI_WIDTH - 220, 65
    overlay = frame.copy()
    cv2.rectangle(overlay, (px, py), (UI_WIDTH - 10, py + 160), C_PANEL, -1)
    cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
    _draw_corner_brackets(frame, px, py, 210, 160, C_CYAN, 12, 1)

    cv2.putText(frame, "MAP DATA", (px + 10, py + 20),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, C_ACCENT, 1)

    if osm_source:
        lines = [
            f"LAT:  {osm_source.center_lat:.4f}",
            f"LON:  {osm_source.center_lon:.4f}",
            f"ZOOM: {osm_source.zoom_level}",
            f"MODE: LIVE TILES",
        ]
    else:
        lines = [
            f"X:    {map_state.cx:.0f}",
            f"Y:    {map_state.cy:.0f}",
            f"ZOOM: {map_state.zoom:.2f}x",
            f"ROT:  {map_state.rotation:.1f} deg",
            f"TILT: {map_state.tilt:.1f} deg",
        ]
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (px + 15, py + 42 + i * 24),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.42, C_WHITE, 1)

    # ── Compass ──────────────────────────────────────────────────────────
    _draw_compass(frame, map_state.rotation, UI_WIDTH - 70, UI_HEIGHT - 80)

    # ── Gesture indicator ────────────────────────────────────────────────
    _draw_gesture_indicator(
        frame, gesture_cmd["gesture"],
        gesture_cmd["detail"], gesture_cmd["hands"],
    )

    # ── Cursor crosshair ─────────────────────────────────────────────────
    cursor = gesture_cmd.get("cursor")
    if cursor:
        cx, cy = cursor
        s = 20
        cv2.line(frame, (cx - s, cy), (cx - 6, cy), C_CURSOR, 1)
        cv2.line(frame, (cx + 6, cy), (cx + s, cy), C_CURSOR, 1)
        cv2.line(frame, (cx, cy - s), (cx, cy - 6), C_CURSOR, 1)
        cv2.line(frame, (cx, cy + 6), (cx, cy + s), C_CURSOR, 1)
        cv2.circle(frame, (cx, cy), 4, C_CURSOR, -1)
        cv2.putText(frame, f"({cx},{cy})", (cx + 12, cy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, C_CURSOR, 1)

    # ── Camera preview ───────────────────────────────────────────────────
    if show_cam and cam_frame is not None:
        cam_small = cv2.resize(cam_frame, (160, 120))
        cam_small = cv2.flip(cam_small, 1)
        ry, rx = 60, 10
        region = frame[ry:ry + 120, rx:rx + 160]
        if region.shape[:2] == (120, 160):
            frame[ry:ry + 120, rx:rx + 160] = cv2.addWeighted(
                cam_small, 0.8, region, 0.2, 0
            )
        cv2.rectangle(frame, (rx, ry), (rx + 160, ry + 120), C_CYAN, 1)
        cv2.putText(frame, "CAM", (rx + 4, ry + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, C_CYAN, 1)

    # ── Bottom bar ───────────────────────────────────────────────────────
    by = UI_HEIGHT - 35
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, by), (UI_WIDTH, UI_HEIGHT), C_PANEL, -1)
    cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

    hints = ("OPEN PALM: Pan | TWO HANDS: Zoom/Rotate | "
             "FIST: Tilt | POINT: Cursor | PINCH: Select | "
             "Q: Quit  R: Reset  C: Camera  T: Tilt toggle")
    cv2.putText(frame, hints, (15, by + 22),
                cv2.FONT_HERSHEY_SIMPLEX, 0.35, C_DIM, 1)

    # Animated pulse dot
    pulse = int(abs(math.sin(t * 3)) * 255)
    cv2.circle(frame, (UI_WIDTH - 20, by + 18), 4, (0, pulse, 0), -1)


# ═══════════════════════════════════════════════════════════════════════════════
#  Main Application
# ═══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Hand-Gesture Controlled Map Viewer - Futuristic Display",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Map Sources:
  (default)       Generate a procedural demo map
  --image PATH    Load a map image (PNG, JPG, TIFF, GeoTIFF from QGIS)
  --geojson PATH  Load and render a GeoJSON file
  --mbtiles PATH  Load tiles from an MBTiles file (QGIS export)
  --osm           Use live OpenStreetMap tiles (requires internet)

Gesture Controls:
  Open palm + move     Pan / swipe the map
  Two hands spread     Zoom in / out
  Two hands rotate     Rotate the map view
  Fist + move up/down  Tilt perspective
  Point (index finger) Cursor mode
  Pinch (thumb+index)  Click / select

Keyboard:
  Q   Quit
  R   Reset view
  T   Toggle perspective tilt
  C   Toggle camera preview
  +/- Zoom in/out (keyboard fallback)
        """,
    )
    parser.add_argument("--image", type=str,
                        help="Path to map image (PNG, JPG, TIFF, GeoTIFF)")
    parser.add_argument("--geojson", type=str,
                        help="Path to GeoJSON file")
    parser.add_argument("--mbtiles", type=str,
                        help="Path to MBTiles file")
    parser.add_argument("--osm", action="store_true",
                        help="Use OpenStreetMap live tiles")
    parser.add_argument("--demo-size", type=int, default=3072,
                        help="Demo map size in pixels (default: 3072)")
    args = parser.parse_args()

    # ── Load / generate map source ───────────────────────────────────────
    map_img = None
    osm_source = None
    mode_name = "DEMO"

    if args.osm:
        osm_source = OSMTileSource()
        mode_name = "OSM LIVE"
        print("Mode: OpenStreetMap live tiles")
    elif args.image:
        map_img = load_map_image(args.image)
        if map_img is None:
            return
        mode_name = "IMAGE"
    elif args.geojson:
        map_img = load_geojson_map(args.geojson)
        if map_img is None:
            return
        mode_name = "GEOJSON"
    elif args.mbtiles:
        map_img = load_mbtiles_map(args.mbtiles)
        if map_img is None:
            return
        mode_name = "MBTILES"
    else:
        map_img = generate_demo_map(args.demo_size)

    # ── Initialise state ─────────────────────────────────────────────────
    if map_img is not None:
        map_state = MapState(map_img.shape[1], map_img.shape[0])
    else:
        map_state = MapState(UI_WIDTH, UI_HEIGHT)

    gesture = GestureEngine()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: cannot open webcam")
        return
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    prev_time = time.time()
    osm_zoom_cooldown = 0.0
    show_cam = False

    print()
    print("=" * 60)
    print("  HAND-GESTURE MAP VIEWER  -  FUTURISTIC DISPLAY")
    print("=" * 60)
    print()
    print("Gesture Controls:")
    print("  Open palm + move  : Pan / swipe the map")
    print("  Two hands spread  : Zoom in / out")
    print("  Two hands rotate  : Rotate the map view")
    print("  Fist + move       : Tilt perspective")
    print("  Point (index)     : Cursor mode")
    print("  Pinch             : Click / select")
    print()
    print("Keyboard:")
    print("  Q : Quit    R : Reset    T : Tilt    C : Camera    +/- : Zoom")
    print("=" * 60)
    print()

    # ── Main loop ────────────────────────────────────────────────────────
    while True:
        ret, cam_frame = cap.read()
        if not ret:
            break

        rgb = cv2.cvtColor(cam_frame, cv2.COLOR_BGR2RGB)
        results = hands_detector.process(rgb)

        now = time.time()
        fps = 1.0 / max(now - prev_time, 0.001)
        prev_time = now

        cam_h, cam_w = cam_frame.shape[:2]
        cmd = gesture.process(results, cam_w, cam_h)

        # ── Apply gestures to map ────────────────────────────────────────
        if osm_source:
            # Pan (geographic coords)
            if cmd["pan_dx"] != 0 or cmd["pan_dy"] != 0:
                osm_source.pan(cmd["pan_dx"], cmd["pan_dy"])

            # Zoom (discrete tile zoom levels)
            if cmd["zoom_delta"] != 0 and now - osm_zoom_cooldown > 0.5:
                if cmd["zoom_delta"] > 0.3:
                    osm_source.zoom_in()
                    osm_zoom_cooldown = now
                elif cmd["zoom_delta"] < -0.3:
                    osm_source.zoom_out()
                    osm_zoom_cooldown = now

            # Rotation and tilt still apply as visual transforms
            if cmd["rotate_delta"] != 0:
                map_state.rotate_by(cmd["rotate_delta"])
            if cmd["tilt_delta"] != 0:
                map_state.tilt_by(cmd["tilt_delta"])
            map_state.update()

            # Render tile view
            view = osm_source.render_view(UI_WIDTH, UI_HEIGHT)
            if view.shape[:2] != (UI_HEIGHT, UI_WIDTH):
                view = cv2.resize(view, (UI_WIDTH, UI_HEIGHT))

            # Apply rotation / tilt on top of tile composite
            if abs(map_state.rotation) > 0.5:
                M = cv2.getRotationMatrix2D(
                    (UI_WIDTH // 2, UI_HEIGHT // 2),
                    -map_state.rotation, 1.0,
                )
                view = cv2.warpAffine(
                    view, M, (UI_WIDTH, UI_HEIGHT),
                    borderValue=(15, 15, 20),
                )
            if map_state.tilt > 1.0:
                view = _apply_tilt(view, map_state.tilt)
        else:
            # Image / demo map mode
            if cmd["pan_dx"] != 0 or cmd["pan_dy"] != 0:
                map_state.pan(cmd["pan_dx"], cmd["pan_dy"])
            if cmd["zoom_delta"] != 0:
                map_state.zoom_by(cmd["zoom_delta"])
            if cmd["rotate_delta"] != 0:
                map_state.rotate_by(cmd["rotate_delta"])
            if cmd["tilt_delta"] != 0:
                map_state.tilt_by(cmd["tilt_delta"])
            map_state.update()
            view = render_map_view(map_img, map_state)

        # ── HUD overlay ──────────────────────────────────────────────────
        draw_hud(view, map_state, cmd, fps, mode_name,
                 osm_source=osm_source,
                 show_cam=show_cam, cam_frame=cam_frame)

        # Mini-map (image modes only)
        if map_img is not None:
            _draw_minimap(view, map_img, map_state,
                          UI_WIDTH - 145, UI_HEIGHT - 210)

        # ── Display ──────────────────────────────────────────────────────
        cv2.imshow("Gesture Map Viewer", view)

        key = cv2.waitKey(1) & 0xFF
        if key == ord("q"):
            break
        elif key == ord("r"):
            if osm_source:
                osm_source.center_lat = 35.6762
                osm_source.center_lon = 139.6503
                osm_source.zoom_level = 4
            else:
                map_state.reset()
            map_state.t_rotation = 0
            map_state.t_tilt = 0
        elif key == ord("t"):
            map_state.t_tilt = 30 if map_state.t_tilt < 1 else 0
        elif key == ord("c"):
            show_cam = not show_cam
        elif key == ord("+") or key == ord("="):
            if osm_source:
                osm_source.zoom_in()
            else:
                map_state.zoom_by(0.15)
        elif key == ord("-"):
            if osm_source:
                osm_source.zoom_out()
            else:
                map_state.zoom_by(-0.15)

        if cv2.getWindowProperty("Gesture Map Viewer",
                                 cv2.WND_PROP_VISIBLE) < 1:
            break

    cap.release()
    cv2.destroyAllWindows()
    hands_detector.close()
    print("Map viewer closed.")


if __name__ == "__main__":
    main()
