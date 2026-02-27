"""
GIS Map Viewer v2.0 - メインアプリケーション
ジェスチャー制御GISビューア + ナビゲーションシステム。
全モジュールを統合し、メインループを実行する。
"""

from __future__ import annotations

import argparse
import logging
import math
import sys
import time
from typing import Optional

import cv2
import numpy as np

from core.config import AppConfig, DisplayMode, GestureMode, RoutingProfile
from core.map_state import MapState, BoundingBox
from core.layer_manager import (
    LayerManager, RasterLayer, VectorLayer, TileLayer,
    MBTilesLayer, WMSLayer, WMTSLayer, WFSLayer, NetCDFLayer,
)
from core.gesture_engine import GestureEngine, GestureCommand
from core.navigation import NavigationEngine
from core.download_manager import DownloadManager, DataProvider
from core.spatial_tools import SpatialTools, DistanceMeasurement, AreaMeasurement
from core.ui.hud import HUDRenderer
from core.ui.panels import (
    LayerTreePanel, SearchPanel, DownloadProgressPanel,
    CoordinateReadout, CRSIndicator,
)
from core.ui.buttons import ButtonManager, create_default_buttons
from core.ui.gestures import GestureUIRenderer

# ロギング設定
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(name)s] %(levelname)s: %(message)s",
    datefmt="%H:%M:%S",
)
logger = logging.getLogger(__name__)


# ─── デモマップ生成 ──────────────────────────────────────────────

def _multi_octave_noise(width: int, height: int, octaves: int = 6, seed: int = 42) -> np.ndarray:
    """マルチオクターブノイズ生成（地形ハイトマップ用）"""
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


def generate_demo_map(size: int = 3072) -> np.ndarray:
    """プロシージャル地形マップ生成"""
    logger.info("デモマップ生成中 (%dx%d)...", size, size)
    t0 = time.time()

    terrain = _multi_octave_noise(size, size, octaves=7, seed=12345)
    map_img = np.zeros((size, size, 3), dtype=np.uint8)

    # 標高別カラーバンド
    bands = [
        (0.00, 0.30, (150, 100, 30)),
        (0.30, 0.38, (170, 130, 50)),
        (0.38, 0.42, (130, 200, 210)),
        (0.42, 0.52, (50, 150, 60)),
        (0.52, 0.62, (40, 120, 45)),
        (0.62, 0.72, (35, 90, 35)),
        (0.72, 0.80, (90, 100, 110)),
        (0.80, 0.88, (140, 140, 150)),
        (0.88, 1.01, (230, 235, 245)),
    ]
    for lo, hi, color in bands:
        mask = (terrain >= lo) & (terrain < hi)
        t_local = (terrain[mask] - lo) / (hi - lo + 1e-8)
        for c in range(3):
            map_img[:, :, c][mask] = np.clip(
                color[c] + (t_local * 20 - 10), 0, 255
            ).astype(np.uint8)

    # グリッド線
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

    # 道路風エッジ
    road_mask = (terrain > 0.42) & (terrain < 0.65)
    terrain_u8 = (terrain * 255).astype(np.uint8)
    edges = cv2.Canny(terrain_u8, 80, 160)
    edges = cv2.dilate(edges, np.ones((2, 2), np.uint8))
    road_pixels = (edges > 0) & road_mask
    map_img[road_pixels] = [60, 60, 80]

    # 都市マーカー
    rng = np.random.RandomState(999)
    city_positions = []
    for _ in range(50):
        cx, cy = rng.randint(100, size - 100), rng.randint(100, size - 100)
        if 0.40 < terrain[cy, cx] < 0.50:
            city_positions.append((cx, cy))
            bs = rng.randint(8, 25)
            cv2.rectangle(map_img, (cx - bs, cy - bs), (cx + bs, cy + bs), (80, 80, 100), -1)
            cv2.rectangle(map_img, (cx - bs, cy - bs), (cx + bs, cy + bs), (100, 100, 120), 1)

    names = [
        "Neo Tokyo", "Cyber Seoul", "Port Nova", "Arcadia", "Zenith",
        "Atlas Bay", "Quantum City", "Nexus Point", "Echo Harbor", "Prism",
        "Lumina", "Starfall", "Helix", "Meridian", "Onyx Gate",
    ]
    for i, (cx, cy) in enumerate(city_positions[:len(names)]):
        cv2.putText(map_img, names[i], (cx + 12, cy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (200, 200, 220), 1)
        cv2.circle(map_img, (cx, cy), 5, (0, 200, 255), -1)

    logger.info("デモマップ生成完了 (%.1fs)", time.time() - t0)
    return map_img


# ─── マップレンダリング ─────────────────────────────────────────

def render_map_view(map_img: np.ndarray, map_state: MapState) -> np.ndarray:
    """アフィン変換+パースペクティブでマップをレンダリング"""
    config = map_state._config
    w, h = config.ui.width, config.ui.height
    M = map_state.get_transform()
    view = cv2.warpAffine(
        map_img, M, (w, h),
        flags=cv2.INTER_LINEAR,
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(15, 15, 20),
    )
    if map_state.tilt > 1.0:
        view = _apply_tilt(view, map_state.tilt, w, h)
    return view


def _apply_tilt(image: np.ndarray, tilt_deg: float, w: int, h: int) -> np.ndarray:
    """パースペクティブチルト変換"""
    factor = tilt_deg / 90.0
    offset = int(w * factor * 0.25)
    y_shift = int(h * factor * 0.1)
    src = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst = np.float32([
        [offset, y_shift], [w - offset, y_shift], [w, h], [0, h],
    ])
    M = cv2.getPerspectiveTransform(src, dst)
    return cv2.warpPerspective(
        image, M, (w, h),
        borderMode=cv2.BORDER_CONSTANT,
        borderValue=(15, 15, 20),
    )


# ─── アプリケーションクラス ──────────────────────────────────────

class GISMapApplication:
    """
    GISマップビューアのメインアプリケーション。
    全コンポーネントを統合し、メインループを管理する。
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or AppConfig()
        self._ui = self._config.ui

        # コアコンポーネント
        self._layer_manager = LayerManager()
        self._gesture_engine = GestureEngine(self._config)
        self._nav_engine = NavigationEngine(self._config)
        self._download_manager = DownloadManager(self._config)
        self._spatial_tools = SpatialTools()

        # UI コンポーネント
        self._hud = HUDRenderer(self._config)
        self._layer_panel = LayerTreePanel(self._config)
        self._search_panel = SearchPanel(self._config)
        self._download_panel = DownloadProgressPanel(self._config)
        self._coord_readout = CoordinateReadout(self._config)
        self._crs_indicator = CRSIndicator()
        self._gesture_ui = GestureUIRenderer(self._config)

        # 状態
        self._map_state: Optional[MapState] = None
        self._osm_source: Optional[TileLayer] = None
        self._map_img: Optional[np.ndarray] = None
        self._mode_name: str = "DEMO"
        self._show_cam: bool = False
        self._running: bool = True
        self._osm_zoom_cooldown: float = 0.0

        # 計測状態
        self._measure_points_screen: list[tuple[int, int]] = []
        self._measure_points_geo: list[tuple[float, float]] = []
        self._current_measurement: Optional[DistanceMeasurement | AreaMeasurement] = None

        # マップ操作ロック（ハンドジェスチャーによるパン/ズーム/回転/チルトを無効化）
        self._map_locked: bool = False

        # ボタンシステム初期化
        self._button_manager: Optional[ButtonManager] = None

    def setup(self, args: argparse.Namespace) -> bool:
        """
        コマンドライン引数に基づきマップソースを初期化する。

        Returns:
            初期化成功時True
        """
        if args.osm:
            self._setup_osm_mode()
        elif args.image:
            if not self._setup_image_mode(args.image):
                return False
        elif args.geojson:
            if not self._setup_vector_mode(args.geojson):
                return False
        elif args.mbtiles:
            if not self._setup_mbtiles_mode(args.mbtiles):
                return False
        elif args.shapefile:
            if not self._setup_vector_mode(args.shapefile):
                return False
        elif args.geopackage:
            if not self._setup_vector_mode(args.geopackage):
                return False
        elif args.wms:
            self._setup_wms_mode(args.wms, args.wms_layer or "")
        elif args.netcdf:
            if not self._setup_netcdf_mode(args.netcdf, args.netcdf_var):
                return False
        else:
            self._setup_demo_mode(args.demo_size)

        # MapState初期化
        if self._map_img is not None:
            self._map_state = MapState(
                self._map_img.shape[1], self._map_img.shape[0], self._config
            )
        else:
            self._map_state = MapState(self._ui.width, self._ui.height, self._config)

        return True

    def _init_buttons(self) -> None:
        """UIボタンシステムの初期化。全ボタンコールバックを登録する。"""
        callbacks: dict[str, Callable] = {
            # メインツールバー
            "nav_mode": lambda: setattr(
                self._gesture_engine, "current_mode", GestureMode.ROUTE_SET_START
            ),
            "download": lambda: setattr(
                self._gesture_engine, "current_mode", GestureMode.DOWNLOAD_SELECT
            ),
            "measure": lambda: self._start_measure(),
            "search": lambda: self._toggle_search(),
            "layers": lambda: self._toggle_layers(),
            "data_panel": lambda: self._toggle_data_panel(),
            # マップ操作
            "zoom_in": lambda: (
                self._osm_source.zoom_in() if self._osm_source
                else self._map_state.zoom_by(0.15)
            ),
            "zoom_out": lambda: (
                self._osm_source.zoom_out() if self._osm_source
                else self._map_state.zoom_by(-0.15)
            ),
            "tilt_toggle": lambda: setattr(
                self._map_state, "t_tilt",
                30.0 if self._map_state.t_tilt < 1 else 0.0
            ),
            "reset_view": lambda: self._reset_view(),
            # ツール
            "cam_toggle": lambda: setattr(self, "_show_cam", not self._show_cam),
            "lasso": lambda: setattr(
                self._gesture_engine, "current_mode", GestureMode.LASSO_SELECT
            ),
            "geocode": lambda: self._do_geocode(),
            "clear_all": lambda: self._clear_all(),
            "map_lock": lambda: self._toggle_map_lock(),
            # ナビゲーション
            "route_drive": lambda: self._nav_engine.compute_route(RoutingProfile.DRIVING),
            "route_walk": lambda: self._nav_engine.compute_route(RoutingProfile.WALKING),
            "route_bike": lambda: self._nav_engine.compute_route(RoutingProfile.CYCLING),
            "follow_sim": lambda: self._toggle_simulation(),
            "quit": lambda: setattr(self, "_running", False),
        }

        from typing import Callable
        self._button_manager = create_default_buttons(self._config, callbacks)

    def _start_measure(self) -> None:
        """計測モード開始"""
        self._gesture_engine.current_mode = GestureMode.MEASURE_DISTANCE
        self._measure_points_screen.clear()
        self._measure_points_geo.clear()
        self._current_measurement = None
        self._gesture_ui.clear_measure_points()

    def _toggle_search(self) -> None:
        self._search_panel.state.visible = not self._search_panel.state.visible

    def _toggle_layers(self) -> None:
        self._layer_panel.state.visible = not self._layer_panel.state.visible

    def _toggle_data_panel(self) -> None:
        if self._gesture_engine.current_mode == GestureMode.DATA_PANEL:
            self._gesture_engine.current_mode = GestureMode.NAVIGATION
        else:
            self._gesture_engine.current_mode = GestureMode.DATA_PANEL

    def _reset_view(self) -> None:
        if self._osm_source:
            self._osm_source.center_lat = self._config.map.default_lat
            self._osm_source.center_lon = self._config.map.default_lon
            self._osm_source.zoom_level = self._config.map.default_zoom_level
        else:
            self._map_state.reset()
        self._map_state.t_rotation = 0
        self._map_state.t_tilt = 0

    def _do_geocode(self) -> None:
        results = SpatialTools.geocode("Tokyo Station")
        if results:
            r = results[0]
            logger.info("ジオコーディング: %s (%.4f, %.4f)", r.display_name, r.lat, r.lon)
            if self._osm_source:
                self._osm_source.center_lat = r.lat
                self._osm_source.center_lon = r.lon
                self._osm_source.zoom_level = 14

    def _clear_all(self) -> None:
        self._nav_engine.clear()
        self._measure_points_screen.clear()
        self._measure_points_geo.clear()
        self._current_measurement = None
        self._gesture_ui.reset_state()

    def _toggle_map_lock(self) -> None:
        """マップ操作ロックをトグル。ロック中はカーソル/ボタンのみ操作可能。"""
        self._map_locked = not self._map_locked
        state_label = "LOCKED" if self._map_locked else "UNLOCKED"
        logger.info("マップ操作: %s", state_label)

    def _toggle_simulation(self) -> None:
        if self._nav_engine.has_route:
            if self._nav_engine._simulation_active:
                self._nav_engine.stop_simulation()
            else:
                self._nav_engine.start_simulation()

    def _setup_osm_mode(self) -> None:
        """OSMライブタイルモード"""
        tile_layer = TileLayer("OSM", cache_size=self._config.map.tile_cache_size)
        self._layer_manager.add_layer(tile_layer)
        self._osm_source = tile_layer
        self._mode_name = "OSM LIVE"
        logger.info("モード: OpenStreetMap ライブタイル")

    def _setup_image_mode(self, filepath: str) -> bool:
        """ラスター画像モード"""
        try:
            layer = RasterLayer("Image", filepath)
            self._layer_manager.add_layer(layer)
            self._map_img = layer.get_raw_image()
            self._mode_name = "IMAGE"
            return True
        except (FileNotFoundError, ValueError) as e:
            logger.error("画像読み込み失敗: %s", e)
            return False

    def _setup_vector_mode(self, filepath: str) -> bool:
        """ベクターモード（GeoJSON, Shapefile, GeoPackage）"""
        try:
            layer = VectorLayer("Vector", filepath)
            self._layer_manager.add_layer(layer)
            # ベクターは背景なしの場合デモマップを重ねる
            bounds = layer.get_bounds()
            if bounds:
                self._map_state = MapState(3072, 3072, self._config)
                self._map_state.geo_bounds = bounds
            self._mode_name = "VECTOR"
            # GeoJSONの場合は元のロジックで画像生成（互換性）
            from pathlib import Path
            if Path(filepath).suffix.lower() in (".geojson", ".json"):
                self._map_img = self._render_vector_to_image(layer)
            return True
        except Exception as e:
            logger.error("ベクター読み込み失敗: %s", e)
            return False

    def _setup_mbtiles_mode(self, filepath: str) -> bool:
        """MBTilesモード"""
        try:
            layer = MBTilesLayer("MBTiles", filepath)
            self._layer_manager.add_layer(layer)
            self._map_img = layer.get_raw_image()
            self._mode_name = "MBTILES"
            return True
        except Exception as e:
            logger.error("MBTiles読み込み失敗: %s", e)
            return False

    def _setup_wms_mode(self, url: str, layer_name: str) -> None:
        """WMSモード"""
        layer = WMSLayer("WMS", url, layer_name)
        self._layer_manager.add_layer(layer)
        self._mode_name = "WMS"

    def _setup_netcdf_mode(self, filepath: str, variable: Optional[str]) -> bool:
        """NetCDFモード"""
        try:
            layer = NetCDFLayer("NetCDF", filepath, variable)
            self._layer_manager.add_layer(layer)
            self._mode_name = "NETCDF"
            return True
        except Exception as e:
            logger.error("NetCDF読み込み失敗: %s", e)
            return False

    def _setup_demo_mode(self, size: int) -> None:
        """デモモード"""
        self._map_img = generate_demo_map(size)
        self._mode_name = "DEMO"

    def _render_vector_to_image(self, layer: VectorLayer, size: int = 3072) -> Optional[np.ndarray]:
        """ベクターレイヤーを画像にレンダリング（互換性用）"""
        bounds = layer.get_bounds()
        if bounds is None:
            return None
        bbox = bounds.expand(1.1)
        rendered = layer.render(bbox, 0, size, size)
        if rendered is not None and rendered.shape[2] == 4:
            return rendered[:, :, :3]
        return None

    # ─── メインループ ────────────────────────────────────────────

    def run(self) -> None:
        """メインループの実行"""
        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            logger.error("ウェブカメラを開けません")
            return
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

        # ボタンシステム初期化
        self._init_buttons()

        prev_time = time.time()
        w, h = self._ui.width, self._ui.height

        self._print_banner()

        while self._running:
            ret, cam_frame = cap.read()
            if not ret:
                break

            # ジェスチャー検出
            results = self._gesture_engine.detect(cam_frame)
            now = time.time()
            fps = 1.0 / max(now - prev_time, 0.001)
            prev_time = now

            cam_h, cam_w = cam_frame.shape[:2]
            cmd = self._gesture_engine.process(results, cam_w, cam_h)

            # ボタンヒットテスト（カーソル + クリック）
            clicked_btn = self._button_manager.update(cmd.cursor, cmd.click)
            if clicked_btn:
                # ボタンがクリックを消費した場合、マップへのクリック伝播を抑制
                cmd.click = False
                logger.debug("ボタンクリック: %s", clicked_btn)

            # モード切替処理
            if cmd.mode_switch is not None:
                self._handle_mode_switch(cmd.mode_switch)

            # ジェスチャーコマンド適用
            view = self._apply_commands(cmd, now)

            # マルチレイヤーレンダリング（OSMモード以外でレイヤーが複数ある場合）
            if self._osm_source is None and len(self._layer_manager) > 0:
                bbox = self._map_state.get_view_bbox() if self._map_state else BoundingBox(0, 0, 1, 1)
                overlay = self._layer_manager.render_all(bbox, 0, w, h)
                if self._map_img is None:
                    view = overlay

            # ナビゲーションルート描画
            if self._nav_engine.has_route:
                view = self._nav_engine.render_route(view, self._map_state, w, h)

            # 計測オーバーレイ
            if self._current_measurement and self._measure_points_screen:
                view = self._spatial_tools.draw_measurement_overlay(
                    view, self._measure_points_screen, self._current_measurement
                )

            # HUD描画
            gesture_mode = self._gesture_engine.current_mode
            active_downloads = len(self._download_manager.get_active_jobs())
            provider_name = self._download_manager.get_current_provider().name

            self._hud.draw(
                view, self._map_state, cmd, fps, self._mode_name,
                osm_source=self._osm_source,
                show_cam=self._show_cam,
                cam_frame=cam_frame,
                gesture_mode=gesture_mode,
                nav_engine=self._nav_engine,
                active_downloads=active_downloads,
                provider_name=provider_name,
                map_locked=self._map_locked,
            )

            # ジェスチャービジュアルフィードバック
            self._gesture_ui.draw(view, cmd, gesture_mode)

            # UIボタン描画（最前面）
            self._button_manager.draw(view)

            # UIパネル
            self._layer_panel.draw(view, self._layer_manager.layers)
            self._search_panel.draw(view)
            self._download_panel.draw(view, self._download_manager.get_active_jobs())

            # 座標リードアウト
            if cmd.cursor:
                geo = self._map_state.screen_to_geo(cmd.cursor[0], cmd.cursor[1]) if self._map_state else None
                if geo:
                    self._coord_readout.draw(view, geo[1], geo[0])

            # ミニマップ
            if self._map_img is not None:
                self._hud.draw_minimap(view, self._map_img, self._map_state, w - 145, h - 210)

            # 表示
            cv2.imshow("GIS Map Viewer", view)

            # キーボード入力（ホットキーをボタンシステムへ委譲）
            key = cv2.waitKey(1) & 0xFF
            if key != 255:
                key_char = chr(key) if 32 <= key < 127 else ""
                hotkey_hit = self._button_manager.handle_hotkey(key_char)
                if not hotkey_hit:
                    # ボタンで処理されなかったキーは従来ハンドラへ
                    if not self._handle_keyboard(key, now):
                        break

            if cv2.getWindowProperty("GIS Map Viewer", cv2.WND_PROP_VISIBLE) < 1:
                break

        # クリーンアップ
        cap.release()
        cv2.destroyAllWindows()
        self._gesture_engine.close()
        self._download_manager.shutdown()
        logger.info("アプリケーション終了")

    def _apply_commands(self, cmd: GestureCommand, now: float) -> np.ndarray:
        """ジェスチャーコマンドをマップ状態に適用し、ビューをレンダリング"""
        w, h = self._ui.width, self._ui.height

        # ロック中はマップ移動コマンドを抑制（カーソル/クリックは維持）
        if self._map_locked:
            cmd.pan_dx = 0.0
            cmd.pan_dy = 0.0
            cmd.zoom_delta = 0.0
            cmd.rotate_delta = 0.0
            cmd.tilt_delta = 0.0

        if self._osm_source:
            # OSMタイルモード
            if cmd.pan_dx != 0 or cmd.pan_dy != 0:
                self._osm_source.pan(cmd.pan_dx, cmd.pan_dy)

            if cmd.zoom_delta != 0 and now - self._osm_zoom_cooldown > 0.5:
                if cmd.zoom_delta > 0.3:
                    self._osm_source.zoom_in()
                    self._osm_zoom_cooldown = now
                elif cmd.zoom_delta < -0.3:
                    self._osm_source.zoom_out()
                    self._osm_zoom_cooldown = now

            if cmd.rotate_delta != 0:
                self._map_state.rotate_by(cmd.rotate_delta)
            if cmd.tilt_delta != 0:
                self._map_state.tilt_by(cmd.tilt_delta)
            self._map_state.update()

            view = self._osm_source.render_view(w, h)
            if view.shape[:2] != (h, w):
                view = cv2.resize(view, (w, h))

            # 回転・チルト適用
            if abs(self._map_state.rotation) > 0.5:
                M = cv2.getRotationMatrix2D((w // 2, h // 2), -self._map_state.rotation, 1.0)
                view = cv2.warpAffine(view, M, (w, h), borderValue=(15, 15, 20))
            if self._map_state.tilt > 1.0:
                view = _apply_tilt(view, self._map_state.tilt, w, h)

            return view
        else:
            # 画像/デモモード
            if cmd.pan_dx != 0 or cmd.pan_dy != 0:
                self._map_state.pan(cmd.pan_dx, cmd.pan_dy)
            if cmd.zoom_delta != 0:
                self._map_state.zoom_by(cmd.zoom_delta)
            if cmd.rotate_delta != 0:
                self._map_state.rotate_by(cmd.rotate_delta)
            if cmd.tilt_delta != 0:
                self._map_state.tilt_by(cmd.tilt_delta)
            self._map_state.update()

            if self._map_img is not None:
                return render_map_view(self._map_img, self._map_state)
            else:
                return np.full((h, w, 3), (15, 15, 20), dtype=np.uint8)

    def _handle_mode_switch(self, mode: GestureMode) -> None:
        """ジェスチャーモード切替イベント処理"""
        logger.info("ジェスチャーモード変更: %s", mode.name)

        if mode == GestureMode.DATA_PANEL:
            self._layer_panel.state.visible = False
            self._search_panel.state.visible = False
        elif mode == GestureMode.NAVIGATION:
            pass

    def _handle_keyboard(self, key: int, now: float) -> bool:
        """
        キーボードフォールバック処理。
        ボタンホットキーで処理されなかったキーのみここに到達する。

        Returns:
            続行する場合True、終了する場合False
        """
        if key == ord("q"):
            return False

        elif key == ord("v"):
            # レイヤー可視性トグル（ボタン未割当の補助操作）
            layers = self._layer_manager.layers
            idx = self._layer_panel.state.selected_index
            if 0 <= idx < len(layers):
                self._layer_manager.toggle_visibility(layers[idx].name)

        # 矢印キー等のフォールバックパン
        elif key == 81 or key == 2:  # Left
            if self._osm_source:
                self._osm_source.pan(-50, 0)
            else:
                self._map_state.pan(20, 0)
        elif key == 83 or key == 3:  # Right
            if self._osm_source:
                self._osm_source.pan(50, 0)
            else:
                self._map_state.pan(-20, 0)
        elif key == 82 or key == 0:  # Up
            if self._osm_source:
                self._osm_source.pan(0, -50)
            else:
                self._map_state.pan(0, 20)
        elif key == 84 or key == 1:  # Down
            if self._osm_source:
                self._osm_source.pan(0, 50)
            else:
                self._map_state.pan(0, -20)

        return True

    def _print_banner(self) -> None:
        """起動バナー出力"""
        print()
        print("=" * 64)
        print("  GIS MAP VIEWER v2.0 - GESTURE CONTROLLED NAVIGATION SYSTEM")
        print("=" * 64)
        print()
        print("Gesture Controls:")
        print("  Open palm + move    : Pan / swipe the map")
        print("  Two hands spread    : Zoom in / out")
        print("  Two hands rotate    : Rotate the map view")
        print("  Two hands hold      : Toggle data panel")
        print("  Fist + move         : Tilt perspective")
        print("  Point (index)       : Cursor mode")
        print("  Pinch               : Click / select")
        print("  Peace sign          : Lasso select mode")
        print()
        print("Keyboard:")
        print("  Q: Quit       R: Reset     T: Tilt      C: Camera")
        print("  L: Layers     S: Search    N: Nav mode  D: Download")
        print("  M: Measure    G: Geocode   P: Data panel")
        print("  V: Toggle layer visibility")
        print("  X: Clear route/measure     F: Follow simulation")
        print("  1: Route(drive) 2: Route(walk) 3: Route(bike)")
        print("  +/-: Zoom")
        print("=" * 64)
        print()


# ─── エントリポイント ────────────────────────────────────────────

def build_parser() -> argparse.ArgumentParser:
    """コマンドライン引数パーサーを構築"""
    parser = argparse.ArgumentParser(
        description="GIS Map Viewer v2.0 - Gesture Controlled Navigation System",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    # ── マップソース ─────────────────────────────────────────────
    source = parser.add_argument_group("Map Sources")
    source.add_argument("--image", type=str, help="ラスター画像 (PNG, JPG, TIFF, GeoTIFF)")
    source.add_argument("--geojson", type=str, help="GeoJSONファイル")
    source.add_argument("--mbtiles", type=str, help="MBTilesファイル")
    source.add_argument("--shapefile", type=str, help="Shapefileパス (.shp)")
    source.add_argument("--geopackage", type=str, help="GeoPackageパス (.gpkg)")
    source.add_argument("--osm", action="store_true", help="OpenStreetMapライブタイル")
    source.add_argument("--wms", type=str, help="WMSサーバーURL")
    source.add_argument("--wms-layer", type=str, help="WMSレイヤー名")
    source.add_argument("--netcdf", type=str, help="NetCDFファイルパス")
    source.add_argument("--netcdf-var", type=str, help="NetCDF表示変数名")

    # ── オプション ───────────────────────────────────────────────
    opts = parser.add_argument_group("Options")
    opts.add_argument("--demo-size", type=int, default=3072, help="デモマップサイズ (default: 3072)")
    opts.add_argument("--tile-url", type=str, help="カスタムXYZタイルURL")
    opts.add_argument("--postgis", type=str, help="PostGIS接続文字列")
    opts.add_argument("--postgis-table", type=str, help="PostGISテーブル名")
    opts.add_argument("--add-layer", type=str, action="append", default=[], help="追加レイヤーファイル (複数指定可)")

    return parser


def main() -> None:
    """アプリケーションエントリポイント"""
    parser = build_parser()
    args = parser.parse_args()

    config = AppConfig()
    app = GISMapApplication(config)

    if not app.setup(args):
        logger.error("初期化に失敗しました")
        sys.exit(1)

    # 追加レイヤーの読み込み
    for layer_path in args.add_layer:
        try:
            from pathlib import Path
            ext = Path(layer_path).suffix.lower()
            if ext in (".tif", ".tiff", ".png", ".jpg", ".jpeg", ".jp2"):
                layer = RasterLayer(Path(layer_path).stem, layer_path)
            elif ext in (".geojson", ".json", ".shp", ".gpkg", ".kml", ".gpx"):
                layer = VectorLayer(Path(layer_path).stem, layer_path)
            elif ext == ".mbtiles":
                layer = MBTilesLayer(Path(layer_path).stem, layer_path)
            else:
                logger.warning("未対応の形式: %s", ext)
                continue
            app._layer_manager.add_layer(layer)
            logger.info("追加レイヤー読み込み完了: %s", layer_path)
        except Exception as e:
            logger.error("追加レイヤー読み込み失敗 %s: %s", layer_path, e)

    # カスタムタイルURL
    if args.tile_url:
        tile_layer = TileLayer("Custom Tiles", args.tile_url)
        app._layer_manager.add_layer(tile_layer)

    # PostGIS接続
    if args.postgis and args.postgis_table:
        try:
            from core.layer_manager import PostGISLayer
            pg_layer = PostGISLayer("PostGIS", args.postgis, args.postgis_table)
            app._layer_manager.add_layer(pg_layer)
        except Exception as e:
            logger.error("PostGIS接続失敗: %s", e)

    app.run()


if __name__ == "__main__":
    main()