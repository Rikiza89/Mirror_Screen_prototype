"""
空間解析ツールモジュール
バッファ生成、距離計測、面積計測、標高プロファイル、
ジオコーディングを提供する。
"""

from __future__ import annotations

import logging
import math
import json
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from core.map_state import BoundingBox

logger = logging.getLogger(__name__)

try:
    from shapely.geometry import Point, LineString, Polygon, shape, mapping
    from shapely.ops import unary_union
    import shapely.buffer
    HAS_SHAPELY = True
except ImportError:
    HAS_SHAPELY = False

try:
    import geopandas as gpd
    HAS_GEOPANDAS = True
except ImportError:
    HAS_GEOPANDAS = False


# ─── 計測結果データクラス ────────────────────────────────────────────

@dataclass
class DistanceMeasurement:
    """距離計測結果"""
    points: list[tuple[float, float]]  # [(lat, lon), ...]
    total_distance_m: float
    segment_distances: list[float]

@dataclass
class AreaMeasurement:
    """面積計測結果"""
    vertices: list[tuple[float, float]]
    area_sq_m: float
    perimeter_m: float

@dataclass
class ElevationProfile:
    """標高プロファイル"""
    points: list[tuple[float, float]]
    elevations: list[float]
    distances: list[float]  # 累積距離
    min_elevation: float
    max_elevation: float
    total_distance_m: float

@dataclass
class GeocodingResult:
    """ジオコーディング結果"""
    display_name: str
    lat: float
    lon: float
    place_type: str
    bbox: Optional[BoundingBox] = None


class SpatialTools:
    """
    空間解析ツール群。

    機能:
        - バッファ生成
        - 距離計測（マルチポイント）
        - 面積計測
        - 標高プロファイル
        - ジオコーディング（Nominatim）
    """

    # ── バッファツール ───────────────────────────────────────────

    @staticmethod
    def create_buffer(
        lat: float, lon: float, radius_m: float, segments: int = 64
    ) -> list[tuple[float, float]]:
        """
        指定地点を中心とした円形バッファの頂点座標を生成する。

        Args:
            lat: 中心緯度
            lon: 中心経度
            radius_m: バッファ半径（メートル）
            segments: 円周の分割数

        Returns:
            バッファ多角形の頂点リスト [(lat, lon), ...]
        """
        if HAS_SHAPELY:
            # 簡易的な度数変換（赤道付近の近似）
            lat_per_m = 1.0 / 111320.0
            lon_per_m = 1.0 / (111320.0 * math.cos(math.radians(lat)))
            point = Point(lon, lat)
            # shapely単位系で楕円バッファ
            buf = point.buffer(
                radius_m * lat_per_m,
                resolution=segments // 4,
            )
            coords = list(buf.exterior.coords)
            # 経度方向のスケール補正
            return [(c[1], c[0]) for c in coords]

        # shapely不使用時の手計算
        vertices = []
        for i in range(segments):
            angle = 2 * math.pi * i / segments
            dlat = radius_m / 111320.0 * math.cos(angle)
            dlon = radius_m / (111320.0 * math.cos(math.radians(lat))) * math.sin(angle)
            vertices.append((lat + dlat, lon + dlon))
        vertices.append(vertices[0])  # 閉じる
        return vertices

    # ── 距離計測ツール ───────────────────────────────────────────

    @staticmethod
    def measure_distance(points: list[tuple[float, float]]) -> DistanceMeasurement:
        """
        複数地点間の総距離を計測する。

        Args:
            points: 計測点のリスト [(lat, lon), ...]

        Returns:
            距離計測結果
        """
        if len(points) < 2:
            return DistanceMeasurement(points=points, total_distance_m=0, segment_distances=[])

        segments = []
        for i in range(len(points) - 1):
            d = SpatialTools._haversine(
                points[i][0], points[i][1],
                points[i + 1][0], points[i + 1][1],
            )
            segments.append(d)

        return DistanceMeasurement(
            points=points,
            total_distance_m=sum(segments),
            segment_distances=segments,
        )

    # ── 面積計測ツール ───────────────────────────────────────────

    @staticmethod
    def measure_area(vertices: list[tuple[float, float]]) -> AreaMeasurement:
        """
        多角形の面積と周長を計測する。

        Args:
            vertices: 多角形の頂点 [(lat, lon), ...]

        Returns:
            面積計測結果
        """
        if len(vertices) < 3:
            return AreaMeasurement(vertices=vertices, area_sq_m=0, perimeter_m=0)

        if HAS_SHAPELY:
            # 簡易メートル変換後にshapelyで面積計算
            center_lat = sum(v[0] for v in vertices) / len(vertices)
            m_per_deg_lat = 111320.0
            m_per_deg_lon = 111320.0 * math.cos(math.radians(center_lat))

            coords_m = [
                ((v[1] - vertices[0][1]) * m_per_deg_lon,
                 (v[0] - vertices[0][0]) * m_per_deg_lat)
                for v in vertices
            ]
            poly = Polygon(coords_m)
            return AreaMeasurement(
                vertices=vertices,
                area_sq_m=abs(poly.area),
                perimeter_m=poly.length,
            )

        # Shoelace formula（球面近似）
        center_lat = sum(v[0] for v in vertices) / len(vertices)
        m_per_deg_lat = 111320.0
        m_per_deg_lon = 111320.0 * math.cos(math.radians(center_lat))

        n = len(vertices)
        area = 0.0
        for i in range(n):
            j = (i + 1) % n
            xi = (vertices[i][1] - vertices[0][1]) * m_per_deg_lon
            yi = (vertices[i][0] - vertices[0][0]) * m_per_deg_lat
            xj = (vertices[j][1] - vertices[0][1]) * m_per_deg_lon
            yj = (vertices[j][0] - vertices[0][0]) * m_per_deg_lat
            area += xi * yj - xj * yi

        area_sq_m = abs(area) / 2.0

        # 周長
        perimeter = sum(
            SpatialTools._haversine(
                vertices[i][0], vertices[i][1],
                vertices[(i + 1) % n][0], vertices[(i + 1) % n][1],
            )
            for i in range(n)
        )

        return AreaMeasurement(vertices=vertices, area_sq_m=area_sq_m, perimeter_m=perimeter)

    # ── 標高プロファイル ─────────────────────────────────────────

    @staticmethod
    def get_elevation_profile(
        points: list[tuple[float, float]], num_samples: int = 100
    ) -> Optional[ElevationProfile]:
        """
        Open Elevation APIを使用して標高プロファイルを取得する。

        Args:
            points: 経路点 [(lat, lon), ...]
            num_samples: サンプリングポイント数

        Returns:
            標高プロファイル。取得失敗時はNone。
        """
        if len(points) < 2:
            return None

        # ポイント間を均等にサンプリング
        sampled = SpatialTools._interpolate_points(points, num_samples)

        # Open Elevation APIへのリクエスト
        try:
            locations = "|".join(f"{lat},{lon}" for lat, lon in sampled)
            url = f"https://api.open-elevation.com/api/v1/lookup?locations={locations}"
            req = urllib.request.Request(url, headers={"User-Agent": "GISMapViewer/2.0"})
            resp = urllib.request.urlopen(req, timeout=15)
            data = json.loads(resp.read())

            elevations = [r["elevation"] for r in data["results"]]

            # 累積距離計算
            distances = [0.0]
            for i in range(1, len(sampled)):
                d = SpatialTools._haversine(
                    sampled[i - 1][0], sampled[i - 1][1],
                    sampled[i][0], sampled[i][1],
                )
                distances.append(distances[-1] + d)

            return ElevationProfile(
                points=sampled,
                elevations=elevations,
                distances=distances,
                min_elevation=min(elevations),
                max_elevation=max(elevations),
                total_distance_m=distances[-1],
            )
        except Exception as e:
            logger.error("標高データ取得失敗: %s", e)
            return None

    # ── ジオコーディング ─────────────────────────────────────────

    @staticmethod
    def geocode(query: str, limit: int = 5) -> list[GeocodingResult]:
        """
        Nominatimを使用してジオコーディングを行う。

        Args:
            query: 検索クエリ（住所、地名等）
            limit: 最大結果数

        Returns:
            ジオコーディング結果リスト
        """
        try:
            encoded = urllib.request.quote(query)
            url = (
                f"https://nominatim.openstreetmap.org/search?"
                f"q={encoded}&format=json&limit={limit}&addressdetails=1"
            )
            req = urllib.request.Request(url, headers={
                "User-Agent": "GISMapViewer/2.0",
                "Accept-Language": "ja,en",
            })
            resp = urllib.request.urlopen(req, timeout=10)
            results_data = json.loads(resp.read())

            results = []
            for r in results_data:
                bbox = None
                if "boundingbox" in r:
                    bb = r["boundingbox"]
                    bbox = BoundingBox(
                        float(bb[2]), float(bb[0]),
                        float(bb[3]), float(bb[1]),
                    )
                results.append(GeocodingResult(
                    display_name=r.get("display_name", ""),
                    lat=float(r["lat"]),
                    lon=float(r["lon"]),
                    place_type=r.get("type", ""),
                    bbox=bbox,
                ))
            return results
        except Exception as e:
            logger.error("ジオコーディング失敗: %s", e)
            return []

    @staticmethod
    def reverse_geocode(lat: float, lon: float) -> Optional[GeocodingResult]:
        """逆ジオコーディング（座標→住所）"""
        try:
            url = (
                f"https://nominatim.openstreetmap.org/reverse?"
                f"lat={lat}&lon={lon}&format=json&addressdetails=1"
            )
            req = urllib.request.Request(url, headers={
                "User-Agent": "GISMapViewer/2.0",
                "Accept-Language": "ja,en",
            })
            resp = urllib.request.urlopen(req, timeout=10)
            r = json.loads(resp.read())

            return GeocodingResult(
                display_name=r.get("display_name", ""),
                lat=float(r.get("lat", lat)),
                lon=float(r.get("lon", lon)),
                place_type=r.get("type", ""),
            )
        except Exception as e:
            logger.error("逆ジオコーディング失敗: %s", e)
            return None

    # ── 描画ヘルパー ─────────────────────────────────────────────

    @staticmethod
    def draw_measurement_overlay(
        image: np.ndarray,
        points_screen: list[tuple[int, int]],
        measurement: DistanceMeasurement | AreaMeasurement,
        color: tuple[int, int, int] = (0, 255, 200),
    ) -> np.ndarray:
        """計測結果をマップ上にオーバーレイ描画"""
        result = image.copy()

        if isinstance(measurement, DistanceMeasurement):
            # ライン描画
            for i in range(len(points_screen) - 1):
                cv2.line(result, points_screen[i], points_screen[i + 1], color, 2)
                # セグメント距離ラベル
                mid_x = (points_screen[i][0] + points_screen[i + 1][0]) // 2
                mid_y = (points_screen[i][1] + points_screen[i + 1][1]) // 2
                if i < len(measurement.segment_distances):
                    d = measurement.segment_distances[i]
                    label = f"{d:.0f}m" if d < 1000 else f"{d / 1000:.2f}km"
                    cv2.putText(result, label, (mid_x + 5, mid_y - 5),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

            # 合計距離表示
            total = measurement.total_distance_m
            total_label = f"Total: {total:.0f}m" if total < 1000 else f"Total: {total / 1000:.2f}km"
            cv2.putText(result, total_label, (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        elif isinstance(measurement, AreaMeasurement):
            # ポリゴン描画
            if len(points_screen) >= 3:
                pts = np.array(points_screen, np.int32)
                cv2.fillPoly(result, [pts], (*[c // 4 for c in color],))
                cv2.polylines(result, [pts], True, color, 2)

                # 面積ラベル
                area = measurement.area_sq_m
                if area < 10000:
                    label = f"Area: {area:.0f} m²"
                elif area < 1e6:
                    label = f"Area: {area / 10000:.2f} ha"
                else:
                    label = f"Area: {area / 1e6:.2f} km²"
                cv2.putText(result, label, (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        # ポイントマーカー
        for i, pt in enumerate(points_screen):
            cv2.circle(result, pt, 5, color, -1)
            cv2.circle(result, pt, 7, (255, 255, 255), 1)

        return result

    @staticmethod
    def draw_elevation_profile(
        image: np.ndarray, profile: ElevationProfile,
        x: int, y: int, width: int = 300, height: int = 100,
    ) -> np.ndarray:
        """標高プロファイルグラフを描画"""
        result = image.copy()
        if not profile.elevations:
            return result

        # 背景パネル
        overlay = result.copy()
        cv2.rectangle(overlay, (x, y), (x + width, y + height), (25, 28, 32), -1)
        cv2.addWeighted(overlay, 0.8, result, 0.2, 0, result)

        # グラフ描画
        elev_range = profile.max_elevation - profile.min_elevation
        if elev_range < 1:
            elev_range = 1
        dist_range = profile.total_distance_m
        if dist_range < 1:
            dist_range = 1

        margin = 10
        gw = width - 2 * margin
        gh = height - 2 * margin

        points = []
        for i, (d, e) in enumerate(zip(profile.distances, profile.elevations)):
            gx = x + margin + int(d / dist_range * gw)
            gy = y + margin + gh - int((e - profile.min_elevation) / elev_range * gh)
            points.append((gx, gy))

        if len(points) > 1:
            pts_arr = np.array(points, np.int32)
            cv2.polylines(result, [pts_arr], False, (0, 200, 255), 1)

            # 塗りつぶし
            fill_pts = list(points) + [(points[-1][0], y + margin + gh), (points[0][0], y + margin + gh)]
            cv2.fillPoly(result, [np.array(fill_pts, np.int32)], (0, 80, 100))

        # ラベル
        cv2.putText(result, f"Elev: {profile.min_elevation:.0f}-{profile.max_elevation:.0f}m",
                    (x + 5, y + height - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.3, (200, 200, 200), 1)

        return result

    # ── 内部ユーティリティ ───────────────────────────────────────

    @staticmethod
    def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """Haversine距離（メートル）"""
        R = 6371000
        phi1, phi2 = math.radians(lat1), math.radians(lat2)
        dphi = math.radians(lat2 - lat1)
        dlam = math.radians(lon2 - lon1)
        a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
        return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    @staticmethod
    def _interpolate_points(
        points: list[tuple[float, float]], num_samples: int
    ) -> list[tuple[float, float]]:
        """ポイント列を均等間隔でサンプリング"""
        if len(points) <= 1:
            return list(points)

        # 累積距離
        cum_dist = [0.0]
        for i in range(1, len(points)):
            d = SpatialTools._haversine(
                points[i - 1][0], points[i - 1][1],
                points[i][0], points[i][1],
            )
            cum_dist.append(cum_dist[-1] + d)

        total = cum_dist[-1]
        if total < 1:
            return list(points)

        sampled = []
        for s in range(num_samples):
            target_dist = s / (num_samples - 1) * total
            # 対応するセグメントを検索
            for i in range(len(cum_dist) - 1):
                if cum_dist[i] <= target_dist <= cum_dist[i + 1]:
                    seg_len = cum_dist[i + 1] - cum_dist[i]
                    if seg_len < 1e-8:
                        t = 0
                    else:
                        t = (target_dist - cum_dist[i]) / seg_len
                    lat = points[i][0] + t * (points[i + 1][0] - points[i][0])
                    lon = points[i][1] + t * (points[i + 1][1] - points[i][1])
                    sampled.append((lat, lon))
                    break

        return sampled if sampled else list(points)