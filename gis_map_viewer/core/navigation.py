"""
ナビゲーションエンジンモジュール
osmnx + networkxによるルート計算、ターンバイターン指示生成、
シミュレーション走行、オプション音声ガイダンスを提供する。
"""

from __future__ import annotations

import logging
import math
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional

import cv2
import numpy as np

from core.config import AppConfig, NavigationConfig, RoutingProfile

logger = logging.getLogger(__name__)

# オプショナル依存
try:
    import osmnx as ox
    import networkx as nx
    HAS_OSMNX = True
except ImportError:
    HAS_OSMNX = False

try:
    import pyttsx3
    HAS_TTS = True
except ImportError:
    HAS_TTS = False


class TurnType(Enum):
    """ターン種別"""
    STRAIGHT = auto()
    SLIGHT_LEFT = auto()
    LEFT = auto()
    SHARP_LEFT = auto()
    SLIGHT_RIGHT = auto()
    RIGHT = auto()
    SHARP_RIGHT = auto()
    U_TURN = auto()
    DESTINATION = auto()


@dataclass
class TurnInstruction:
    """ターンバイターン指示"""
    turn_type: TurnType
    distance_m: float
    description: str
    location: tuple[float, float]  # (lat, lon)


@dataclass
class RouteInfo:
    """ルート情報"""
    coords: list[tuple[float, float]]  # [(lat, lon), ...]
    total_distance_m: float
    estimated_time_s: float
    instructions: list[TurnInstruction]
    profile: RoutingProfile


class NavigationEngine:
    """
    ルート計算とナビゲーション機能を提供する。

    機能:
        - OSMの道路ネットワーク取得
        - 最短経路計算（driving / walking / cycling）
        - ターンバイターン指示生成
        - シミュレーション走行
        - オプション音声ガイダンス
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or AppConfig()
        self._nav_cfg = self._config.navigation
        self._start: Optional[tuple[float, float]] = None  # (lat, lon)
        self._end: Optional[tuple[float, float]] = None
        self._route: Optional[RouteInfo] = None
        self._graph: Optional[object] = None
        self._current_index: int = 0
        self._follow_mode: bool = self._nav_cfg.follow_mode
        self._simulation_active: bool = False
        self._simulation_start_time: float = 0.0
        self._tts_engine: Optional[object] = None

        # 音声エンジン初期化
        if self._nav_cfg.voice_enabled and HAS_TTS:
            try:
                self._tts_engine = pyttsx3.init()
                self._tts_engine.setProperty("rate", 150)
            except Exception as e:
                logger.warning("音声エンジン初期化失敗: %s", e)

    def set_start(self, lat: float, lon: float) -> None:
        """出発地点を設定"""
        self._start = (lat, lon)
        logger.info("出発地点設定: (%.6f, %.6f)", lat, lon)

    def set_end(self, lat: float, lon: float) -> None:
        """目的地を設定"""
        self._end = (lat, lon)
        logger.info("目的地設定: (%.6f, %.6f)", lat, lon)

    def compute_route(self, profile: Optional[RoutingProfile] = None) -> Optional[RouteInfo]:
        """
        ルートを計算する。

        Args:
            profile: ルーティングプロファイル（未指定時はデフォルト設定を使用）

        Returns:
            ルート情報。計算失敗時はNone。

        Raises:
            RuntimeError: osmnxが利用不可の場合
        """
        if not HAS_OSMNX:
            raise RuntimeError("osmnxが必要です: pip install osmnx")

        if self._start is None or self._end is None:
            logger.error("出発地点と目的地の両方を設定してください")
            return None

        profile = profile or self._nav_cfg.default_profile
        network_type = self._profile_to_network_type(profile)

        try:
            # 道路ネットワークの取得（両地点を含む範囲）
            center_lat = (self._start[0] + self._end[0]) / 2
            center_lon = (self._start[1] + self._end[1]) / 2
            dist = self._haversine(
                self._start[0], self._start[1],
                self._end[0], self._end[1]
            )
            # バッファ距離（最低1km、ルート距離の1.5倍）
            buffer_dist = max(1000, dist * 1.5)

            logger.info("道路ネットワーク取得中 (%.2f km範囲)...", buffer_dist / 1000)
            self._graph = ox.graph_from_point(
                (center_lat, center_lon),
                dist=buffer_dist,
                network_type=network_type,
            )

            # 最近傍ノード検索
            orig_node = ox.nearest_nodes(self._graph, self._start[1], self._start[0])
            dest_node = ox.nearest_nodes(self._graph, self._end[1], self._end[0])

            # 最短経路計算
            weight = "length"
            path = nx.shortest_path(self._graph, orig_node, dest_node, weight=weight)

            # 座標列の取得
            coords: list[tuple[float, float]] = []
            for node in path:
                node_data = self._graph.nodes[node]
                coords.append((node_data["y"], node_data["x"]))

            # 距離と時間の計算
            total_distance = sum(
                self._haversine(coords[i][0], coords[i][1],
                                coords[i + 1][0], coords[i + 1][1])
                for i in range(len(coords) - 1)
            )
            speed = self._profile_speed(profile)
            estimated_time = total_distance / speed

            # ターンバイターン指示の生成
            instructions = self._generate_instructions(coords, total_distance)

            self._route = RouteInfo(
                coords=coords,
                total_distance_m=total_distance,
                estimated_time_s=estimated_time,
                instructions=instructions,
                profile=profile,
            )
            self._current_index = 0

            logger.info(
                "ルート計算完了: %.1f km, 約%.0f分, %d区間",
                total_distance / 1000,
                estimated_time / 60,
                len(instructions),
            )
            return self._route

        except nx.NetworkXNoPath:
            logger.error("経路が見つかりませんでした")
            return None
        except Exception as e:
            logger.error("ルート計算失敗: %s", e)
            return None

    def render_route(self, image: np.ndarray, map_state: object,
                     screen_w: int, screen_h: int) -> np.ndarray:
        """
        ルートをマップ画像上にオーバーレイ描画する。

        Args:
            image: 描画先の画像
            map_state: 現在のマップ状態（screen_to_geo対応）
            screen_w: スクリーン幅
            screen_h: スクリーン高

        Returns:
            ルートが描画された画像
        """
        if self._route is None:
            return image

        result = image.copy()
        coords = self._route.coords

        # 地理座標→スクリーン座標変換（MapStateのgeo_bounds使用）
        geo_bounds = getattr(map_state, "geo_bounds", None)
        if geo_bounds is None:
            # OSMタイルモードの場合のフォールバック
            osm = getattr(map_state, "_osm_source", None)
            if osm is not None:
                screen_pts = self._geo_to_screen_osm(coords, osm, screen_w, screen_h)
            else:
                return result
        else:
            screen_pts = self._geo_to_screen_bounds(
                coords, geo_bounds, screen_w, screen_h
            )

        if len(screen_pts) < 2:
            return result

        # ルートポリライン描画（グロウエフェクト付き）
        pts_array = np.array(screen_pts, np.int32)

        # 外側のグロウ
        cv2.polylines(result, [pts_array], False, (255, 100, 0), 8)
        # メインライン
        cv2.polylines(result, [pts_array], False, (0, 200, 255), 3)
        # 内側のハイライト
        cv2.polylines(result, [pts_array], False, (0, 255, 255), 1)

        # 出発地点マーカー
        if screen_pts:
            cv2.circle(result, screen_pts[0], 10, (0, 255, 0), -1)
            cv2.circle(result, screen_pts[0], 12, (255, 255, 255), 2)
            cv2.putText(result, "START", (screen_pts[0][0] + 15, screen_pts[0][1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)

        # 目的地マーカー
        if len(screen_pts) > 1:
            cv2.circle(result, screen_pts[-1], 10, (0, 0, 255), -1)
            cv2.circle(result, screen_pts[-1], 12, (255, 255, 255), 2)
            cv2.putText(result, "END", (screen_pts[-1][0] + 15, screen_pts[-1][1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)

        # シミュレーション位置表示
        if self._simulation_active:
            sim_pos = self._get_simulation_position()
            if sim_pos is not None:
                cv2.circle(result, sim_pos, 8, (0, 255, 255), -1)
                cv2.circle(result, sim_pos, 12, (0, 255, 255), 2)

        # ルート情報HUD
        self._draw_route_info(result, screen_w, screen_h)

        return result

    def _draw_route_info(self, image: np.ndarray, screen_w: int, screen_h: int) -> None:
        """ルート情報HUD描画"""
        if self._route is None:
            return

        # 情報パネル背景
        panel_x = 10
        panel_y = screen_h - 180
        panel_w = 280
        panel_h = 140

        overlay = image.copy()
        cv2.rectangle(overlay, (panel_x, panel_y),
                      (panel_x + panel_w, panel_y + panel_h),
                      (25, 28, 32), -1)
        cv2.addWeighted(overlay, 0.8, image, 0.2, 0, image)

        # テキスト描画
        dist_km = self._route.total_distance_m / 1000
        time_min = self._route.estimated_time_s / 60
        profile_name = self._route.profile.value.upper()

        texts = [
            (f"ROUTE: {profile_name}", (255, 200, 0)),
            (f"Distance: {dist_km:.1f} km", (240, 240, 240)),
            (f"Est. Time: {time_min:.0f} min", (240, 240, 240)),
            (f"Segments: {len(self._route.instructions)}", (100, 100, 100)),
        ]

        # 次のターン指示
        if self._current_index < len(self._route.instructions):
            inst = self._route.instructions[self._current_index]
            texts.append((f"Next: {inst.description}", (0, 255, 200)))

        for i, (text, color) in enumerate(texts):
            cv2.putText(image, text,
                        (panel_x + 10, panel_y + 22 + i * 24),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1)

    def start_simulation(self) -> None:
        """シミュレーション走行を開始"""
        if self._route is None:
            return
        self._simulation_active = True
        self._simulation_start_time = time.time()
        self._current_index = 0

    def stop_simulation(self) -> None:
        """シミュレーション走行を停止"""
        self._simulation_active = False

    def _get_simulation_position(self) -> Optional[tuple[int, int]]:
        """シミュレーション走行の現在位置を取得"""
        if not self._simulation_active or self._route is None:
            return None
        elapsed = (time.time() - self._simulation_start_time) * self._nav_cfg.simulation_speed
        progress = min(elapsed / self._route.estimated_time_s, 1.0)
        idx = int(progress * (len(self._route.coords) - 1))
        if idx < len(self._route.coords):
            # スクリーン座標への変換が必要だが、ここではインデックスで返す
            self._current_index = min(idx, len(self._route.instructions) - 1)
            return None  # 外部から変換される
        self._simulation_active = False
        return None

    def _generate_instructions(self, coords: list[tuple[float, float]],
                                total_distance: float) -> list[TurnInstruction]:
        """座標列からターンバイターン指示を生成"""
        instructions: list[TurnInstruction] = []
        if len(coords) < 3:
            if coords:
                instructions.append(TurnInstruction(
                    turn_type=TurnType.DESTINATION,
                    distance_m=total_distance,
                    description="目的地に到着",
                    location=coords[-1],
                ))
            return instructions

        for i in range(1, len(coords) - 1):
            bearing1 = self._bearing(coords[i - 1], coords[i])
            bearing2 = self._bearing(coords[i], coords[i + 1])
            turn_angle = (bearing2 - bearing1 + 360) % 360

            # ターン種別判定
            if turn_angle < 30 or turn_angle > 330:
                turn_type = TurnType.STRAIGHT
            elif 30 <= turn_angle < 60:
                turn_type = TurnType.SLIGHT_RIGHT
            elif 60 <= turn_angle < 120:
                turn_type = TurnType.RIGHT
            elif 120 <= turn_angle < 160:
                turn_type = TurnType.SHARP_RIGHT
            elif 200 <= turn_angle < 240:
                turn_type = TurnType.SHARP_LEFT
            elif 240 <= turn_angle < 300:
                turn_type = TurnType.LEFT
            elif 300 <= turn_angle < 330:
                turn_type = TurnType.SLIGHT_LEFT
            else:
                turn_type = TurnType.U_TURN

            # 直進は省略
            if turn_type == TurnType.STRAIGHT:
                continue

            dist = self._haversine(
                coords[i - 1][0], coords[i - 1][1],
                coords[i][0], coords[i][1]
            )
            desc = self._turn_description(turn_type, dist)
            instructions.append(TurnInstruction(
                turn_type=turn_type,
                distance_m=dist,
                description=desc,
                location=coords[i],
            ))

        # 最終到着指示
        instructions.append(TurnInstruction(
            turn_type=TurnType.DESTINATION,
            distance_m=0,
            description="目的地に到着",
            location=coords[-1],
        ))

        return instructions

    @staticmethod
    def _turn_description(turn_type: TurnType, distance: float) -> str:
        """ターン種別から自然言語説明を生成"""
        dist_str = f"{distance:.0f}m" if distance < 1000 else f"{distance / 1000:.1f}km"
        turn_map = {
            TurnType.SLIGHT_LEFT: f"{dist_str}先を左斜め",
            TurnType.LEFT: f"{dist_str}先を左折",
            TurnType.SHARP_LEFT: f"{dist_str}先を鋭く左折",
            TurnType.SLIGHT_RIGHT: f"{dist_str}先を右斜め",
            TurnType.RIGHT: f"{dist_str}先を右折",
            TurnType.SHARP_RIGHT: f"{dist_str}先を鋭く右折",
            TurnType.U_TURN: f"{dist_str}先でUターン",
            TurnType.DESTINATION: "目的地に到着",
        }
        return turn_map.get(turn_type, f"{dist_str}先を直進")

    def speak(self, text: str) -> None:
        """テキストを音声で読み上げ"""
        if self._tts_engine is not None:
            try:
                self._tts_engine.say(text)
                self._tts_engine.runAndWait()
            except Exception as e:
                logger.debug("音声読み上げ失敗: %s", e)

    @staticmethod
    def _haversine(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
        """2地点間のHaversine距離（メートル）"""
        R = 6371000
        phi1, phi2 = math.radians(lat1), math.radians(lat2)
        dphi = math.radians(lat2 - lat1)
        dlam = math.radians(lon2 - lon1)
        a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlam / 2) ** 2
        return R * 2 * math.atan2(math.sqrt(a), math.sqrt(1 - a))

    @staticmethod
    def _bearing(p1: tuple[float, float], p2: tuple[float, float]) -> float:
        """2地点間の方位角（度）"""
        lat1, lon1 = math.radians(p1[0]), math.radians(p1[1])
        lat2, lon2 = math.radians(p2[0]), math.radians(p2[1])
        dlon = lon2 - lon1
        x = math.sin(dlon) * math.cos(lat2)
        y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
        return (math.degrees(math.atan2(x, y)) + 360) % 360

    @staticmethod
    def _profile_to_network_type(profile: RoutingProfile) -> str:
        """RoutingProfile → osmnx network_type変換"""
        mapping = {
            RoutingProfile.DRIVING: "drive",
            RoutingProfile.WALKING: "walk",
            RoutingProfile.CYCLING: "bike",
        }
        return mapping.get(profile, "drive")

    @staticmethod
    def _profile_speed(profile: RoutingProfile) -> float:
        """プロファイル別の平均速度（m/s）"""
        speeds = {
            RoutingProfile.DRIVING: 13.9,   # ~50 km/h
            RoutingProfile.WALKING: 1.4,    # ~5 km/h
            RoutingProfile.CYCLING: 4.2,    # ~15 km/h
        }
        return speeds.get(profile, 13.9)

    @staticmethod
    def _geo_to_screen_osm(
        coords: list[tuple[float, float]],
        osm_source: object,
        screen_w: int,
        screen_h: int,
    ) -> list[tuple[int, int]]:
        """地理座標をOSMタイルソースのスクリーン座標に変換"""
        center_lat = getattr(osm_source, "center_lat", 0)
        center_lon = getattr(osm_source, "center_lon", 0)
        zoom = getattr(osm_source, "zoom_level", 4)
        tile_size = 256
        n = 2 ** zoom
        scale = n * tile_size

        def project(lat: float, lon: float) -> tuple[int, int]:
            x = (lon + 180) / 360 * scale
            lat_r = math.radians(lat)
            y = (1 - math.log(math.tan(lat_r) + 1 / math.cos(lat_r)) / math.pi) / 2 * scale
            return int(x), int(y)

        cx, cy = project(center_lat, center_lon)
        pts = []
        for lat, lon in coords:
            px, py = project(lat, lon)
            sx = screen_w // 2 + (px - cx)
            sy = screen_h // 2 + (py - cy)
            pts.append((sx, sy))
        return pts

    @staticmethod
    def _geo_to_screen_bounds(
        coords: list[tuple[float, float]],
        geo_bounds: object,
        screen_w: int,
        screen_h: int,
    ) -> list[tuple[int, int]]:
        """地理座標をBoundingBoxベースのスクリーン座標に変換"""
        min_x = getattr(geo_bounds, "min_x", 0)
        max_x = getattr(geo_bounds, "max_x", 1)
        min_y = getattr(geo_bounds, "min_y", 0)
        max_y = getattr(geo_bounds, "max_y", 1)
        w = max_x - min_x
        h = max_y - min_y
        pts = []
        for lat, lon in coords:
            sx = int((lon - min_x) / max(w, 1e-8) * screen_w)
            sy = int((1 - (lat - min_y) / max(h, 1e-8)) * screen_h)
            pts.append((sx, sy))
        return pts

    @property
    def route(self) -> Optional[RouteInfo]:
        return self._route

    @property
    def has_route(self) -> bool:
        return self._route is not None

    @property
    def start_point(self) -> Optional[tuple[float, float]]:
        return self._start

    @property
    def end_point(self) -> Optional[tuple[float, float]]:
        return self._end

    def clear(self) -> None:
        """ルートと地点をクリア"""
        self._start = None
        self._end = None
        self._route = None
        self._current_index = 0
        self._simulation_active = False