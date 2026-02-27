"""
HUD (Heads-Up Display) 描画モジュール
未来的なオーバーレイUI要素の描画を担当する。
スキャンライン、コーナーブラケット、コンパス、ミニマップ等を含む。
"""

from __future__ import annotations

import math
import time
from typing import Any, Optional

import cv2
import mediapipe as mp
import numpy as np

from core.config import AppConfig, UIConfig, GestureMode
from core.gesture_engine import GestureCommand


class HUDRenderer:
    """
    HUD描画の責務を集約するクラス。
    マップビュー上にオーバーレイ描画を行う。
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or AppConfig()
        self._ui = self._config.ui
        self._mp_hands = mp.solutions.hands

    # ─── メインHUD描画 ──────────────────────────────────────────

    def draw(
        self,
        frame: np.ndarray,
        map_state: Any,
        gesture_cmd: GestureCommand,
        fps: float,
        mode_name: str,
        osm_source: Any = None,
        show_cam: bool = False,
        cam_frame: Optional[np.ndarray] = None,
        gesture_mode: GestureMode = GestureMode.NAVIGATION,
        nav_engine: Any = None,
        active_downloads: int = 0,
        provider_name: str = "",
        map_locked: bool = False,
    ) -> None:
        """
        HUD要素を一括描画する。

        Args:
            frame: 描画先フレーム（in-place変更）
            map_state: 現在のマップ状態
            gesture_cmd: 現在のジェスチャーコマンド
            fps: 現在のFPS
            mode_name: 表示モード名
            osm_source: OSMタイルソース（タイルモード時）
            show_cam: カメラプレビュー表示フラグ
            cam_frame: カメラフレーム
            gesture_mode: 現在のジェスチャーモード
            nav_engine: ナビゲーションエンジン
            active_downloads: アクティブダウンロード数
            provider_name: 現在のプロバイダー名
        """
        w, h = self._ui.width, self._ui.height
        t = time.time()

        self._draw_scanlines(frame)

        # トップバー
        self._draw_top_bar(frame, mode_name, fps, gesture_mode, active_downloads)

        # 右パネル：マップデータ
        self._draw_data_panel(frame, map_state, osm_source)

        # コンパス
        self._draw_compass(frame, map_state.rotation, w - 70, h - 80)

        # ジェスチャーインジケーター
        self._draw_gesture_indicator(frame, gesture_cmd)

        # カーソルクロスヘア
        self._draw_cursor(frame, gesture_cmd)

        # カメラプレビュー
        if show_cam and cam_frame is not None:
            self._draw_camera_preview(frame, cam_frame)

        # モード別オーバーレイ
        if gesture_mode == GestureMode.DATA_PANEL:
            self._draw_data_source_panel(frame, provider_name)
        elif gesture_mode == GestureMode.DOWNLOAD_SELECT:
            self._draw_download_selection(frame, gesture_cmd)
        elif gesture_mode in (GestureMode.ROUTE_SET_START, GestureMode.ROUTE_SET_END):
            self._draw_route_set_indicator(frame, gesture_mode)
        elif gesture_mode == GestureMode.LASSO_SELECT:
            self._draw_lasso_overlay(frame, gesture_cmd)
        elif gesture_mode == GestureMode.MEASURE_DISTANCE:
            self._draw_measure_indicator(frame)

        # ボトムバー
        self._draw_bottom_bar(frame, gesture_mode, t)

        # マップロックインジケーター
        if map_locked:
            self._draw_lock_indicator(frame)

    # ─── 個別UI要素 ─────────────────────────────────────────────

    def _draw_scanlines(self, frame: np.ndarray, intensity: int = 8) -> None:
        """CRTスキャンラインエフェクト"""
        for y in range(0, self._ui.height, 3):
            frame[y, :] = np.clip(
                frame[y, :].astype(np.int16) - intensity, 0, 255
            ).astype(np.uint8)

    def _draw_corner_brackets(
        self, frame: np.ndarray,
        x: int, y: int, w: int, h: int,
        color: tuple[int, int, int],
        size: int = 15, thickness: int = 2,
    ) -> None:
        """SF風コーナーブラケット装飾"""
        cv2.line(frame, (x, y), (x + size, y), color, thickness)
        cv2.line(frame, (x, y), (x, y + size), color, thickness)
        cv2.line(frame, (x + w, y), (x + w - size, y), color, thickness)
        cv2.line(frame, (x + w, y), (x + w, y + size), color, thickness)
        cv2.line(frame, (x, y + h), (x + size, y + h), color, thickness)
        cv2.line(frame, (x, y + h), (x, y + h - size), color, thickness)
        cv2.line(frame, (x + w, y + h), (x + w - size, y + h), color, thickness)
        cv2.line(frame, (x + w, y + h), (x + w, y + h - size), color, thickness)

    def _draw_top_bar(
        self, frame: np.ndarray, mode_name: str, fps: float,
        gesture_mode: GestureMode, active_downloads: int,
    ) -> None:
        """トップバー描画"""
        w = self._ui.width
        ui = self._ui

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, 0), (w, 50), ui.c_panel, -1)
        cv2.addWeighted(overlay, 0.75, frame, 0.25, 0, frame)

        cv2.putText(frame, "GIS MAP VIEWER v2.0", (15, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, ui.c_cyan, 2)
        cv2.putText(frame, f"[{mode_name}]", (280, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, ui.c_orange, 1)

        # ジェスチャーモード表示
        mode_label = gesture_mode.name.replace("_", " ")
        cv2.putText(frame, f"MODE: {mode_label}", (440, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, ui.c_magenta, 1)

        # ダウンロード状態
        if active_downloads > 0:
            cv2.putText(frame, f"DL: {active_downloads}", (w - 220, 32),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, ui.c_green, 1)

        # FPS
        fps_color = ui.c_green if fps > 20 else (ui.c_orange if fps > 10 else ui.c_red)
        cv2.putText(frame, f"FPS: {fps:.0f}", (w - 120, 32),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, fps_color, 1)

    def _draw_data_panel(self, frame: np.ndarray, map_state: Any,
                          osm_source: Any = None) -> None:
        """右側マップデータパネル"""
        ui = self._ui
        px = ui.width - 220
        py = 65

        overlay = frame.copy()
        cv2.rectangle(overlay, (px, py), (ui.width - 10, py + 160), ui.c_panel, -1)
        cv2.addWeighted(overlay, 0.65, frame, 0.35, 0, frame)
        self._draw_corner_brackets(frame, px, py, 210, 160, ui.c_cyan, 12, 1)

        cv2.putText(frame, "MAP DATA", (px + 10, py + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, ui.c_accent, 1)

        if osm_source:
            lines = [
                f"LAT:  {osm_source.center_lat:.4f}",
                f"LON:  {osm_source.center_lon:.4f}",
                f"ZOOM: {osm_source.zoom_level}",
                f"CRS:  EPSG:3857",
                f"MODE: LIVE TILES",
            ]
        else:
            crs = getattr(map_state, "crs_manager", None)
            crs_str = crs.target_crs_str if crs else "N/A"
            lines = [
                f"X:    {map_state.cx:.0f}",
                f"Y:    {map_state.cy:.0f}",
                f"ZOOM: {map_state.zoom:.2f}x",
                f"ROT:  {map_state.rotation:.1f} deg",
                f"TILT: {map_state.tilt:.1f} deg",
                f"CRS:  {crs_str}",
            ]

        for i, line in enumerate(lines):
            cv2.putText(frame, line, (px + 15, py + 42 + i * 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.38, ui.c_white, 1)

    def _draw_compass(self, frame: np.ndarray, rotation: float,
                       cx: int, cy: int, radius: int = 40) -> None:
        """回転追従コンパスローズ"""
        ui = self._ui
        cv2.circle(frame, (cx, cy), radius, ui.c_cyan, 1)
        cv2.circle(frame, (cx, cy), radius - 3, ui.c_dim, 1)

        for label, angle in [("N", 0), ("E", 90), ("S", 180), ("W", 270)]:
            rad = math.radians(angle - rotation)
            dx = int(math.sin(rad) * (radius - 12))
            dy = int(-math.cos(rad) * (radius - 12))
            color = ui.c_red if label == "N" else ui.c_dim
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
                     ui.c_cyan if angle % 90 == 0 else ui.c_dim, 1)

        rad = math.radians(-rotation)
        px_n = int(cx + math.sin(rad) * (radius + 8))
        py_n = int(cy - math.cos(rad) * (radius + 8))
        cv2.circle(frame, (px_n, py_n), 3, ui.c_red, -1)

    def _draw_gesture_indicator(self, frame: np.ndarray, cmd: GestureCommand) -> None:
        """ジェスチャー状態パネル + 手のスケルトン描画"""
        ui = self._ui
        gx, gy = 20, ui.height - 110

        overlay = frame.copy()
        cv2.rectangle(overlay, (gx, gy), (gx + 200, gy + 70), ui.c_panel, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        self._draw_corner_brackets(frame, gx, gy, 200, 70, ui.c_cyan, 10, 1)

        color_map = {
            "PAN": ui.c_green, "ZOOM": ui.c_orange, "ROTATE": ui.c_magenta,
            "TILT": ui.c_blue, "POINT": ui.c_cyan, "SELECT": ui.c_red,
            "READY": ui.c_dim, "IDLE": ui.c_dim, "NO HANDS": ui.c_dim,
            "TILT READY": ui.c_dim, "DATA PANEL": ui.c_accent,
            "LASSO": ui.c_green, "MEASURE": ui.c_cyan,
            "SET START": ui.c_green, "SET END": ui.c_red,
        }
        gesture_color = ui.c_dim
        for key, color in color_map.items():
            if key in cmd.gesture:
                gesture_color = color
                break

        cv2.putText(frame, cmd.gesture, (gx + 10, gy + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, gesture_color, 2)
        if cmd.detail:
            cv2.putText(frame, cmd.detail, (gx + 10, gy + 55),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, ui.c_dim, 1)

        # 手のスケルトン描画
        for hand in cmd.hands:
            lm = hand.get("landmarks")
            if lm is None:
                continue
            for conn in self._mp_hands.HAND_CONNECTIONS:
                p1 = lm.landmark[conn[0]]
                p2 = lm.landmark[conn[1]]
                x1 = int((1 - p1.x) * ui.width)
                y1 = int(p1.y * ui.height)
                x2 = int((1 - p2.x) * ui.width)
                y2 = int(p2.y * ui.height)
                cv2.line(frame, (x1, y1), (x2, y2), ui.c_cyan, 1)
            for i in range(21):
                pt = lm.landmark[i]
                px = int((1 - pt.x) * ui.width)
                py_pt = int(pt.y * ui.height)
                r = 4 if i in (4, 8, 12, 16, 20) else 2
                cv2.circle(frame, (px, py_pt), r, ui.c_green, -1)

    def _draw_cursor(self, frame: np.ndarray, cmd: GestureCommand) -> None:
        """カーソルクロスヘア描画"""
        cursor = cmd.cursor
        if cursor is None:
            return
        ui = self._ui
        cx, cy = cursor
        s = 20
        cv2.line(frame, (cx - s, cy), (cx - 6, cy), ui.c_cursor, 1)
        cv2.line(frame, (cx + 6, cy), (cx + s, cy), ui.c_cursor, 1)
        cv2.line(frame, (cx, cy - s), (cx, cy - 6), ui.c_cursor, 1)
        cv2.line(frame, (cx, cy + 6), (cx, cy + s), ui.c_cursor, 1)
        cv2.circle(frame, (cx, cy), 4, ui.c_cursor, -1)
        cv2.putText(frame, f"({cx},{cy})", (cx + 12, cy - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, ui.c_cursor, 1)

    def _draw_camera_preview(self, frame: np.ndarray, cam_frame: np.ndarray) -> None:
        """カメラプレビュー描画"""
        ui = self._ui
        cam_small = cv2.resize(cam_frame, (160, 120))
        cam_small = cv2.flip(cam_small, 1)
        ry, rx = 60, 10
        region = frame[ry:ry + 120, rx:rx + 160]
        if region.shape[:2] == (120, 160):
            frame[ry:ry + 120, rx:rx + 160] = cv2.addWeighted(
                cam_small, 0.8, region, 0.2, 0
            )
        cv2.rectangle(frame, (rx, ry), (rx + 160, ry + 120), ui.c_cyan, 1)
        cv2.putText(frame, "CAM", (rx + 4, ry + 14),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, ui.c_cyan, 1)

    def _draw_data_source_panel(self, frame: np.ndarray, provider_name: str) -> None:
        """データソースパネル描画"""
        ui = self._ui
        pw, ph = 350, 200
        px = (ui.width - pw) // 2
        py = (ui.height - ph) // 2

        overlay = frame.copy()
        cv2.rectangle(overlay, (px, py), (px + pw, py + ph), ui.c_panel, -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        self._draw_corner_brackets(frame, px, py, pw, ph, ui.c_accent, 15, 2)

        cv2.putText(frame, "DATA SOURCES", (px + 20, py + 35),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, ui.c_accent, 2)
        cv2.putText(frame, f"Provider: {provider_name}", (px + 20, py + 70),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, ui.c_white, 1)
        cv2.putText(frame, "SWIPE: Change | PINCH: Select", (px + 20, py + 100),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, ui.c_dim, 1)
        cv2.putText(frame, "FIST: Close panel", (px + 20, py + 125),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, ui.c_dim, 1)

    def _draw_download_selection(self, frame: np.ndarray, cmd: GestureCommand) -> None:
        """ダウンロード領域選択オーバーレイ"""
        ui = self._ui
        if cmd.bbox_selection:
            x1, y1, x2, y2 = cmd.bbox_selection
            overlay = frame.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), ui.c_accent, -1)
            cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)
            cv2.rectangle(frame, (x1, y1), (x2, y2), ui.c_accent, 2)
            cv2.putText(frame, "DOWNLOAD AREA", (x1 + 5, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, ui.c_accent, 1)

    def _draw_route_set_indicator(self, frame: np.ndarray, mode: GestureMode) -> None:
        """ルート地点設定インジケーター"""
        ui = self._ui
        label = "SET START POINT" if mode == GestureMode.ROUTE_SET_START else "SET END POINT"
        color = ui.c_green if mode == GestureMode.ROUTE_SET_START else ui.c_red
        cv2.putText(frame, label, (ui.width // 2 - 100, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, color, 2)
        cv2.putText(frame, "POINT + PINCH to set", (ui.width // 2 - 80, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, ui.c_dim, 1)

    def _draw_lasso_overlay(self, frame: np.ndarray, cmd: GestureCommand) -> None:
        """投げ縄選択オーバーレイ"""
        ui = self._ui
        if cmd.lasso_points and len(cmd.lasso_points) > 1:
            pts = np.array(cmd.lasso_points, np.int32)
            cv2.polylines(frame, [pts], False, ui.c_green, 2)
            for pt in cmd.lasso_points:
                cv2.circle(frame, pt, 2, ui.c_green, -1)

    def _draw_measure_indicator(self, frame: np.ndarray) -> None:
        """計測モードインジケーター"""
        ui = self._ui
        cv2.putText(frame, "MEASURE MODE", (ui.width // 2 - 80, 80),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, ui.c_cyan, 2)
        cv2.putText(frame, "PINCH to add point | FIST to exit",
                    (ui.width // 2 - 120, 105),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, ui.c_dim, 1)

    def _draw_bottom_bar(self, frame: np.ndarray, gesture_mode: GestureMode,
                          t: float) -> None:
        """ボトムバー描画"""
        ui = self._ui
        by = ui.height - 35

        overlay = frame.copy()
        cv2.rectangle(overlay, (0, by), (ui.width, ui.height), ui.c_panel, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        hints_map = {
            GestureMode.NAVIGATION: (
                "PALM:Pan | 2-HAND:Zoom/Rot | FIST:Tilt | "
                "POINT:Cursor | PINCH:Select | PEACE:Lasso | "
                "Q:Quit R:Reset C:Cam N:Nav D:Download S:Search"
            ),
            GestureMode.DATA_PANEL: "SWIPE:Change Provider | PINCH:Select | FIST:Close",
            GestureMode.DOWNLOAD_SELECT: "POINT:Aim | PINCH:Set Corner | FIST:Cancel",
            GestureMode.ROUTE_SET_START: "POINT:Aim | PINCH:Set Start | FIST:Cancel",
            GestureMode.ROUTE_SET_END: "POINT:Aim | PINCH:Set End | FIST:Cancel",
            GestureMode.LASSO_SELECT: "POINT:Draw | PINCH:Confirm | FIST:Cancel",
            GestureMode.MEASURE_DISTANCE: "PINCH:Add Point | FIST:Exit",
        }
        hints = hints_map.get(gesture_mode, hints_map[GestureMode.NAVIGATION])
        cv2.putText(frame, hints, (15, by + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.32, ui.c_dim, 1)

        # パルスドット
        pulse = int(abs(math.sin(t * 3)) * 255)
        cv2.circle(frame, (ui.width - 20, by + 18), 4, (0, pulse, 0), -1)

    def _draw_lock_indicator(self, frame: np.ndarray) -> None:
        """マップロック状態の視覚インジケーター"""
        ui = self._ui
        t = time.time()
        # 点滅アルファ
        pulse = 0.5 + 0.3 * math.sin(t * 4)

        # 中央上部にロックバナー
        bw, bh = 180, 28
        bx = (ui.width - bw) // 2
        by = 105

        overlay = frame.copy()
        cv2.rectangle(overlay, (bx, by), (bx + bw, by + bh), (40, 30, 60), -1)
        cv2.addWeighted(overlay, pulse, frame, 1.0 - pulse, 0, frame)
        cv2.rectangle(frame, (bx, by), (bx + bw, by + bh), ui.c_red, 1)
        cv2.putText(frame, "MAP LOCKED", (bx + 30, by + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, ui.c_red, 1)

        # 画面端に薄い赤枠（ロック状態の視覚的境界）
        cv2.rectangle(frame, (0, 0), (ui.width - 1, ui.height - 1), (30, 20, 80), 2)

    # ─── ミニマップ ─────────────────────────────────────────────

    def draw_minimap(
        self, frame: np.ndarray, map_img: np.ndarray,
        map_state: Any, x: int, y: int, size: int = 120,
    ) -> None:
        """コーナーミニマップ + 現在ビューポートインジケーター"""
        ui = self._ui
        mini = cv2.resize(map_img, (size, size), interpolation=cv2.INTER_AREA)
        region = frame[y:y + size, x:x + size]
        if region.shape[:2] == (size, size):
            frame[y:y + size, x:x + size] = cv2.addWeighted(
                mini, 0.6, region, 0.4, 0
            )

        mw, mh = map_img.shape[1], map_img.shape[0]
        vw = ui.width / max(map_state.zoom, 0.01) / mw * size
        vh = ui.height / max(map_state.zoom, 0.01) / mh * size
        vcx = map_state.cx / mw * size
        vcy = map_state.cy / mh * size
        rx1, ry1 = int(x + vcx - vw / 2), int(y + vcy - vh / 2)
        rx2, ry2 = int(x + vcx + vw / 2), int(y + vcy + vh / 2)
        cv2.rectangle(frame, (rx1, ry1), (rx2, ry2), ui.c_cyan, 1)
        cv2.rectangle(frame, (x, y), (x + size, y + size), ui.c_cyan, 1)

    # ─── スケールバー ───────────────────────────────────────────

    def draw_scale_bar(
        self, frame: np.ndarray,
        meters_per_pixel: float,
        x: int, y: int,
    ) -> None:
        """スケールバー描画"""
        ui = self._ui
        # 適切な距離を選択
        targets = [10, 20, 50, 100, 200, 500, 1000, 2000, 5000, 10000, 50000, 100000]
        bar_pixels = 100

        for target_m in targets:
            px = target_m / max(meters_per_pixel, 0.001)
            if 50 <= px <= 200:
                bar_pixels = int(px)
                bar_m = target_m
                break
        else:
            bar_m = int(bar_pixels * meters_per_pixel)

        # バー描画
        cv2.line(frame, (x, y), (x + bar_pixels, y), ui.c_white, 2)
        cv2.line(frame, (x, y - 5), (x, y + 5), ui.c_white, 1)
        cv2.line(frame, (x + bar_pixels, y - 5), (x + bar_pixels, y + 5), ui.c_white, 1)

        # ラベル
        label = f"{bar_m}m" if bar_m < 1000 else f"{bar_m / 1000:.0f}km"
        cv2.putText(frame, label, (x + bar_pixels // 2 - 15, y - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, ui.c_white, 1)