"""
ジェスチャーUI描画モジュール
ジェスチャー操作に連動するビジュアルフィードバック要素の描画を担当する。
モード別オーバーレイ、選択領域ビジュアライゼーション、
ジェスチャーガイド表示等を提供する。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from core.config import AppConfig, GestureMode, UIConfig
from core.gesture_engine import GestureCommand


@dataclass
class GestureVisualState:
    """ジェスチャービジュアルの内部状態"""
    # 投げ縄選択の軌跡
    lasso_trail: list[tuple[int, int]] = field(default_factory=list)
    # 矩形選択の開始/終了
    bbox_start: Optional[tuple[int, int]] = None
    bbox_end: Optional[tuple[int, int]] = None
    # ルートマーカー
    route_start_screen: Optional[tuple[int, int]] = None
    route_end_screen: Optional[tuple[int, int]] = None
    # 計測ポイント
    measure_points: list[tuple[int, int]] = field(default_factory=list)
    # ポリライン描画
    polyline_points: list[tuple[int, int]] = field(default_factory=list)
    # アニメーション用タイムスタンプ
    last_click_time: float = 0.0
    # スワイプフィードバック
    swipe_direction: Optional[str] = None
    swipe_time: float = 0.0


class GestureUIRenderer:
    """
    ジェスチャー操作に連動するUI要素の描画クラス。

    責務:
        - ジェスチャーモード別のビジュアルフィードバック
        - 選択領域（矩形・投げ縄）の描画
        - ルート地点マーカーの描画
        - 計測ポイント/ラインの描画
        - スワイプ方向インジケーター
        - ジェスチャーガイドアニメーション
        - クリック/ピンチのリップルエフェクト
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or AppConfig()
        self._ui = self._config.ui
        self._state = GestureVisualState()

    @property
    def state(self) -> GestureVisualState:
        return self._state

    # ─── メイン描画エントリポイント ──────────────────────────────

    def draw(
        self,
        frame: np.ndarray,
        cmd: GestureCommand,
        gesture_mode: GestureMode,
    ) -> None:
        """
        現在のジェスチャーモードとコマンドに基づきビジュアルフィードバックを描画する。

        Args:
            frame: 描画先フレーム（in-place変更）
            cmd: 現在のジェスチャーコマンド
            gesture_mode: 現在のジェスチャーモード
        """
        now = time.time()

        # クリックリップル
        if cmd.click:
            self._state.last_click_time = now
        self._draw_click_ripple(frame, cmd, now)

        # スワイプフィードバック更新
        if cmd.swipe_direction:
            self._state.swipe_direction = cmd.swipe_direction
            self._state.swipe_time = now

        # モード別描画
        if gesture_mode == GestureMode.NAVIGATION:
            self._draw_navigation_feedback(frame, cmd)

        elif gesture_mode == GestureMode.DATA_PANEL:
            self._draw_data_panel_feedback(frame, cmd, now)

        elif gesture_mode == GestureMode.DOWNLOAD_SELECT:
            self._draw_download_select_feedback(frame, cmd)

        elif gesture_mode in (GestureMode.ROUTE_SET_START, GestureMode.ROUTE_SET_END):
            self._draw_route_set_feedback(frame, cmd, gesture_mode)

        elif gesture_mode == GestureMode.LASSO_SELECT:
            self._draw_lasso_feedback(frame, cmd)

        elif gesture_mode == GestureMode.DRAW_POLYLINE:
            self._draw_polyline_feedback(frame, cmd)

        elif gesture_mode == GestureMode.MEASURE_DISTANCE:
            self._draw_measure_feedback(frame, cmd)

        elif gesture_mode == GestureMode.MEASURE_AREA:
            self._draw_area_measure_feedback(frame, cmd)

        # 常時表示: モードインジケーターバッジ
        self._draw_mode_badge(frame, gesture_mode)

        # 手の軌跡エフェクト（パン時）
        if cmd.gesture == "PAN" and cmd.cursor is None:
            self._draw_pan_trail(frame, cmd)

    # ─── ナビゲーションモード ────────────────────────────────────

    def _draw_navigation_feedback(self, frame: np.ndarray, cmd: GestureCommand) -> None:
        """通常ナビゲーション時のビジュアルフィードバック"""
        ui = self._ui

        # ズーム時: 中央に拡大/縮小インジケーター
        if cmd.zoom_delta != 0 and abs(cmd.zoom_delta) > 0.01:
            cx, cy = ui.width // 2, ui.height // 2
            radius = int(30 + abs(cmd.zoom_delta) * 200)
            alpha_val = max(0.1, min(0.4, abs(cmd.zoom_delta)))
            color = ui.c_green if cmd.zoom_delta > 0 else ui.c_orange

            overlay = frame.copy()
            cv2.circle(overlay, (cx, cy), radius, color, 2)
            cv2.addWeighted(overlay, alpha_val, frame, 1.0 - alpha_val, 0, frame)

            label = "+" if cmd.zoom_delta > 0 else "-"
            cv2.putText(frame, label, (cx - 8, cy + 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, color, 2)

        # 回転時: 回転方向アーク
        if cmd.rotate_delta != 0 and abs(cmd.rotate_delta) > 0.5:
            cx, cy = ui.width // 2, ui.height // 2
            r = 80
            start_angle = -90
            span = int(cmd.rotate_delta * 5)
            color = ui.c_magenta
            cv2.ellipse(frame, (cx, cy), (r, r), 0,
                        start_angle, start_angle + span, color, 2)
            # 方向矢印
            end_rad = math.radians(start_angle + span)
            ax = int(cx + r * math.cos(end_rad))
            ay = int(cy + r * math.sin(end_rad))
            cv2.circle(frame, (ax, ay), 4, color, -1)

        # チルト時: 水平バー
        if cmd.tilt_delta != 0 and abs(cmd.tilt_delta) > 1:
            cx = ui.width // 2
            bar_y = ui.height - 60
            bar_w = 100
            offset = int(cmd.tilt_delta * 2)
            color = ui.c_blue
            cv2.line(frame, (cx - bar_w, bar_y + offset),
                     (cx + bar_w, bar_y - offset), color, 2)
            label = "TILT UP" if cmd.tilt_delta < 0 else "TILT DOWN"
            cv2.putText(frame, label, (cx - 30, bar_y - 15),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

    # ─── データパネルモード ──────────────────────────────────────

    def _draw_data_panel_feedback(
        self, frame: np.ndarray, cmd: GestureCommand, now: float,
    ) -> None:
        """データパネル操作時のフィードバック"""
        ui = self._ui

        # スワイプ方向インジケーター（フェードアウト付き）
        if self._state.swipe_direction and now - self._state.swipe_time < 0.8:
            fade = max(0.0, 1.0 - (now - self._state.swipe_time) / 0.8)
            alpha = fade * 0.6
            cx, cy = ui.width // 2, ui.height // 2

            overlay = frame.copy()
            if self._state.swipe_direction == "right":
                # 右矢印
                pts = np.array([
                    [cx + 40, cy], [cx + 20, cy - 20], [cx + 20, cy + 20],
                ], np.int32)
                cv2.fillPoly(overlay, [pts], ui.c_accent)
                cv2.putText(overlay, "NEXT", (cx + 50, cy + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, ui.c_accent, 1)
            else:
                # 左矢印
                pts = np.array([
                    [cx - 40, cy], [cx - 20, cy - 20], [cx - 20, cy + 20],
                ], np.int32)
                cv2.fillPoly(overlay, [pts], ui.c_accent)
                cv2.putText(overlay, "PREV", (cx - 90, cy + 5),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, ui.c_accent, 1)

            cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

        # 選択ハイライト（ピンチ時）
        if cmd.cursor and "SELECT" in cmd.gesture:
            cx, cy = cmd.cursor
            cv2.circle(frame, (cx, cy), 25, ui.c_accent, 2)
            cv2.circle(frame, (cx, cy), 20, ui.c_accent, 1)

    # ─── ダウンロード領域選択モード ──────────────────────────────

    def _draw_download_select_feedback(
        self, frame: np.ndarray, cmd: GestureCommand,
    ) -> None:
        """ダウンロード領域選択時の矩形描画"""
        ui = self._ui

        # 矩形選択プレビュー
        if cmd.bbox_selection:
            x1, y1, x2, y2 = cmd.bbox_selection
            # 半透明塗り
            overlay = frame.copy()
            cv2.rectangle(overlay, (x1, y1), (x2, y2), ui.c_accent, -1)
            cv2.addWeighted(overlay, 0.15, frame, 0.85, 0, frame)

            # 枠線（破線風）
            self._draw_dashed_rect(frame, x1, y1, x2, y2, ui.c_accent, 2)

            # サイズ表示
            w = abs(x2 - x1)
            h = abs(y2 - y1)
            cv2.putText(frame, f"{w}x{h}px", (x1 + 5, y1 - 8),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, ui.c_accent, 1)

            # コーナーマーカー
            for cx, cy in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
                cv2.circle(frame, (cx, cy), 5, ui.c_accent, -1)
                cv2.circle(frame, (cx, cy), 7, ui.c_white, 1)

        # ガイドテキスト
        cv2.putText(frame, "POINT: Aim corner | PINCH: Set",
                    (ui.width // 2 - 130, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, ui.c_dim, 1)

    # ─── ルート地点設定モード ────────────────────────────────────

    def _draw_route_set_feedback(
        self, frame: np.ndarray, cmd: GestureCommand,
        mode: GestureMode,
    ) -> None:
        """ルート地点設定時のマーカー描画"""
        ui = self._ui
        is_start = mode == GestureMode.ROUTE_SET_START
        color = ui.c_green if is_start else ui.c_red
        label = "START" if is_start else "END"

        # カーソル位置にターゲットマーカー
        if cmd.cursor:
            cx, cy = cmd.cursor
            # 同心円リング（アニメーション）
            t = time.time()
            for i in range(3):
                r = 15 + i * 12 + int(math.sin(t * 3 + i) * 3)
                alpha = max(0.2, 0.6 - i * 0.15)
                overlay = frame.copy()
                cv2.circle(overlay, (cx, cy), r, color, 1)
                cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

            # 中心ドット
            cv2.circle(frame, (cx, cy), 5, color, -1)
            cv2.circle(frame, (cx, cy), 7, ui.c_white, 1)

            # ラベル
            cv2.putText(frame, f"SET {label}", (cx + 15, cy - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)

            # クリック確定時のフラッシュ
            if cmd.click:
                if is_start:
                    self._state.route_start_screen = (cx, cy)
                else:
                    self._state.route_end_screen = (cx, cy)

        # 既に設定済みのマーカー表示
        if self._state.route_start_screen:
            sx, sy = self._state.route_start_screen
            cv2.circle(frame, (sx, sy), 8, ui.c_green, -1)
            cv2.circle(frame, (sx, sy), 10, ui.c_white, 2)
            cv2.putText(frame, "S", (sx - 4, sy + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, ui.c_white, 1)

        if self._state.route_end_screen:
            ex, ey = self._state.route_end_screen
            cv2.circle(frame, (ex, ey), 8, ui.c_red, -1)
            cv2.circle(frame, (ex, ey), 10, ui.c_white, 2)
            cv2.putText(frame, "E", (ex - 4, ey + 4),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, ui.c_white, 1)

        # 両方設定済みの場合、接続線を描画
        if self._state.route_start_screen and self._state.route_end_screen:
            cv2.line(frame, self._state.route_start_screen,
                     self._state.route_end_screen, ui.c_dim, 1, cv2.LINE_AA)

    # ─── 投げ縄選択モード ────────────────────────────────────────

    def _draw_lasso_feedback(self, frame: np.ndarray, cmd: GestureCommand) -> None:
        """投げ縄選択軌跡の描画"""
        ui = self._ui

        # 軌跡更新
        if cmd.lasso_points:
            self._state.lasso_trail = list(cmd.lasso_points)

        trail = self._state.lasso_trail
        if len(trail) < 2:
            return

        # グロウエフェクト付き軌跡ライン
        pts = np.array(trail, np.int32)
        # 外側グロウ
        overlay = frame.copy()
        cv2.polylines(overlay, [pts], False, ui.c_green, 6)
        cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)
        # メインライン
        cv2.polylines(frame, [pts], False, ui.c_green, 2)

        # 閉じた多角形の場合は半透明塗り
        if len(trail) > 5:
            first = trail[0]
            last = trail[-1]
            dist = math.sqrt((first[0] - last[0]) ** 2 + (first[1] - last[1]) ** 2)
            if dist < 30:
                overlay = frame.copy()
                cv2.fillPoly(overlay, [pts], (0, 80, 40))
                cv2.addWeighted(overlay, 0.3, frame, 0.7, 0, frame)

        # ポイントカウント
        cv2.putText(frame, f"Lasso: {len(trail)} pts",
                    (ui.width // 2 - 50, 75),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, ui.c_green, 1)

    # ─── ポリライン描画モード ────────────────────────────────────

    def _draw_polyline_feedback(self, frame: np.ndarray, cmd: GestureCommand) -> None:
        """ポリライン描画フィードバック"""
        ui = self._ui
        points = self._state.polyline_points

        if cmd.click and cmd.cursor:
            points.append(cmd.cursor)

        if len(points) < 2:
            return

        pts = np.array(points, np.int32)
        cv2.polylines(frame, [pts], False, ui.c_cyan, 2)

        for i, pt in enumerate(points):
            cv2.circle(frame, pt, 4, ui.c_cyan, -1)
            cv2.putText(frame, str(i + 1), (pt[0] + 6, pt[1] - 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, ui.c_white, 1)

        # カーソルから最後のポイントへの仮線
        if cmd.cursor and points:
            cv2.line(frame, points[-1], cmd.cursor, ui.c_dim, 1, cv2.LINE_AA)

    # ─── 距離計測モード ──────────────────────────────────────────

    def _draw_measure_feedback(self, frame: np.ndarray, cmd: GestureCommand) -> None:
        """距離計測ポイントとラインの描画"""
        ui = self._ui
        points = self._state.measure_points

        # 新規ポイント追加
        if cmd.click and cmd.cursor:
            points.append(cmd.cursor)

        if not points:
            return

        # ラインとポイント描画
        for i in range(len(points) - 1):
            cv2.line(frame, points[i], points[i + 1], ui.c_cyan, 2, cv2.LINE_AA)
            # セグメント中間にピクセル距離表示
            mx = (points[i][0] + points[i + 1][0]) // 2
            my = (points[i][1] + points[i + 1][1]) // 2
            px_dist = math.sqrt(
                (points[i + 1][0] - points[i][0]) ** 2
                + (points[i + 1][1] - points[i][1]) ** 2
            )
            cv2.putText(frame, f"{px_dist:.0f}px", (mx + 5, my - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, ui.c_cyan, 1)

        # ポイントマーカー
        for i, pt in enumerate(points):
            cv2.circle(frame, pt, 5, ui.c_cyan, -1)
            cv2.circle(frame, pt, 7, ui.c_white, 1)
            cv2.putText(frame, f"P{i + 1}", (pt[0] + 10, pt[1] - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, ui.c_white, 1)

        # カーソルから最後のポイントへの仮線
        if cmd.cursor and points:
            cv2.line(frame, points[-1], cmd.cursor, ui.c_dim, 1, cv2.LINE_AA)

        # 合計ピクセル距離
        total_px = sum(
            math.sqrt(
                (points[i + 1][0] - points[i][0]) ** 2
                + (points[i + 1][1] - points[i][1]) ** 2
            )
            for i in range(len(points) - 1)
        )
        cv2.putText(frame, f"Total: {total_px:.0f}px | {len(points)} pts",
                    (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.5, ui.c_cyan, 1)

    # ─── 面積計測モード ──────────────────────────────────────────

    def _draw_area_measure_feedback(self, frame: np.ndarray, cmd: GestureCommand) -> None:
        """面積計測ポリゴンの描画"""
        ui = self._ui
        points = self._state.measure_points

        if cmd.click and cmd.cursor:
            points.append(cmd.cursor)

        if len(points) < 2:
            if points:
                cv2.circle(frame, points[0], 5, ui.c_magenta, -1)
            return

        pts_arr = np.array(points, np.int32)

        # 半透明ポリゴン
        if len(points) >= 3:
            overlay = frame.copy()
            cv2.fillPoly(overlay, [pts_arr], (100, 0, 100))
            cv2.addWeighted(overlay, 0.2, frame, 0.8, 0, frame)

        # 辺の描画
        cv2.polylines(frame, [pts_arr], True, ui.c_magenta, 2)

        for pt in points:
            cv2.circle(frame, pt, 4, ui.c_magenta, -1)

        # カーソルへの仮線
        if cmd.cursor and points:
            cv2.line(frame, points[-1], cmd.cursor, ui.c_dim, 1, cv2.LINE_AA)
            cv2.line(frame, points[0], cmd.cursor, ui.c_dim, 1, cv2.LINE_AA)

    # ─── 共通エフェクト ──────────────────────────────────────────

    def _draw_click_ripple(
        self, frame: np.ndarray, cmd: GestureCommand, now: float,
    ) -> None:
        """クリック/ピンチ時のリップルエフェクト"""
        elapsed = now - self._state.last_click_time
        if elapsed > 0.5 or not cmd.cursor:
            return

        cx, cy = cmd.cursor
        progress = elapsed / 0.5
        radius = int(10 + progress * 40)
        alpha = max(0.0, 0.5 * (1.0 - progress))
        color = self._ui.c_accent

        overlay = frame.copy()
        cv2.circle(overlay, (cx, cy), radius, color, 2)
        cv2.addWeighted(overlay, alpha, frame, 1.0 - alpha, 0, frame)

    def _draw_pan_trail(self, frame: np.ndarray, cmd: GestureCommand) -> None:
        """パン操作時の方向インジケーター"""
        ui = self._ui
        if abs(cmd.pan_dx) < 3 and abs(cmd.pan_dy) < 3:
            return

        cx, cy = ui.width // 2, ui.height // 2
        # パン方向の逆向きに矢印
        dx = int(-cmd.pan_dx * 0.5)
        dy = int(-cmd.pan_dy * 0.5)
        end_x = cx + dx
        end_y = cy + dy

        cv2.arrowedLine(frame, (cx, cy), (end_x, end_y),
                        ui.c_green, 2, tipLength=0.3)

    def _draw_mode_badge(self, frame: np.ndarray, mode: GestureMode) -> None:
        """現在モードの小バッジ表示"""
        if mode == GestureMode.NAVIGATION:
            return  # デフォルトモードではバッジ非表示

        ui = self._ui
        label = mode.name.replace("_", " ")

        color_map = {
            GestureMode.DATA_PANEL: ui.c_accent,
            GestureMode.DOWNLOAD_SELECT: ui.c_orange,
            GestureMode.ROUTE_SET_START: ui.c_green,
            GestureMode.ROUTE_SET_END: ui.c_red,
            GestureMode.LASSO_SELECT: ui.c_green,
            GestureMode.DRAW_POLYLINE: ui.c_cyan,
            GestureMode.MEASURE_DISTANCE: ui.c_cyan,
            GestureMode.MEASURE_AREA: ui.c_magenta,
        }
        color = color_map.get(mode, ui.c_dim)

        # バッジ背景
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.4, 1)
        bx = ui.width // 2 - tw // 2 - 8
        by = 52

        overlay = frame.copy()
        cv2.rectangle(overlay, (bx, by), (bx + tw + 16, by + th + 10), color, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)
        cv2.putText(frame, label, (bx + 8, by + th + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, ui.c_white, 1)

    # ─── ユーティリティ ──────────────────────────────────────────

    @staticmethod
    def _draw_dashed_rect(
        frame: np.ndarray,
        x1: int, y1: int, x2: int, y2: int,
        color: tuple[int, int, int],
        thickness: int = 1,
        dash_len: int = 10,
    ) -> None:
        """破線矩形を描画"""
        edges = [
            ((x1, y1), (x2, y1)),
            ((x2, y1), (x2, y2)),
            ((x2, y2), (x1, y2)),
            ((x1, y2), (x1, y1)),
        ]
        for (sx, sy), (ex, ey) in edges:
            length = math.sqrt((ex - sx) ** 2 + (ey - sy) ** 2)
            if length < 1:
                continue
            dx = (ex - sx) / length
            dy = (ey - sy) / length
            num_dashes = int(length / (dash_len * 2))
            for i in range(num_dashes + 1):
                start_d = i * dash_len * 2
                end_d = min(start_d + dash_len, length)
                p1 = (int(sx + dx * start_d), int(sy + dy * start_d))
                p2 = (int(sx + dx * end_d), int(sy + dy * end_d))
                cv2.line(frame, p1, p2, color, thickness)

    def reset_state(self) -> None:
        """ビジュアル状態をリセット"""
        self._state = GestureVisualState()

    def clear_measure_points(self) -> None:
        """計測ポイントをクリア"""
        self._state.measure_points.clear()

    def clear_lasso(self) -> None:
        """投げ縄軌跡をクリア"""
        self._state.lasso_trail.clear()

    def clear_route_markers(self) -> None:
        """ルートマーカーをクリア"""
        self._state.route_start_screen = None
        self._state.route_end_screen = None

    def clear_polyline(self) -> None:
        """ポリラインをクリア"""
        self._state.polyline_points.clear()