"""
ジェスチャー認識エンジンモジュール
MediaPipeによる手指検出結果をマップ操作コマンドに変換する。
拡張ジェスチャーモード（データパネル、ダウンロード選択、ルート設定、
投げ縄選択、距離計測等）をサポートする。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import mediapipe as mp
import numpy as np

from core.config import AppConfig, GestureConfig, GestureMode, UIConfig


@dataclass
class GestureCommand:
    """ジェスチャー解析結果を表すコマンドオブジェクト"""
    pan_dx: float = 0.0
    pan_dy: float = 0.0
    zoom_delta: float = 0.0
    rotate_delta: float = 0.0
    tilt_delta: float = 0.0
    cursor: Optional[tuple[int, int]] = None
    click: bool = False
    gesture: str = "IDLE"
    detail: str = ""
    hands: list[dict[str, Any]] = field(default_factory=list)
    # 拡張コマンド
    mode_switch: Optional[GestureMode] = None
    lasso_points: list[tuple[int, int]] = field(default_factory=list)
    bbox_selection: Optional[tuple[int, int, int, int]] = None
    swipe_direction: Optional[str] = None  # "left" / "right"


class GestureEngine:
    """
    手指ジェスチャーの検出と分類を行い、マップ操作コマンドに変換する。

    基本ジェスチャー:
        開掌 + 移動 → パン
        ポイント(人差し指) → カーソル
        ピンチ → クリック / 選択
        握拳 + 移動 → チルト

    両手ジェスチャー:
        広げ / 縮め → ズーム
        角度変更 → 回転
        両手ホールド → モード切替（データパネル）

    拡張ジェスチャー:
        ポイント + ピンチ → ルート地点設定
        投げ縄 → 範囲選択
        矩形描画 → ダウンロード領域選択
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or AppConfig()
        self._ui = self._config.ui
        self._gc = self._config.gesture

        # MediaPipe初期化
        self._mp_hands = mp.solutions.hands
        self._mp_drawing = mp.solutions.drawing_utils
        self._detector = self._mp_hands.Hands(
            static_image_mode=False,
            max_num_hands=self._gc.max_hands,
            min_detection_confidence=self._gc.min_detection_confidence,
            min_tracking_confidence=self._gc.min_tracking_confidence,
        )

        # 内部状態
        self._prev_palms: dict[int, tuple[int, int]] = {}
        self._prev_two_hand_dist: Optional[float] = None
        self._prev_two_hand_angle: Optional[float] = None
        self._gesture_name: str = "IDLE"
        self._cursor_pos: Optional[tuple[int, int]] = None
        self._prev_pinch: bool = False
        self._last_click_time: float = 0.0
        self._hand_poses: list[str] = []

        # 拡張ジェスチャー用状態
        self._current_mode = GestureMode.NAVIGATION
        self._two_hand_hold_start: Optional[float] = None
        self._two_hand_hold_threshold: float = 1.5  # 秒
        self._lasso_points: list[tuple[int, int]] = []
        self._bbox_start: Optional[tuple[int, int]] = None
        self._swipe_start_x: Optional[int] = None
        self._swipe_threshold: int = 100

    @property
    def current_mode(self) -> GestureMode:
        return self._current_mode

    @current_mode.setter
    def current_mode(self, mode: GestureMode) -> None:
        self._current_mode = mode
        # モード変更時に一時状態をリセット
        self._lasso_points.clear()
        self._bbox_start = None

    def detect(self, frame: np.ndarray) -> Any:
        """フレームから手指を検出"""
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return self._detector.process(rgb)

    def process(self, results: Any, cam_w: int, cam_h: int) -> GestureCommand:
        """
        手指検出結果を解析し、GestureCommandに変換する。

        Args:
            results: MediaPipeのHandsの処理結果
            cam_w: カメラフレーム幅
            cam_h: カメラフレーム高

        Returns:
            ジェスチャーコマンド
        """
        cmd = GestureCommand()
        self._hand_poses = []

        if not results.multi_hand_landmarks:
            self._prev_palms = {}
            self._prev_two_hand_dist = None
            self._prev_two_hand_angle = None
            self._prev_pinch = False
            self._two_hand_hold_start = None
            self._gesture_name = "NO HANDS"
            cmd.gesture = self._gesture_name
            return cmd

        hands_data = results.multi_hand_landmarks
        num_hands = len(hands_data)

        poses: list[str] = []
        palms: list[tuple[int, int, float, float]] = []

        for i, lm in enumerate(hands_data):
            pose = self._classify_pose(lm)
            poses.append(pose)
            pnx, pny = self._palm_center(lm)
            psx, psy = self._to_screen(pnx, pny)
            palms.append((psx, psy, pnx, pny))
            cmd.hands.append({
                "pose": pose,
                "screen_pos": (psx, psy),
                "landmarks": lm,
            })
        self._hand_poses = poses

        # ── 両手ジェスチャー ─────────────────────────────────────
        if num_hands >= 2:
            cmd = self._process_two_hand(cmd, palms, poses)
            self._prev_palms = {i: (palms[i][0], palms[i][1]) for i in range(num_hands)}
            return cmd

        # ── 単手ジェスチャー ─────────────────────────────────────
        self._prev_two_hand_dist = None
        self._prev_two_hand_angle = None
        self._two_hand_hold_start = None

        pose = poses[0]
        lm = hands_data[0]
        palm_sx, palm_sy = palms[0][0], palms[0][1]

        # モード別処理分岐
        if self._current_mode == GestureMode.NAVIGATION:
            cmd = self._process_navigation(cmd, pose, lm, palm_sx, palm_sy)
        elif self._current_mode == GestureMode.DATA_PANEL:
            cmd = self._process_data_panel(cmd, pose, lm, palm_sx, palm_sy)
        elif self._current_mode == GestureMode.DOWNLOAD_SELECT:
            cmd = self._process_download_select(cmd, pose, lm, palm_sx, palm_sy)
        elif self._current_mode in (GestureMode.ROUTE_SET_START, GestureMode.ROUTE_SET_END):
            cmd = self._process_route_set(cmd, pose, lm, palm_sx, palm_sy)
        elif self._current_mode == GestureMode.LASSO_SELECT:
            cmd = self._process_lasso(cmd, pose, lm, palm_sx, palm_sy)
        elif self._current_mode == GestureMode.MEASURE_DISTANCE:
            cmd = self._process_measurement(cmd, pose, lm, palm_sx, palm_sy)
        else:
            cmd = self._process_navigation(cmd, pose, lm, palm_sx, palm_sy)

        self._prev_pinch = pose == "pinch"
        self._prev_palms = {0: (palm_sx, palm_sy)}
        cmd.gesture = self._gesture_name
        return cmd

    # ── ジェスチャー分類 ─────────────────────────────────────────

    @staticmethod
    def _finger_extended(lm: Any, finger: int) -> bool:
        """指の伸展状態を判定（0=親指, 1=人差指, 2=中指, 3=薬指, 4=小指）"""
        tips = [4, 8, 12, 16, 20]
        pips = [3, 6, 10, 14, 18]
        tip = lm.landmark[tips[finger]]
        pip_j = lm.landmark[pips[finger]]
        if finger == 0:
            wrist = lm.landmark[0]
            return abs(tip.x - wrist.x) > abs(pip_j.x - wrist.x)
        return tip.y < pip_j.y

    def _count_fingers(self, lm: Any) -> int:
        """伸展している指の数を返す"""
        return sum(1 for i in range(5) if self._finger_extended(lm, i))

    def _classify_pose(self, lm: Any) -> str:
        """手の姿勢を分類: open, point, pinch, fist, peace, other"""
        fingers = self._count_fingers(lm)
        index_ext = self._finger_extended(lm, 1)
        middle_ext = self._finger_extended(lm, 2)
        thumb_tip = lm.landmark[4]
        index_tip = lm.landmark[8]
        pinch_dist = math.sqrt(
            (thumb_tip.x - index_tip.x) ** 2 + (thumb_tip.y - index_tip.y) ** 2
        )

        if pinch_dist < self._gc.pinch_threshold:
            return "pinch"
        if fingers >= 4:
            return "open"
        if fingers <= 1 and not index_ext:
            return "fist"
        if index_ext and middle_ext and fingers == 2:
            return "peace"  # ピースサイン（投げ縄モード用）
        if index_ext and fingers <= 2:
            return "point"
        return "other"

    @staticmethod
    def _palm_center(lm: Any) -> tuple[float, float]:
        """正規化座標での掌中心を計算"""
        indices = [0, 5, 9, 13, 17]
        x = sum(lm.landmark[i].x for i in indices) / len(indices)
        y = sum(lm.landmark[i].y for i in indices) / len(indices)
        return x, y

    def _to_screen(self, nx: float, ny: float) -> tuple[int, int]:
        """正規化座標→スクリーン座標（ミラー反転）"""
        sx = int((1 - nx) * self._ui.width)
        sy = int(ny * self._ui.height)
        return (
            int(np.clip(sx, 0, self._ui.width - 1)),
            int(np.clip(sy, 0, self._ui.height - 1)),
        )

    # ── 両手ジェスチャー処理 ─────────────────────────────────────

    def _process_two_hand(self, cmd: GestureCommand,
                          palms: list[tuple[int, int, float, float]],
                          poses: list[str]) -> GestureCommand:
        """両手ジェスチャーの処理（ズーム、回転、モード切替）"""
        p1, p2 = palms[0], palms[1]
        dist = math.sqrt((p1[0] - p2[0]) ** 2 + (p1[1] - p2[1]) ** 2)
        angle = math.degrees(math.atan2(p2[1] - p1[1], p2[0] - p1[0]))

        # 両手ホールド検出 → データパネルモード切替
        if poses[0] == "open" and poses[1] == "open":
            if self._prev_two_hand_dist is not None:
                dist_change = abs(dist - self._prev_two_hand_dist)
                if dist_change < 5:  # ほぼ静止している場合
                    if self._two_hand_hold_start is None:
                        self._two_hand_hold_start = time.time()
                    elif time.time() - self._two_hand_hold_start > self._two_hand_hold_threshold:
                        # モード切替
                        if self._current_mode == GestureMode.NAVIGATION:
                            self._current_mode = GestureMode.DATA_PANEL
                            cmd.mode_switch = GestureMode.DATA_PANEL
                            self._gesture_name = "MODE: DATA PANEL"
                        else:
                            self._current_mode = GestureMode.NAVIGATION
                            cmd.mode_switch = GestureMode.NAVIGATION
                            self._gesture_name = "MODE: NAVIGATION"
                        self._two_hand_hold_start = None
                        cmd.gesture = self._gesture_name
                        return cmd
                else:
                    self._two_hand_hold_start = None

        # ズーム・回転
        if self._prev_two_hand_dist is not None:
            cmd.zoom_delta = (dist - self._prev_two_hand_dist) * self._gc.zoom_sensitivity

        if self._prev_two_hand_angle is not None:
            ad = angle - self._prev_two_hand_angle
            if ad > 180:
                ad -= 360
            if ad < -180:
                ad += 360
            cmd.rotate_delta = ad

        self._prev_two_hand_dist = dist
        self._prev_two_hand_angle = angle

        if abs(cmd.zoom_delta) > abs(cmd.rotate_delta * 0.02):
            self._gesture_name = "ZOOM"
            direction = "IN" if cmd.zoom_delta > 0 else "OUT"
            cmd.detail = f"{direction} {abs(cmd.zoom_delta):.2f}"
        else:
            self._gesture_name = "ROTATE"
            cmd.detail = f"{cmd.rotate_delta:+.1f} deg"

        cmd.gesture = self._gesture_name
        return cmd

    # ── ナビゲーションモード ─────────────────────────────────────

    def _process_navigation(self, cmd: GestureCommand, pose: str,
                            lm: Any, palm_sx: int, palm_sy: int) -> GestureCommand:
        """通常ナビゲーションモードのジェスチャー処理"""
        if pose == "open":
            if 0 in self._prev_palms:
                prev_x, prev_y = self._prev_palms[0]
                dx = palm_sx - prev_x
                dy = palm_sy - prev_y
                if abs(dx) > 2 or abs(dy) > 2:
                    cmd.pan_dx = float(-dx)
                    cmd.pan_dy = float(-dy)
                    self._gesture_name = "PAN"
                    cmd.detail = f"dx:{dx:+.0f} dy:{dy:+.0f}"
                else:
                    self._gesture_name = "READY"
            else:
                self._gesture_name = "READY"

        elif pose == "point":
            index_tip = lm.landmark[8]
            cx, cy = self._to_screen(index_tip.x, index_tip.y)
            cmd.cursor = (cx, cy)
            self._cursor_pos = (cx, cy)
            self._gesture_name = "POINT"
            cmd.detail = f"({cx}, {cy})"

        elif pose == "pinch":
            index_tip = lm.landmark[8]
            cx, cy = self._to_screen(index_tip.x, index_tip.y)
            cmd.cursor = (cx, cy)
            self._cursor_pos = (cx, cy)
            now = time.time()
            if not self._prev_pinch and now - self._last_click_time > self._gc.click_cooldown:
                cmd.click = True
                self._last_click_time = now
            self._gesture_name = "SELECT"
            cmd.detail = "CLICK!" if cmd.click else "hold"

        elif pose == "fist":
            if 0 in self._prev_palms:
                prev_y = self._prev_palms[0][1]
                dy = palm_sy - prev_y
                if abs(dy) > 3:
                    cmd.tilt_delta = float(dy)
                    self._gesture_name = "TILT"
                    cmd.detail = "DOWN" if dy > 0 else "UP"
                else:
                    self._gesture_name = "TILT READY"
            else:
                self._gesture_name = "TILT READY"

        elif pose == "peace":
            # ピースサインで投げ縄モードに切替
            self._current_mode = GestureMode.LASSO_SELECT
            cmd.mode_switch = GestureMode.LASSO_SELECT
            self._gesture_name = "MODE: LASSO"

        else:
            self._gesture_name = "IDLE"

        return cmd

    # ── データパネルモード ───────────────────────────────────────

    def _process_data_panel(self, cmd: GestureCommand, pose: str,
                            lm: Any, palm_sx: int, palm_sy: int) -> GestureCommand:
        """データパネル操作モード（スワイプでプロバイダ切替、ピンチで選択）"""
        if pose == "open":
            # スワイプ検出
            if self._swipe_start_x is None:
                self._swipe_start_x = palm_sx
            else:
                dx = palm_sx - self._swipe_start_x
                if abs(dx) > self._swipe_threshold:
                    cmd.swipe_direction = "right" if dx > 0 else "left"
                    self._swipe_start_x = palm_sx
                    self._gesture_name = f"SWIPE {cmd.swipe_direction.upper()}"
                    cmd.detail = "Change provider"
                else:
                    self._gesture_name = "DATA PANEL"

        elif pose == "pinch":
            index_tip = lm.landmark[8]
            cx, cy = self._to_screen(index_tip.x, index_tip.y)
            cmd.cursor = (cx, cy)
            now = time.time()
            if not self._prev_pinch and now - self._last_click_time > self._gc.click_cooldown:
                cmd.click = True
                self._last_click_time = now
            self._gesture_name = "SELECT PROVIDER"
            cmd.detail = "CONFIRM" if cmd.click else "hold"

        elif pose == "point":
            index_tip = lm.landmark[8]
            cx, cy = self._to_screen(index_tip.x, index_tip.y)
            cmd.cursor = (cx, cy)
            self._gesture_name = "BROWSE"

        elif pose == "fist":
            # 握拳でナビゲーションモードに復帰
            self._current_mode = GestureMode.NAVIGATION
            cmd.mode_switch = GestureMode.NAVIGATION
            self._swipe_start_x = None
            self._gesture_name = "MODE: NAVIGATION"

        return cmd

    # ── ダウンロード領域選択モード ───────────────────────────────

    def _process_download_select(self, cmd: GestureCommand, pose: str,
                                  lm: Any, palm_sx: int, palm_sy: int) -> GestureCommand:
        """矩形描画による領域選択"""
        if pose == "point":
            index_tip = lm.landmark[8]
            cx, cy = self._to_screen(index_tip.x, index_tip.y)
            cmd.cursor = (cx, cy)

            if self._bbox_start is None:
                self._gesture_name = "DRAW: START POINT"
            else:
                x1, y1 = self._bbox_start
                cmd.bbox_selection = (
                    min(x1, cx), min(y1, cy),
                    max(x1, cx), max(y1, cy),
                )
                self._gesture_name = "DRAW: RECTANGLE"
                cmd.detail = f"{abs(cx - x1)}x{abs(cy - y1)}"

        elif pose == "pinch":
            index_tip = lm.landmark[8]
            cx, cy = self._to_screen(index_tip.x, index_tip.y)
            now = time.time()

            if not self._prev_pinch and now - self._last_click_time > self._gc.click_cooldown:
                if self._bbox_start is None:
                    # 開始点設定
                    self._bbox_start = (cx, cy)
                    self._gesture_name = "DRAW: SET START"
                    cmd.detail = f"({cx},{cy})"
                else:
                    # 終了点設定 → 矩形確定
                    x1, y1 = self._bbox_start
                    cmd.bbox_selection = (
                        min(x1, cx), min(y1, cy),
                        max(x1, cx), max(y1, cy),
                    )
                    cmd.click = True
                    self._gesture_name = "DRAW: CONFIRM"
                    self._bbox_start = None
                self._last_click_time = now

        elif pose == "fist":
            self._current_mode = GestureMode.NAVIGATION
            cmd.mode_switch = GestureMode.NAVIGATION
            self._bbox_start = None
            self._gesture_name = "MODE: NAVIGATION"

        return cmd

    # ── ルート地点設定モード ─────────────────────────────────────

    def _process_route_set(self, cmd: GestureCommand, pose: str,
                           lm: Any, palm_sx: int, palm_sy: int) -> GestureCommand:
        """ポイント + ピンチでルート地点を設定"""
        if pose == "point":
            index_tip = lm.landmark[8]
            cx, cy = self._to_screen(index_tip.x, index_tip.y)
            cmd.cursor = (cx, cy)
            mode_label = "START" if self._current_mode == GestureMode.ROUTE_SET_START else "END"
            self._gesture_name = f"SET {mode_label}"
            cmd.detail = f"({cx},{cy})"

        elif pose == "pinch":
            index_tip = lm.landmark[8]
            cx, cy = self._to_screen(index_tip.x, index_tip.y)
            cmd.cursor = (cx, cy)
            now = time.time()
            if not self._prev_pinch and now - self._last_click_time > self._gc.click_cooldown:
                cmd.click = True
                self._last_click_time = now
                mode_label = "START" if self._current_mode == GestureMode.ROUTE_SET_START else "END"
                self._gesture_name = f"CONFIRM {mode_label}"
                # 次のモードに遷移
                if self._current_mode == GestureMode.ROUTE_SET_START:
                    self._current_mode = GestureMode.ROUTE_SET_END
                    cmd.mode_switch = GestureMode.ROUTE_SET_END
                else:
                    self._current_mode = GestureMode.NAVIGATION
                    cmd.mode_switch = GestureMode.NAVIGATION

        elif pose == "fist":
            self._current_mode = GestureMode.NAVIGATION
            cmd.mode_switch = GestureMode.NAVIGATION
            self._gesture_name = "MODE: NAVIGATION"

        return cmd

    # ── 投げ縄選択モード ─────────────────────────────────────────

    def _process_lasso(self, cmd: GestureCommand, pose: str,
                       lm: Any, palm_sx: int, palm_sy: int) -> GestureCommand:
        """ポイントで軌跡記録、ピンチで確定"""
        if pose == "point":
            index_tip = lm.landmark[8]
            cx, cy = self._to_screen(index_tip.x, index_tip.y)
            cmd.cursor = (cx, cy)
            self._lasso_points.append((cx, cy))
            cmd.lasso_points = list(self._lasso_points)
            self._gesture_name = "LASSO"
            cmd.detail = f"{len(self._lasso_points)} pts"

        elif pose == "pinch":
            # 投げ縄確定
            cmd.lasso_points = list(self._lasso_points)
            cmd.click = True
            self._gesture_name = "LASSO CONFIRM"
            self._lasso_points.clear()

        elif pose == "fist":
            self._current_mode = GestureMode.NAVIGATION
            cmd.mode_switch = GestureMode.NAVIGATION
            self._lasso_points.clear()
            self._gesture_name = "MODE: NAVIGATION"

        return cmd

    # ── 計測モード ───────────────────────────────────────────────

    def _process_measurement(self, cmd: GestureCommand, pose: str,
                              lm: Any, palm_sx: int, palm_sy: int) -> GestureCommand:
        """ポイントで計測点追加、ピンチで確定"""
        if pose == "point":
            index_tip = lm.landmark[8]
            cx, cy = self._to_screen(index_tip.x, index_tip.y)
            cmd.cursor = (cx, cy)
            self._gesture_name = "MEASURE"
            cmd.detail = f"({cx},{cy})"

        elif pose == "pinch":
            index_tip = lm.landmark[8]
            cx, cy = self._to_screen(index_tip.x, index_tip.y)
            cmd.cursor = (cx, cy)
            now = time.time()
            if not self._prev_pinch and now - self._last_click_time > self._gc.click_cooldown:
                cmd.click = True
                self._last_click_time = now
                self._gesture_name = "MEASURE POINT"

        elif pose == "fist":
            self._current_mode = GestureMode.NAVIGATION
            cmd.mode_switch = GestureMode.NAVIGATION
            self._gesture_name = "MODE: NAVIGATION"

        return cmd

    def close(self) -> None:
        """リソース解放"""
        self._detector.close()