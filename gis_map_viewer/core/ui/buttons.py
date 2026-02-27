"""
ジェスチャー対応UIボタンシステム
手のカーソル（ポイント）+ ピンチでクリック可能なボタンUI要素を提供する。
ホバー検出、クリックフィードバック、グループ管理、ドッカブルツールバーを含む。
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Any, Callable, Optional

import cv2
import numpy as np

from core.config import AppConfig, GestureMode, UIConfig


# ─── ボタンスタイル定義 ──────────────────────────────────────────

class ButtonStyle(Enum):
    """ボタン外観スタイル"""
    PRIMARY = auto()     # メイン操作（シアン）
    ACCENT = auto()      # 強調操作（アクセント黄）
    SUCCESS = auto()     # 成功/開始（緑）
    DANGER = auto()      # 危険/停止（赤）
    INFO = auto()        # 情報/モード（マゼンタ）
    DIM = auto()         # 無効/低優先度（グレー）
    TOGGLE_ON = auto()   # トグルON状態
    TOGGLE_OFF = auto()  # トグルOFF状態


@dataclass
class ButtonColors:
    """スタイル別カラー定義（BGR）"""
    bg: tuple[int, int, int]
    fg: tuple[int, int, int]
    border: tuple[int, int, int]
    hover_bg: tuple[int, int, int]
    active_bg: tuple[int, int, int]


# スタイル→カラーマッピング
STYLE_COLORS: dict[ButtonStyle, ButtonColors] = {
    ButtonStyle.PRIMARY: ButtonColors(
        bg=(60, 50, 30), fg=(255, 230, 0), border=(255, 230, 0),
        hover_bg=(80, 70, 40), active_bg=(120, 100, 50),
    ),
    ButtonStyle.ACCENT: ButtonColors(
        bg=(40, 45, 50), fg=(255, 200, 0), border=(255, 200, 0),
        hover_bg=(60, 65, 70), active_bg=(80, 85, 90),
    ),
    ButtonStyle.SUCCESS: ButtonColors(
        bg=(30, 50, 30), fg=(0, 255, 100), border=(0, 255, 100),
        hover_bg=(40, 70, 40), active_bg=(50, 100, 50),
    ),
    ButtonStyle.DANGER: ButtonColors(
        bg=(40, 30, 50), fg=(60, 60, 255), border=(60, 60, 255),
        hover_bg=(60, 40, 70), active_bg=(80, 50, 100),
    ),
    ButtonStyle.INFO: ButtonColors(
        bg=(50, 30, 50), fg=(200, 0, 255), border=(200, 0, 255),
        hover_bg=(70, 40, 70), active_bg=(100, 50, 100),
    ),
    ButtonStyle.DIM: ButtonColors(
        bg=(30, 30, 35), fg=(100, 100, 100), border=(60, 60, 60),
        hover_bg=(40, 40, 45), active_bg=(50, 50, 55),
    ),
    ButtonStyle.TOGGLE_ON: ButtonColors(
        bg=(30, 60, 30), fg=(0, 255, 100), border=(0, 255, 100),
        hover_bg=(40, 80, 40), active_bg=(50, 100, 50),
    ),
    ButtonStyle.TOGGLE_OFF: ButtonColors(
        bg=(35, 35, 40), fg=(120, 120, 120), border=(80, 80, 80),
        hover_bg=(45, 45, 50), active_bg=(55, 55, 60),
    ),
}


# ─── ボタンデータ ────────────────────────────────────────────────

@dataclass
class UIButton:
    """
    個別UIボタン要素。

    Attributes:
        id: ボタン識別子
        label: 表示ラベル（短縮テキスト）
        icon_char: アイコン文字（1文字、ラベル上部に表示）
        x, y: 左上座標
        width, height: サイズ
        style: 外観スタイル
        action: クリック時のコールバック
        tooltip: ホバー時ツールチップ
        visible: 表示フラグ
        enabled: 有効フラグ
        is_toggle: トグルボタンフラグ
        toggle_state: トグル状態
        group: 所属グループ名
        hotkey: キーボードショートカット文字
    """
    id: str
    label: str
    x: int = 0
    y: int = 0
    width: int = 70
    height: int = 55
    style: ButtonStyle = ButtonStyle.PRIMARY
    action: Optional[Callable[[], None]] = None
    tooltip: str = ""
    icon_char: str = ""
    visible: bool = True
    enabled: bool = True
    is_toggle: bool = False
    toggle_state: bool = False
    group: str = "default"
    hotkey: str = ""

    # 内部状態
    _hovered: bool = field(default=False, repr=False)
    _click_time: float = field(default=0.0, repr=False)
    _hover_start: float = field(default=0.0, repr=False)

    def contains(self, px: int, py: int) -> bool:
        """座標がボタン内にあるか判定"""
        return (self.x <= px <= self.x + self.width
                and self.y <= py <= self.y + self.height)

    @property
    def center(self) -> tuple[int, int]:
        return self.x + self.width // 2, self.y + self.height // 2

    @property
    def active_style(self) -> ButtonStyle:
        """現在のトグル状態に応じたスタイルを返す"""
        if self.is_toggle:
            return ButtonStyle.TOGGLE_ON if self.toggle_state else ButtonStyle.TOGGLE_OFF
        if not self.enabled:
            return ButtonStyle.DIM
        return self.style


# ─── ボタンマネージャー ──────────────────────────────────────────

class ButtonManager:
    """
    全UIボタンのライフサイクル管理、ヒットテスト、描画を統括する。

    機能:
        - ボタン登録・グループ管理
        - カーソル位置によるホバー検出
        - ピンチクリック検出とコールバック実行
        - ツールチップ表示
        - ツールバーレイアウト自動計算
        - キーボードホットキー対応
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or AppConfig()
        self._ui = self._config.ui
        self._buttons: dict[str, UIButton] = {}
        self._groups: dict[str, list[str]] = {}
        self._hovered_id: Optional[str] = None
        self._last_click_id: Optional[str] = None
        self._last_click_time: float = 0.0
        self._tooltip_delay: float = 0.5  # ホバー後ツールチップ表示までの秒数
        self._click_cooldown: float = 0.4

    # ── 登録 ─────────────────────────────────────────────────────

    def add_button(self, button: UIButton) -> None:
        """ボタンを登録"""
        self._buttons[button.id] = button
        group = button.group
        if group not in self._groups:
            self._groups[group] = []
        if button.id not in self._groups[group]:
            self._groups[group].append(button.id)

    def remove_button(self, button_id: str) -> None:
        """ボタンを削除"""
        if button_id in self._buttons:
            btn = self._buttons.pop(button_id)
            if btn.group in self._groups:
                self._groups[btn.group] = [
                    bid for bid in self._groups[btn.group] if bid != button_id
                ]

    def get_button(self, button_id: str) -> Optional[UIButton]:
        return self._buttons.get(button_id)

    def set_visible(self, button_id: str, visible: bool) -> None:
        btn = self._buttons.get(button_id)
        if btn:
            btn.visible = visible

    def set_enabled(self, button_id: str, enabled: bool) -> None:
        btn = self._buttons.get(button_id)
        if btn:
            btn.enabled = enabled

    def set_group_visible(self, group: str, visible: bool) -> None:
        """グループ単位で可視性を変更"""
        for bid in self._groups.get(group, []):
            self._buttons[bid].visible = visible

    def set_toggle(self, button_id: str, state: bool) -> None:
        btn = self._buttons.get(button_id)
        if btn and btn.is_toggle:
            btn.toggle_state = state

    # ── 入力処理 ─────────────────────────────────────────────────

    def update(
        self,
        cursor: Optional[tuple[int, int]],
        click: bool,
    ) -> Optional[str]:
        """
        カーソル位置とクリック状態を受け取り、ヒットテストとコールバック実行を行う。

        Args:
            cursor: 手カーソルのスクリーン座標。Noneの場合ホバー解除。
            click: ピンチクリックが発生したか

        Returns:
            クリックされたボタンID。未クリック時はNone。
        """
        now = time.time()
        prev_hovered = self._hovered_id
        self._hovered_id = None

        # ホバー検出
        if cursor is not None:
            cx, cy = cursor
            for btn in self._buttons.values():
                if not btn.visible or not btn.enabled:
                    btn._hovered = False
                    continue
                if btn.contains(cx, cy):
                    btn._hovered = True
                    self._hovered_id = btn.id
                    if prev_hovered != btn.id:
                        btn._hover_start = now
                else:
                    btn._hovered = False

        # クリック処理
        clicked_id: Optional[str] = None
        if click and self._hovered_id and now - self._last_click_time > self._click_cooldown:
            btn = self._buttons[self._hovered_id]
            if btn.enabled:
                btn._click_time = now
                self._last_click_id = btn.id
                self._last_click_time = now
                clicked_id = btn.id

                # トグル処理
                if btn.is_toggle:
                    btn.toggle_state = not btn.toggle_state

                # コールバック実行
                if btn.action is not None:
                    try:
                        btn.action()
                    except Exception as e:
                        import logging
                        logging.getLogger(__name__).error(
                            "ボタンコールバック失敗 %s: %s", btn.id, e
                        )

        return clicked_id

    def handle_hotkey(self, key_char: str) -> Optional[str]:
        """キーボードホットキー処理。該当ボタンIDを返す。"""
        for btn in self._buttons.values():
            if btn.hotkey == key_char and btn.visible and btn.enabled:
                now = time.time()
                btn._click_time = now
                self._last_click_id = btn.id
                self._last_click_time = now
                if btn.is_toggle:
                    btn.toggle_state = not btn.toggle_state
                if btn.action is not None:
                    try:
                        btn.action()
                    except Exception:
                        pass
                return btn.id
        return None

    # ── 描画 ─────────────────────────────────────────────────────

    def draw(self, frame: np.ndarray) -> None:
        """全ボタンを描画"""
        now = time.time()

        for btn in self._buttons.values():
            if not btn.visible:
                continue
            self._draw_button(frame, btn, now)

        # ツールチップ描画（最前面）
        if self._hovered_id:
            btn = self._buttons[self._hovered_id]
            if btn.tooltip and now - btn._hover_start > self._tooltip_delay:
                self._draw_tooltip(frame, btn)

    def _draw_button(self, frame: np.ndarray, btn: UIButton, now: float) -> None:
        """個別ボタン描画"""
        colors = STYLE_COLORS[btn.active_style]
        is_click_flash = now - btn._click_time < 0.15

        # 背景色決定
        if is_click_flash:
            bg = colors.active_bg
        elif btn._hovered:
            bg = colors.hover_bg
        else:
            bg = colors.bg

        x1, y1 = btn.x, btn.y
        x2, y2 = btn.x + btn.width, btn.y + btn.height

        # 背景（半透明）
        overlay = frame.copy()
        cv2.rectangle(overlay, (x1, y1), (x2, y2), bg, -1)
        opacity = 0.9 if btn._hovered else 0.75
        cv2.addWeighted(overlay, opacity, frame, 1.0 - opacity, 0, frame)

        # 枠線
        border_thickness = 2 if btn._hovered else 1
        cv2.rectangle(frame, (x1, y1), (x2, y2), colors.border, border_thickness)

        # ホバー時コーナーアクセント
        if btn._hovered:
            cs = 6
            for cx, cy in [(x1, y1), (x2, y1), (x1, y2), (x2, y2)]:
                cv2.line(frame, (cx, cy),
                         (cx + (cs if cx == x1 else -cs), cy), colors.fg, 2)
                cv2.line(frame, (cx, cy),
                         (cx, cy + (cs if cy == y1 else -cs)), colors.fg, 2)

        # アイコン文字（上部）
        if btn.icon_char:
            (tw, _), _ = cv2.getTextSize(btn.icon_char, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
            ix = x1 + (btn.width - tw) // 2
            iy = y1 + 22
            cv2.putText(frame, btn.icon_char, (ix, iy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, colors.fg, 1)

        # ラベル（下部）
        (tw, th), _ = cv2.getTextSize(btn.label, cv2.FONT_HERSHEY_SIMPLEX, 0.3, 1)
        lx = x1 + (btn.width - tw) // 2
        ly = y2 - 6 if btn.icon_char else y1 + (btn.height + th) // 2
        cv2.putText(frame, btn.label, (lx, ly),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, colors.fg, 1)

        # ホットキーバッジ
        if btn.hotkey:
            cv2.putText(frame, btn.hotkey.upper(), (x2 - 14, y1 + 12),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.25, colors.border, 1)

        # クリックリップル
        if is_click_flash:
            progress = (now - btn._click_time) / 0.15
            radius = int(10 + progress * 25)
            alpha = max(0.0, 0.4 * (1.0 - progress))
            center = btn.center
            ripple_overlay = frame.copy()
            cv2.circle(ripple_overlay, center, radius, colors.fg, 2)
            cv2.addWeighted(ripple_overlay, alpha, frame, 1.0 - alpha, 0, frame)

        # トグル状態インジケーター
        if btn.is_toggle:
            ind_x = x2 - 10
            ind_y = y1 + 5
            ind_color = (0, 255, 100) if btn.toggle_state else (80, 80, 80)
            cv2.circle(frame, (ind_x, ind_y), 3, ind_color, -1)

    def _draw_tooltip(self, frame: np.ndarray, btn: UIButton) -> None:
        """ツールチップ描画"""
        text = btn.tooltip
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)

        tx = btn.x
        ty = btn.y - th - 12
        if ty < 5:
            ty = btn.y + btn.height + 5

        pad = 6
        overlay = frame.copy()
        cv2.rectangle(overlay, (tx - pad, ty - th - pad),
                      (tx + tw + pad, ty + pad), (15, 15, 20), -1)
        cv2.addWeighted(overlay, 0.9, frame, 0.1, 0, frame)
        cv2.rectangle(frame, (tx - pad, ty - th - pad),
                      (tx + tw + pad, ty + pad), (100, 100, 100), 1)
        cv2.putText(frame, text, (tx, ty),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (220, 220, 220), 1)


# ─── ツールバービルダー ──────────────────────────────────────────

class ToolbarBuilder:
    """
    定型ツールバーのレイアウト構築ヘルパー。
    水平/垂直配置、マージン計算、グループ分離を自動化する。
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or AppConfig()
        self._ui = self._config.ui

    def build_top_toolbar(
        self,
        manager: ButtonManager,
        buttons: list[UIButton],
        y: int = 52,
        margin: int = 4,
        start_x: Optional[int] = None,
    ) -> None:
        """水平ツールバーを構築（上部配置）"""
        x = start_x if start_x is not None else margin
        for btn in buttons:
            btn.x = x
            btn.y = y
            x += btn.width + margin
            manager.add_button(btn)

    def build_right_toolbar(
        self,
        manager: ButtonManager,
        buttons: list[UIButton],
        x_offset: int = 70,
        margin: int = 4,
        start_y: Optional[int] = None,
    ) -> None:
        """垂直ツールバーを構築（右側配置）"""
        x = self._ui.width - x_offset
        y = start_y if start_y is not None else 240
        for btn in buttons:
            btn.x = x
            btn.y = y
            y += btn.height + margin
            manager.add_button(btn)

    def build_left_toolbar(
        self,
        manager: ButtonManager,
        buttons: list[UIButton],
        x: int = 4,
        margin: int = 4,
        start_y: Optional[int] = None,
    ) -> None:
        """垂直ツールバーを構築（左側配置）"""
        y = start_y if start_y is not None else 190
        for btn in buttons:
            btn.x = x
            btn.y = y
            y += btn.height + margin
            manager.add_button(btn)

    def build_bottom_toolbar(
        self,
        manager: ButtonManager,
        buttons: list[UIButton],
        margin: int = 4,
    ) -> None:
        """水平ツールバーを構築（下部配置）"""
        total_w = sum(b.width + margin for b in buttons) - margin
        x = (self._ui.width - total_w) // 2
        y = self._ui.height - 70
        for btn in buttons:
            btn.x = x
            btn.y = y
            x += btn.width + margin
            manager.add_button(btn)


# ─── デフォルトボタン定義ファクトリ ──────────────────────────────

def create_default_buttons(
    config: AppConfig,
    callbacks: dict[str, Callable[[], None]],
) -> ButtonManager:
    """
    デフォルトのUIボタンセットを構築する。

    Args:
        config: アプリケーション設定
        callbacks: ボタンID → コールバック関数のマッピング

    Returns:
        構築済みButtonManager
    """
    manager = ButtonManager(config)
    builder = ToolbarBuilder(config)

    def _cb(name: str) -> Optional[Callable[[], None]]:
        return callbacks.get(name)

    # ── 上部メインツールバー ─────────────────────────────────────
    main_buttons = [
        UIButton(
            id="nav_mode", label="NAV", icon_char="N",
            style=ButtonStyle.PRIMARY, action=_cb("nav_mode"),
            tooltip="Navigation Mode", hotkey="n", group="main",
            width=58, height=50,
        ),
        UIButton(
            id="download", label="DL", icon_char="D",
            style=ButtonStyle.ACCENT, action=_cb("download"),
            tooltip="Download Area", hotkey="d", group="main",
            width=58, height=50,
        ),
        UIButton(
            id="measure", label="MEAS", icon_char="M",
            style=ButtonStyle.INFO, action=_cb("measure"),
            tooltip="Measure Distance", hotkey="m", group="main",
            width=58, height=50,
        ),
        UIButton(
            id="search", label="FIND", icon_char="S",
            style=ButtonStyle.PRIMARY, action=_cb("search"),
            tooltip="Search Location", hotkey="s", group="main",
            width=58, height=50,
        ),
        UIButton(
            id="layers", label="LYRS", icon_char="L",
            style=ButtonStyle.PRIMARY, action=_cb("layers"),
            tooltip="Layer Panel", hotkey="l", group="main",
            is_toggle=True, width=58, height=50,
        ),
        UIButton(
            id="data_panel", label="DATA", icon_char="P",
            style=ButtonStyle.ACCENT, action=_cb("data_panel"),
            tooltip="Data Sources", hotkey="p", group="main",
            width=58, height=50,
        ),
    ]
    builder.build_top_toolbar(manager, main_buttons, y=52, start_x=4)

    # ── 右側ツールバー（マップ操作） ─────────────────────────────
    map_buttons = [
        UIButton(
            id="zoom_in", label="Z+", icon_char="+",
            style=ButtonStyle.SUCCESS, action=_cb("zoom_in"),
            tooltip="Zoom In", hotkey="=", group="map_ctrl",
            width=50, height=50,
        ),
        UIButton(
            id="zoom_out", label="Z-", icon_char="-",
            style=ButtonStyle.DANGER, action=_cb("zoom_out"),
            tooltip="Zoom Out", hotkey="-", group="map_ctrl",
            width=50, height=50,
        ),
        UIButton(
            id="tilt_toggle", label="TILT", icon_char="T",
            style=ButtonStyle.INFO, action=_cb("tilt_toggle"),
            tooltip="Toggle Tilt", hotkey="t", group="map_ctrl",
            is_toggle=True, width=50, height=50,
        ),
        UIButton(
            id="reset_view", label="RST", icon_char="R",
            style=ButtonStyle.ACCENT, action=_cb("reset_view"),
            tooltip="Reset View", hotkey="r", group="map_ctrl",
            width=50, height=50,
        ),
    ]
    builder.build_right_toolbar(manager, map_buttons, x_offset=58, start_y=240)

    # ── 左側ツールバー（ツール） ─────────────────────────────────
    tool_buttons = [
        UIButton(
            id="cam_toggle", label="CAM", icon_char="C",
            style=ButtonStyle.PRIMARY, action=_cb("cam_toggle"),
            tooltip="Toggle Camera", hotkey="c", group="tools",
            is_toggle=True, width=55, height=50,
        ),
        UIButton(
            id="lasso", label="LASO", icon_char="W",
            style=ButtonStyle.INFO, action=_cb("lasso"),
            tooltip="Lasso Select", group="tools",
            width=55, height=50,
        ),
        UIButton(
            id="geocode", label="GEO", icon_char="G",
            style=ButtonStyle.PRIMARY, action=_cb("geocode"),
            tooltip="Geocode (Tokyo)", hotkey="g", group="tools",
            width=55, height=50,
        ),
        UIButton(
            id="clear_all", label="CLR", icon_char="X",
            style=ButtonStyle.DANGER, action=_cb("clear_all"),
            tooltip="Clear Route/Measure", hotkey="x", group="tools",
            width=55, height=50,
        ),
    ]
    builder.build_left_toolbar(manager, tool_buttons, x=4, start_y=190)

    # ── 右側上部: マップロック ───────────────────────────────────
    lock_button = [
        UIButton(
            id="map_lock", label="LOCK", icon_char="^",
            style=ButtonStyle.DANGER, action=_cb("map_lock"),
            tooltip="Lock/Unlock Hand Map Control",
            hotkey="k", group="map_ctrl",
            is_toggle=True, toggle_state=False,
            width=50, height=50,
        ),
    ]
    builder.build_right_toolbar(manager, lock_button, x_offset=58, start_y=185)

    # ── 下部ツールバー（ナビゲーション） ─────────────────────────
    nav_buttons = [
        UIButton(
            id="route_drive", label="DRIVE", icon_char="1",
            style=ButtonStyle.SUCCESS, action=_cb("route_drive"),
            tooltip="Route: Drive", hotkey="1", group="nav",
            width=65, height=45,
        ),
        UIButton(
            id="route_walk", label="WALK", icon_char="2",
            style=ButtonStyle.SUCCESS, action=_cb("route_walk"),
            tooltip="Route: Walk", hotkey="2", group="nav",
            width=65, height=45,
        ),
        UIButton(
            id="route_bike", label="BIKE", icon_char="3",
            style=ButtonStyle.SUCCESS, action=_cb("route_bike"),
            tooltip="Route: Bike", hotkey="3", group="nav",
            width=65, height=45,
        ),
        UIButton(
            id="follow_sim", label="SIM", icon_char="F",
            style=ButtonStyle.ACCENT, action=_cb("follow_sim"),
            tooltip="Simulation Toggle", hotkey="f", group="nav",
            is_toggle=True, width=65, height=45,
        ),
        UIButton(
            id="quit", label="QUIT", icon_char="Q",
            style=ButtonStyle.DANGER, action=_cb("quit"),
            tooltip="Exit Application", hotkey="q", group="nav",
            width=65, height=45,
        ),
    ]
    builder.build_bottom_toolbar(manager, nav_buttons)

    return manager