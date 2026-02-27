"""
UIパネルモジュール
データソースパネル、レイヤーツリー、検索バー、
ダウンロード進捗パネル等のドッカブルUI要素を提供する。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Optional

import cv2
import numpy as np

from core.config import AppConfig, UIConfig
from core.download_manager import DataProvider, DownloadJob, DownloadStatus


@dataclass
class PanelState:
    """パネルの表示状態"""
    visible: bool = False
    x: int = 0
    y: int = 0
    width: int = 300
    height: int = 400
    scroll_offset: int = 0
    selected_index: int = 0


class LayerTreePanel:
    """
    レイヤーツリーパネル。
    レイヤーの一覧表示、可視性トグル、不透明度調整、
    Z順序変更をUI上で操作する。
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or AppConfig()
        self._ui = self._config.ui
        self.state = PanelState(x=10, y=60, width=250, height=300)

    def draw(self, frame: np.ndarray, layers: list[Any]) -> None:
        """レイヤーツリーパネルを描画"""
        if not self.state.visible:
            return

        ui = self._ui
        s = self.state
        overlay = frame.copy()
        cv2.rectangle(overlay, (s.x, s.y), (s.x + s.width, s.y + s.height),
                      ui.c_panel, -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        cv2.rectangle(frame, (s.x, s.y), (s.x + s.width, s.y + s.height),
                      ui.c_cyan, 1)

        # タイトル
        cv2.putText(frame, "LAYERS", (s.x + 10, s.y + 22),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, ui.c_accent, 1)

        # レイヤー一覧
        item_h = 30
        for i, layer in enumerate(layers):
            iy = s.y + 35 + i * item_h - s.scroll_offset
            if iy < s.y + 30 or iy > s.y + s.height - 10:
                continue

            # 選択ハイライト
            if i == s.selected_index:
                cv2.rectangle(frame, (s.x + 5, iy), (s.x + s.width - 5, iy + item_h - 2),
                              ui.c_cyan, 1)

            # 可視性アイコン
            icon_color = ui.c_green if layer.visible else ui.c_dim
            cv2.circle(frame, (s.x + 18, iy + 12), 5, icon_color, -1)

            # レイヤー名
            name_color = ui.c_white if layer.visible else ui.c_dim
            cv2.putText(frame, layer.name[:25], (s.x + 30, iy + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, name_color, 1)

            # 不透明度バー
            bar_x = s.x + s.width - 60
            bar_w = 50
            cv2.rectangle(frame, (bar_x, iy + 5), (bar_x + bar_w, iy + 12), ui.c_dim, 1)
            fill_w = int(bar_w * layer.opacity)
            cv2.rectangle(frame, (bar_x, iy + 5), (bar_x + fill_w, iy + 12), ui.c_cyan, -1)

            # タイプインジケーター
            type_label = layer.layer_type.name[:3]
            cv2.putText(frame, type_label, (s.x + s.width - 80, iy + 16),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.25, ui.c_dim, 1)

    def handle_click(self, cx: int, cy: int, layers: list[Any]) -> Optional[int]:
        """クリックイベント処理。選択されたレイヤーインデックスを返す"""
        s = self.state
        if not s.visible:
            return None
        if not (s.x <= cx <= s.x + s.width and s.y <= cy <= s.y + s.height):
            return None

        item_h = 30
        for i in range(len(layers)):
            iy = s.y + 35 + i * item_h - s.scroll_offset
            if iy <= cy <= iy + item_h:
                s.selected_index = i
                return i
        return None


class SearchPanel:
    """
    検索パネル（ジオコーディング）。
    テキスト入力は不可のため、プリセット検索のUIを提供する。
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or AppConfig()
        self._ui = self._config.ui
        self.state = PanelState(x=0, y=0, width=400, height=250)
        self._results: list[dict[str, Any]] = []
        self._query: str = ""

    def set_results(self, results: list[dict[str, Any]]) -> None:
        """検索結果を設定"""
        self._results = results
        self.state.selected_index = 0

    def draw(self, frame: np.ndarray) -> None:
        """検索パネル描画"""
        if not self.state.visible:
            return

        ui = self._ui
        # 中央配置
        s = self.state
        s.x = (ui.width - s.width) // 2
        s.y = 60

        overlay = frame.copy()
        cv2.rectangle(overlay, (s.x, s.y), (s.x + s.width, s.y + s.height),
                      ui.c_panel, -1)
        cv2.addWeighted(overlay, 0.9, frame, 0.1, 0, frame)
        cv2.rectangle(frame, (s.x, s.y), (s.x + s.width, s.y + s.height),
                      ui.c_accent, 2)

        cv2.putText(frame, "SEARCH", (s.x + 15, s.y + 28),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, ui.c_accent, 2)

        # 検索クエリ表示
        cv2.putText(frame, f"> {self._query}_", (s.x + 15, s.y + 55),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, ui.c_cyan, 1)

        # 結果一覧
        for i, result in enumerate(self._results[:6]):
            iy = s.y + 75 + i * 25
            color = ui.c_white if i == s.selected_index else ui.c_dim
            name = str(result.get("display_name", ""))[:45]
            cv2.putText(frame, name, (s.x + 20, iy),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.35, color, 1)

    def add_char(self, char: str) -> None:
        """文字追加"""
        self._query += char

    def backspace(self) -> None:
        """末尾文字削除"""
        self._query = self._query[:-1]

    @property
    def query(self) -> str:
        return self._query

    def clear(self) -> None:
        self._query = ""
        self._results.clear()


class DownloadProgressPanel:
    """ダウンロード進捗パネル"""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or AppConfig()
        self._ui = self._config.ui

    def draw(self, frame: np.ndarray, jobs: list[DownloadJob]) -> None:
        """ダウンロード進捗を描画"""
        active_jobs = [j for j in jobs if j.status in (
            DownloadStatus.QUEUED, DownloadStatus.DOWNLOADING
        )]
        if not active_jobs:
            return

        ui = self._ui
        px = ui.width - 320
        py = ui.height - 200

        overlay = frame.copy()
        panel_h = 30 + len(active_jobs) * 35
        cv2.rectangle(overlay, (px, py), (px + 300, py + panel_h), ui.c_panel, -1)
        cv2.addWeighted(overlay, 0.85, frame, 0.15, 0, frame)
        cv2.rectangle(frame, (px, py), (px + 300, py + panel_h), ui.c_orange, 1)

        cv2.putText(frame, "DOWNLOADS", (px + 10, py + 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, ui.c_orange, 1)

        for i, job in enumerate(active_jobs[:4]):
            jy = py + 35 + i * 35
            # プログレスバー
            bar_w = 200
            fill_w = int(bar_w * job.progress)
            cv2.rectangle(frame, (px + 10, jy), (px + 10 + bar_w, jy + 12), ui.c_dim, 1)
            color = ui.c_green if job.status == DownloadStatus.DOWNLOADING else ui.c_orange
            cv2.rectangle(frame, (px + 10, jy), (px + 10 + fill_w, jy + 12), color, -1)

            # ラベル
            pct = int(job.progress * 100)
            cv2.putText(frame, f"{job.provider.value}: {pct}%",
                        (px + 220, jy + 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.3, ui.c_white, 1)
            cv2.putText(frame, f"{job.downloaded_tiles}/{job.total_tiles} tiles",
                        (px + 10, jy + 26),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.25, ui.c_dim, 1)


class CoordinateReadout:
    """座標表示パネル（マウス/カーソル位置の座標を表示）"""

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or AppConfig()
        self._ui = self._config.ui

    def draw(self, frame: np.ndarray, lat: Optional[float] = None,
             lon: Optional[float] = None, crs: str = "EPSG:4326") -> None:
        """座標リードアウト描画"""
        ui = self._ui
        if lat is None or lon is None:
            return

        y_pos = ui.height - 55
        x_pos = 240

        overlay = frame.copy()
        cv2.rectangle(overlay, (x_pos, y_pos), (x_pos + 280, y_pos + 20),
                      ui.c_panel, -1)
        cv2.addWeighted(overlay, 0.7, frame, 0.3, 0, frame)

        text = f"{lat:.6f}, {lon:.6f} [{crs}]"
        cv2.putText(frame, text, (x_pos + 5, y_pos + 15),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, ui.c_cyan, 1)


class CRSIndicator:
    """CRSインジケーター"""

    def draw(self, frame: np.ndarray, crs: str, x: int, y: int) -> None:
        cv2.putText(frame, f"CRS: {crs}", (x, y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.3, (100, 100, 100), 1)