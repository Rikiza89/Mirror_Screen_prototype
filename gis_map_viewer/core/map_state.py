"""
マップビュー状態管理モジュール
座標変換、CRS管理、ビュー状態の補間処理を担当する。
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import cv2
import numpy as np

try:
    from pyproj import CRS, Transformer
    HAS_PYPROJ = True
except ImportError:
    HAS_PYPROJ = False

from core.config import AppConfig, UIConfig, GestureConfig


@dataclass
class BoundingBox:
    """地理的バウンディングボックス"""
    min_x: float
    min_y: float
    max_x: float
    max_y: float

    @property
    def width(self) -> float:
        return self.max_x - self.min_x

    @property
    def height(self) -> float:
        return self.max_y - self.min_y

    @property
    def center(self) -> tuple[float, float]:
        return (self.min_x + self.max_x) / 2, (self.min_y + self.max_y) / 2

    def contains(self, x: float, y: float) -> bool:
        return self.min_x <= x <= self.max_x and self.min_y <= y <= self.max_y

    def intersects(self, other: BoundingBox) -> bool:
        """他のBBoxとの交差判定"""
        return not (
            self.max_x < other.min_x or self.min_x > other.max_x
            or self.max_y < other.min_y or self.min_y > other.max_y
        )

    def expand(self, factor: float) -> BoundingBox:
        """中心を基準に拡大"""
        cx, cy = self.center
        hw = self.width * factor / 2
        hh = self.height * factor / 2
        return BoundingBox(cx - hw, cy - hh, cx + hw, cy + hh)


class CRSManager:
    """
    座標参照系の管理と変換を行う。
    pyproj利用可能時のみCRS変換をサポートする。
    """

    def __init__(self, source_crs: str = "EPSG:4326", target_crs: str = "EPSG:3857") -> None:
        self.source_crs_str = source_crs
        self.target_crs_str = target_crs
        self._transformer: Optional[object] = None
        self._inverse_transformer: Optional[object] = None

        if HAS_PYPROJ:
            self._source = CRS.from_user_input(source_crs)
            self._target = CRS.from_user_input(target_crs)
            self._transformer = Transformer.from_crs(
                self._source, self._target, always_xy=True
            )
            self._inverse_transformer = Transformer.from_crs(
                self._target, self._source, always_xy=True
            )

    def transform(self, x: float, y: float) -> tuple[float, float]:
        """ソースCRSからターゲットCRSへ変換"""
        if self._transformer is not None:
            return self._transformer.transform(x, y)
        # pyproj未使用時はWeb Mercator簡易変換
        return self._simple_to_mercator(x, y)

    def inverse_transform(self, x: float, y: float) -> tuple[float, float]:
        """ターゲットCRSからソースCRSへ逆変換"""
        if self._inverse_transformer is not None:
            return self._inverse_transformer.transform(x, y)
        return self._simple_from_mercator(x, y)

    def set_target_crs(self, crs_str: str) -> None:
        """ターゲットCRSの動的切替"""
        self.target_crs_str = crs_str
        if HAS_PYPROJ:
            self._target = CRS.from_user_input(crs_str)
            self._transformer = Transformer.from_crs(
                self._source, self._target, always_xy=True
            )
            self._inverse_transformer = Transformer.from_crs(
                self._target, self._source, always_xy=True
            )

    @staticmethod
    def _simple_to_mercator(lon: float, lat: float) -> tuple[float, float]:
        """簡易Web Mercator変換（pyproj不要）"""
        x = lon * 20037508.34 / 180.0
        y = math.log(math.tan((90 + lat) * math.pi / 360.0)) / math.pi * 20037508.34
        return x, y

    @staticmethod
    def _simple_from_mercator(x: float, y: float) -> tuple[float, float]:
        """簡易Web Mercator逆変換"""
        lon = x / 20037508.34 * 180.0
        lat = math.atan(math.exp(y / 20037508.34 * math.pi)) * 360.0 / math.pi - 90.0
        return lon, lat


class MapState:
    """
    マップビュー状態の管理。
    現在値とターゲット値の補間によりスムーズな操作感を実現する。
    """

    def __init__(self, map_width: int, map_height: int, config: Optional[AppConfig] = None) -> None:
        self._config = config or AppConfig()
        self._ui = self._config.ui
        self._gesture_cfg = self._config.gesture

        self.map_width = map_width
        self.map_height = map_height

        # 現在のビュー状態
        self.cx: float = map_width / 2.0
        self.cy: float = map_height / 2.0
        self.zoom: float = 0.3
        self.rotation: float = 0.0
        self.tilt: float = 0.0

        # ターゲット状態（ジェスチャー入力の目標値）
        self.t_cx: float = self.cx
        self.t_cy: float = self.cy
        self.t_zoom: float = self.zoom
        self.t_rotation: float = 0.0
        self.t_tilt: float = 0.0

        # 制約値
        self.min_zoom: float = 0.05
        self.max_zoom: float = 15.0
        self.max_tilt: float = 55.0

        # CRS管理
        self.crs_manager = CRSManager()

        # 地理的バウンディングボックス（レイヤーから設定される）
        self.geo_bounds: Optional[BoundingBox] = None

    def pan(self, dx: float, dy: float) -> None:
        """回転角を考慮したパン操作"""
        scale = self._gesture_cfg.pan_sensitivity / max(self.zoom, 0.01)
        rad = math.radians(self.rotation)
        cos_r, sin_r = math.cos(rad), math.sin(rad)
        self.t_cx += (dx * cos_r + dy * sin_r) * scale
        self.t_cy += (-dx * sin_r + dy * cos_r) * scale

    def zoom_by(self, factor: float) -> None:
        """ズーム倍率変更"""
        self.t_zoom = float(np.clip(
            self.t_zoom * (1.0 + factor), self.min_zoom, self.max_zoom
        ))

    def rotate_by(self, angle_deg: float) -> None:
        """回転角変更"""
        self.t_rotation += angle_deg * self._gesture_cfg.rotate_sensitivity

    def tilt_by(self, delta: float) -> None:
        """チルト角変更"""
        self.t_tilt = float(np.clip(
            self.t_tilt + delta * self._gesture_cfg.tilt_sensitivity,
            0, self.max_tilt
        ))

    def reset(self) -> None:
        """初期状態にリセット"""
        self.t_cx = self.map_width / 2.0
        self.t_cy = self.map_height / 2.0
        self.t_zoom = 0.3
        self.t_rotation = 0.0
        self.t_tilt = 0.0

    def update(self) -> None:
        """ターゲット値へのスムーズ補間"""
        s = self._gesture_cfg.smoothing
        self.cx += (self.t_cx - self.cx) * s
        self.cy += (self.t_cy - self.cy) * s
        self.zoom += (self.t_zoom - self.zoom) * s
        self.rotation += (self.t_rotation - self.rotation) * s
        self.tilt += (self.t_tilt - self.tilt) * s

    def get_transform(self) -> np.ndarray:
        """アフィン変換行列を生成（マップ座標→スクリーン座標）"""
        w, h = self._ui.width, self._ui.height
        M = cv2.getRotationMatrix2D(
            (self.cx, self.cy), -self.rotation, self.zoom
        )
        M[0, 2] += w / 2 - self.cx
        M[1, 2] += h / 2 - self.cy
        return M

    def get_view_bbox(self) -> BoundingBox:
        """現在のビューポートに対応するバウンディングボックスを返す"""
        w, h = self._ui.width, self._ui.height
        half_w = w / max(self.zoom, 0.01) / 2
        half_h = h / max(self.zoom, 0.01) / 2
        return BoundingBox(
            self.cx - half_w, self.cy - half_h,
            self.cx + half_w, self.cy + half_h
        )

    def screen_to_map(self, sx: int, sy: int) -> tuple[float, float]:
        """スクリーン座標をマップ座標に変換"""
        w, h = self._ui.width, self._ui.height
        M = self.get_transform()
        # アフィン逆変換
        M_full = np.vstack([M, [0, 0, 1]])
        M_inv = np.linalg.inv(M_full)
        pt = M_inv @ np.array([sx, sy, 1.0])
        return float(pt[0]), float(pt[1])

    def screen_to_geo(self, sx: int, sy: int) -> Optional[tuple[float, float]]:
        """スクリーン座標を地理座標に変換（geo_bounds設定時のみ）"""
        if self.geo_bounds is None:
            return None
        mx, my = self.screen_to_map(sx, sy)
        # マップピクセル→地理座標の線形補間
        lon = self.geo_bounds.min_x + (mx / self.map_width) * self.geo_bounds.width
        lat = self.geo_bounds.max_y - (my / self.map_height) * self.geo_bounds.height
        return lon, lat