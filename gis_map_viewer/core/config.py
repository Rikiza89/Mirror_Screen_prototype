"""
GIS Map Viewer - 設定管理モジュール
全設定を一元管理し、起動時にバリデーションを実施する。
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from enum import Enum, auto
from typing import Optional


class DisplayMode(Enum):
    """表示モード定義"""
    DEMO = auto()
    IMAGE = auto()
    GEOJSON = auto()
    MBTILES = auto()
    OSM_LIVE = auto()
    MULTI_LAYER = auto()


class RoutingProfile(Enum):
    """ルーティングプロファイル"""
    DRIVING = "drive"
    WALKING = "walk"
    CYCLING = "bike"


class GestureMode(Enum):
    """ジェスチャーモード定義"""
    NAVIGATION = auto()
    DATA_PANEL = auto()
    DOWNLOAD_SELECT = auto()
    ROUTE_SET_START = auto()
    ROUTE_SET_END = auto()
    LASSO_SELECT = auto()
    DRAW_POLYLINE = auto()
    MEASURE_DISTANCE = auto()
    MEASURE_AREA = auto()


@dataclass(frozen=True)
class UIConfig:
    """UI表示設定（イミュータブル）"""
    width: int = 1280
    height: int = 720
    # ネオンカラーパレット（BGR）
    c_cyan: tuple[int, int, int] = (255, 230, 0)
    c_green: tuple[int, int, int] = (0, 255, 100)
    c_blue: tuple[int, int, int] = (255, 100, 0)
    c_magenta: tuple[int, int, int] = (200, 0, 255)
    c_orange: tuple[int, int, int] = (0, 160, 255)
    c_red: tuple[int, int, int] = (60, 60, 255)
    c_white: tuple[int, int, int] = (240, 240, 240)
    c_dim: tuple[int, int, int] = (100, 100, 100)
    c_dark: tuple[int, int, int] = (15, 15, 20)
    c_panel: tuple[int, int, int] = (25, 28, 32)
    c_grid: tuple[int, int, int] = (50, 45, 25)
    c_cursor: tuple[int, int, int] = (0, 255, 200)
    c_accent: tuple[int, int, int] = (255, 200, 0)


@dataclass(frozen=True)
class GestureConfig:
    """ジェスチャー感度設定"""
    pan_sensitivity: float = 2.5
    zoom_sensitivity: float = 0.015
    rotate_sensitivity: float = 0.8
    tilt_sensitivity: float = 0.4
    smoothing: float = 0.18
    click_cooldown: float = 0.4
    pinch_threshold: float = 0.06
    min_detection_confidence: float = 0.7
    min_tracking_confidence: float = 0.5
    max_hands: int = 2


@dataclass(frozen=True)
class MapConfig:
    """マップ表示設定"""
    default_crs: str = "EPSG:3857"
    max_image_dim: int = 8192
    demo_size: int = 3072
    tile_size: int = 256
    tile_cache_size: int = 512
    max_zoom: int = 18
    min_zoom: int = 1
    default_lat: float = 35.6762
    default_lon: float = 139.6503
    default_zoom_level: int = 4


@dataclass(frozen=True)
class DownloadConfig:
    """ダウンロード設定"""
    max_concurrent: int = 4
    timeout_seconds: int = 10
    cache_dir: str = field(default_factory=lambda: os.path.join(
        os.path.expanduser("~"), ".gis_viewer", "cache"
    ))
    max_cache_size_mb: int = 2048


@dataclass(frozen=True)
class NavigationConfig:
    """ナビゲーション設定"""
    default_profile: RoutingProfile = RoutingProfile.DRIVING
    voice_enabled: bool = False
    follow_mode: bool = False
    simulation_speed: float = 1.0


@dataclass
class AppConfig:
    """
    アプリケーション全体設定の集約。
    起動時にバリデーションを行い、不正な設定を検出する。
    """
    ui: UIConfig = field(default_factory=UIConfig)
    gesture: GestureConfig = field(default_factory=GestureConfig)
    map: MapConfig = field(default_factory=MapConfig)
    download: DownloadConfig = field(default_factory=DownloadConfig)
    navigation: NavigationConfig = field(default_factory=NavigationConfig)
    # 外部サービストークン（環境変数から取得）
    mapbox_token: Optional[str] = None
    sentinel_token: Optional[str] = None

    def __post_init__(self) -> None:
        """起動時バリデーション"""
        self.mapbox_token = os.environ.get("MAPBOX_TOKEN")
        self.sentinel_token = os.environ.get("SENTINEL_TOKEN")
        self._validate()

    def _validate(self) -> None:
        """設定値の妥当性検証"""
        if self.ui.width < 640 or self.ui.height < 480:
            raise ValueError("UI解像度が最小要件(640x480)を満たしていません")
        if self.gesture.smoothing <= 0 or self.gesture.smoothing > 1:
            raise ValueError("スムージング係数は0-1の範囲で指定してください")
        if self.map.tile_cache_size < 64:
            raise ValueError("タイルキャッシュサイズが不足しています(最小64)")
        # キャッシュディレクトリ作成
        os.makedirs(self.download.cache_dir, exist_ok=True)