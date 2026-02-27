"""
GISレイヤー管理モジュール
ラスター・ベクター・タイル・WMS/WMTSレイヤーの抽象化と管理を行う。
マルチレイヤースタッキング、Z順序、可視性制御をサポートする。
"""

from __future__ import annotations

import json
import logging
import math
import os
import sqlite3
import struct
import urllib.request
from abc import ABC, abstractmethod
from collections import OrderedDict
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any, Optional, Protocol
from concurrent.futures import ThreadPoolExecutor, as_completed
import threading

import cv2
import numpy as np

from core.map_state import BoundingBox, CRSManager

logger = logging.getLogger(__name__)

# オプショナル依存ライブラリの遅延インポート
try:
    import rasterio
    from rasterio.warp import calculate_default_transform, reproject, Resampling
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

try:
    import fiona
    HAS_FIONA = True
except ImportError:
    HAS_FIONA = False

try:
    import geopandas as gpd
    from shapely.geometry import shape, mapping
    HAS_GEOPANDAS = True
except ImportError:
    HAS_GEOPANDAS = False

try:
    from owslib.wms import WebMapService
    from owslib.wmts import WebMapTileService
    from owslib.wfs import WebFeatureService
    HAS_OWSLIB = True
except ImportError:
    HAS_OWSLIB = False

try:
    import mercantile
    HAS_MERCANTILE = True
except ImportError:
    HAS_MERCANTILE = False

try:
    import netCDF4
    HAS_NETCDF = True
except ImportError:
    HAS_NETCDF = False


# ─── レイヤー種別定義 ───────────────────────────────────────────────

class LayerType(Enum):
    """レイヤー種別"""
    RASTER = auto()
    VECTOR = auto()
    TILE = auto()
    WMS = auto()
    WMTS = auto()
    WFS = auto()


@dataclass
class LayerStyle:
    """レイヤー描画スタイル"""
    fill_color: tuple[int, int, int] = (100, 200, 100)
    stroke_color: tuple[int, int, int] = (255, 230, 0)
    stroke_width: int = 2
    opacity: float = 1.0
    point_radius: int = 5
    label_field: Optional[str] = None
    label_color: tuple[int, int, int] = (220, 220, 230)


# ─── レイヤー基底クラス ─────────────────────────────────────────────

class Layer(ABC):
    """
    全レイヤータイプの基底抽象クラス。
    レンダリング、境界取得、CRS情報をインタフェースとして定義する。
    """

    def __init__(self, name: str, layer_type: LayerType) -> None:
        self.name = name
        self.layer_type = layer_type
        self.visible: bool = True
        self.opacity: float = 1.0
        self.z_order: int = 0
        self.style = LayerStyle()
        self._crs: str = "EPSG:4326"

    @abstractmethod
    def render(self, view_bbox: BoundingBox, zoom_level: int,
               screen_w: int, screen_h: int) -> Optional[np.ndarray]:
        """
        指定ビューポートに対してレイヤーを描画する。

        Args:
            view_bbox: 表示範囲のバウンディングボックス
            zoom_level: 現在のズームレベル
            screen_w: 出力画像幅
            screen_h: 出力画像高

        Returns:
            描画されたBGRA画像（透過対応）、またはNone
        """
        ...

    @abstractmethod
    def get_bounds(self) -> Optional[BoundingBox]:
        """レイヤーの地理的範囲を返す"""
        ...

    def get_crs(self) -> str:
        """レイヤーのCRSを返す"""
        return self._crs


# ─── ラスターレイヤー ────────────────────────────────────────────────

class RasterLayer(Layer):
    """
    ラスター画像レイヤー。
    GeoTIFF, COG, JPEG2000, 通常画像に対応する。
    rasterio利用時はジオリファレンス情報を自動取得する。
    """

    def __init__(self, name: str, filepath: str) -> None:
        super().__init__(name, LayerType.RASTER)
        self._filepath = filepath
        self._image: Optional[np.ndarray] = None
        self._bounds: Optional[BoundingBox] = None
        self._load()

    def _load(self) -> None:
        """ラスターファイルを読み込み、ジオリファレンス情報を取得"""
        if not os.path.exists(self._filepath):
            raise FileNotFoundError(f"ファイルが見つかりません: {self._filepath}")

        ext = Path(self._filepath).suffix.lower()

        # rasterioでジオリファレンス付き読み込み
        if HAS_RASTERIO and ext in (".tif", ".tiff", ".jp2", ".ecw"):
            try:
                with rasterio.open(self._filepath) as src:
                    self._crs = str(src.crs) if src.crs else "EPSG:4326"
                    bounds = src.bounds
                    self._bounds = BoundingBox(
                        bounds.left, bounds.bottom, bounds.right, bounds.top
                    )
                    # RGB/RGBAバンドの読み込み（最大4バンド）
                    band_count = min(src.count, 4)
                    bands = src.read(list(range(1, band_count + 1)))

                    if band_count >= 3:
                        # RGB -> BGR変換
                        self._image = np.stack([bands[2], bands[1], bands[0]], axis=-1)
                    elif band_count == 1:
                        # グレースケール -> BGR
                        gray = bands[0]
                        self._image = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
                    else:
                        self._image = np.stack([bands[0]] * 3, axis=-1)

                    # 画像サイズ制限
                    self._image = self._limit_size(self._image)
                    logger.info("rasterioで読み込み完了: %s CRS=%s", self._filepath, self._crs)
                    return
            except Exception as e:
                logger.warning("rasterio読み込み失敗、OpenCVにフォールバック: %s", e)

        # OpenCVフォールバック
        img = cv2.imread(self._filepath, cv2.IMREAD_COLOR)
        if img is None:
            raise ValueError(f"画像の読み込みに失敗: {self._filepath}")
        self._image = self._limit_size(img)
        logger.info("OpenCVで読み込み完了: %s (%dx%d)",
                     self._filepath, self._image.shape[1], self._image.shape[0])

    @staticmethod
    def _limit_size(img: np.ndarray, max_dim: int = 8192) -> np.ndarray:
        """パフォーマンスのため最大サイズを制限"""
        h, w = img.shape[:2]
        if max(h, w) > max_dim:
            scale = max_dim / max(h, w)
            img = cv2.resize(img, (int(w * scale), int(h * scale)),
                             interpolation=cv2.INTER_AREA)
        return img

    def render(self, view_bbox: BoundingBox, zoom_level: int,
               screen_w: int, screen_h: int) -> Optional[np.ndarray]:
        """ビューポートに合わせてラスターを描画"""
        if self._image is None:
            return None

        h, w = self._image.shape[:2]
        # BGRA画像として出力（透過対応）
        alpha = int(self.opacity * 255)
        result = np.zeros((screen_h, screen_w, 4), dtype=np.uint8)

        if self._bounds is not None:
            # ジオリファレンス付き：ビューポート内の部分のみ描画
            bounds = self._bounds
            # ピクセル座標への変換
            px_per_x = w / bounds.width
            px_per_y = h / bounds.height

            # ビューポートとの交差部分を計算
            ix1 = max(0, int((view_bbox.min_x - bounds.min_x) * px_per_x))
            iy1 = max(0, int((bounds.max_y - view_bbox.max_y) * px_per_y))
            ix2 = min(w, int((view_bbox.max_x - bounds.min_x) * px_per_x))
            iy2 = min(h, int((bounds.max_y - view_bbox.min_y) * px_per_y))

            if ix2 <= ix1 or iy2 <= iy1:
                return None

            crop = self._image[iy1:iy2, ix1:ix2]
            resized = cv2.resize(crop, (screen_w, screen_h), interpolation=cv2.INTER_LINEAR)
            result[:, :, :3] = resized
            result[:, :, 3] = alpha
        else:
            # ジオリファレンスなし：そのまま表示
            resized = cv2.resize(self._image, (screen_w, screen_h),
                                 interpolation=cv2.INTER_LINEAR)
            result[:, :, :3] = resized
            result[:, :, 3] = alpha

        return result

    def get_bounds(self) -> Optional[BoundingBox]:
        return self._bounds

    def get_raw_image(self) -> Optional[np.ndarray]:
        """生画像データへのアクセス（既存コードとの互換性用）"""
        return self._image


class NetCDFLayer(Layer):
    """
    NetCDFデータレイヤー。
    気象・海洋データ等の格子データを表示する。
    """

    def __init__(self, name: str, filepath: str, variable: Optional[str] = None) -> None:
        super().__init__(name, LayerType.RASTER)
        self._filepath = filepath
        self._variable = variable
        self._data: Optional[np.ndarray] = None
        self._bounds: Optional[BoundingBox] = None
        self._load()

    def _load(self) -> None:
        """NetCDFファイルを読み込み"""
        if not HAS_NETCDF:
            raise ImportError("netCDF4ライブラリが必要です: pip install netCDF4")

        ds = netCDF4.Dataset(self._filepath, "r")
        try:
            # 変数の自動検出
            if self._variable is None:
                # 次元数が2以上の変数を検索
                for vname, var in ds.variables.items():
                    if len(var.dimensions) >= 2 and vname not in ("lat", "lon", "time", "latitude", "longitude"):
                        self._variable = vname
                        break
            if self._variable is None:
                raise ValueError("表示可能な変数が見つかりません")

            data = ds.variables[self._variable][:]
            # 最初の時間ステップ・レベルを取得
            while data.ndim > 2:
                data = data[0]

            self._data = np.ma.filled(data, fill_value=np.nan).astype(np.float32)

            # 座標範囲の取得
            for lat_name in ("lat", "latitude", "y"):
                if lat_name in ds.variables:
                    lats = ds.variables[lat_name][:]
                    break
            else:
                lats = np.arange(self._data.shape[0])

            for lon_name in ("lon", "longitude", "x"):
                if lon_name in ds.variables:
                    lons = ds.variables[lon_name][:]
                    break
            else:
                lons = np.arange(self._data.shape[1])

            self._bounds = BoundingBox(
                float(lons.min()), float(lats.min()),
                float(lons.max()), float(lats.max())
            )
        finally:
            ds.close()

        logger.info("NetCDF読み込み完了: %s 変数=%s", self._filepath, self._variable)

    def render(self, view_bbox: BoundingBox, zoom_level: int,
               screen_w: int, screen_h: int) -> Optional[np.ndarray]:
        if self._data is None:
            return None

        # データを0-255に正規化してカラーマップ適用
        valid = self._data[~np.isnan(self._data)]
        if valid.size == 0:
            return None
        vmin, vmax = float(valid.min()), float(valid.max())
        normalized = np.clip((self._data - vmin) / (vmax - vmin + 1e-8) * 255, 0, 255).astype(np.uint8)
        colored = cv2.applyColorMap(normalized, cv2.COLORMAP_JET)
        # NaN部分を透過
        mask = np.isnan(self._data)
        resized = cv2.resize(colored, (screen_w, screen_h), interpolation=cv2.INTER_LINEAR)
        mask_resized = cv2.resize(mask.astype(np.uint8) * 255, (screen_w, screen_h),
                                   interpolation=cv2.INTER_NEAREST)

        result = np.zeros((screen_h, screen_w, 4), dtype=np.uint8)
        result[:, :, :3] = resized
        result[:, :, 3] = np.where(mask_resized > 0, 0, int(self.opacity * 255))
        return result

    def get_bounds(self) -> Optional[BoundingBox]:
        return self._bounds


# ─── ベクターレイヤー ────────────────────────────────────────────────

class VectorLayer(Layer):
    """
    ベクターレイヤー。
    GeoJSON, Shapefile, GeoPackage, KML, GPXに対応する。
    geopandas利用時は高度なフィルタリングと描画が可能。
    """

    def __init__(self, name: str, filepath: str) -> None:
        super().__init__(name, LayerType.VECTOR)
        self._filepath = filepath
        self._features: list[dict[str, Any]] = []
        self._bounds: Optional[BoundingBox] = None
        self._gdf: Optional[Any] = None  # GeoDataFrame
        self._load()

    def _load(self) -> None:
        """ベクターファイルを読み込み"""
        ext = Path(self._filepath).suffix.lower()

        if HAS_GEOPANDAS:
            try:
                self._gdf = gpd.read_file(self._filepath)
                if self._gdf.crs:
                    self._crs = str(self._gdf.crs)
                bounds = self._gdf.total_bounds  # [minx, miny, maxx, maxy]
                self._bounds = BoundingBox(
                    float(bounds[0]), float(bounds[1]),
                    float(bounds[2]), float(bounds[3])
                )
                # GeoJSON形式の特徴量リストに変換
                self._features = json.loads(self._gdf.to_json())["features"]
                logger.info("geopandasで読み込み完了: %s (%d features)",
                             self._filepath, len(self._features))
                return
            except Exception as e:
                logger.warning("geopandas読み込み失敗、JSONパースにフォールバック: %s", e)

        # GeoJSONフォールバック
        if ext == ".geojson" or ext == ".json":
            self._load_geojson()
        else:
            raise ValueError(f"未対応のベクター形式です。geopandasをインストールしてください: {ext}")

    def _load_geojson(self) -> None:
        """GeoJSONファイルのパース"""
        with open(self._filepath, "r", encoding="utf-8") as f:
            data = json.load(f)

        self._features = data.get("features", [data] if "type" in data else [])
        coords = self._extract_all_coords(self._features)
        if coords:
            arr = np.array(coords)
            self._bounds = BoundingBox(
                float(arr[:, 0].min()), float(arr[:, 1].min()),
                float(arr[:, 0].max()), float(arr[:, 1].max())
            )
        logger.info("GeoJSON読み込み完了: %s (%d features)",
                     self._filepath, len(self._features))

    @staticmethod
    def _extract_all_coords(features: list[dict]) -> list[list[float]]:
        """全座標を再帰的に抽出"""
        coords: list[list[float]] = []

        def _extract(geometry: dict) -> None:
            gtype = geometry.get("type", "")
            c = geometry.get("coordinates", [])
            if gtype == "Point":
                coords.append(c[:2])
            elif gtype in ("LineString", "MultiPoint"):
                coords.extend(pt[:2] for pt in c)
            elif gtype in ("Polygon", "MultiLineString"):
                for ring in c:
                    coords.extend(pt[:2] for pt in ring)
            elif gtype == "MultiPolygon":
                for poly in c:
                    for ring in poly:
                        coords.extend(pt[:2] for pt in ring)
            elif gtype == "GeometryCollection":
                for g in geometry.get("geometries", []):
                    _extract(g)

        for feat in features:
            geom = feat.get("geometry", feat)
            if geom and "type" in geom:
                _extract(geom)
        return coords

    def render(self, view_bbox: BoundingBox, zoom_level: int,
               screen_w: int, screen_h: int) -> Optional[np.ndarray]:
        """ベクター特徴量を画像として描画"""
        if not self._features or self._bounds is None:
            return None

        result = np.zeros((screen_h, screen_w, 4), dtype=np.uint8)
        bounds = self._bounds

        # 表示範囲との交差判定
        if not view_bbox.intersects(bounds):
            return None

        # 座標→ピクセル変換関数
        def to_px(lon: float, lat: float) -> tuple[int, int]:
            x = int((lon - view_bbox.min_x) / max(view_bbox.width, 1e-8) * (screen_w - 1))
            y = int((1 - (lat - view_bbox.min_y) / max(view_bbox.height, 1e-8)) * (screen_h - 1))
            return x, y

        # パレットカラー
        palette = [
            (255, 200, 0), (0, 255, 150), (200, 100, 255),
            (0, 200, 255), (255, 100, 100), (150, 255, 0),
        ]
        s = self.style
        alpha = int(self.opacity * 255)

        for fi, feat in enumerate(self._features):
            geom = feat.get("geometry", feat)
            if not geom or "type" not in geom:
                continue
            color = s.stroke_color if s.stroke_color != (255, 230, 0) else palette[fi % len(palette)]
            fill = tuple(c // 3 for c in color)
            gtype = geom["type"]
            coords = geom.get("coordinates", [])

            if gtype == "Point":
                px, py = to_px(coords[0], coords[1])
                cv2.circle(result, (px, py), s.point_radius, (*color, alpha), -1)

            elif gtype == "LineString":
                pts = [to_px(c[0], c[1]) for c in coords]
                for j in range(len(pts) - 1):
                    cv2.line(result, pts[j], pts[j + 1], (*color, alpha), s.stroke_width)

            elif gtype == "Polygon":
                for ring in coords:
                    pts = np.array([to_px(c[0], c[1]) for c in ring], np.int32)
                    cv2.fillPoly(result, [pts], (*fill, alpha // 3))
                    cv2.polylines(result, [pts], True, (*color, alpha), s.stroke_width)

            elif gtype == "MultiPolygon":
                for polygon in coords:
                    for ring in polygon:
                        pts = np.array([to_px(c[0], c[1]) for c in ring], np.int32)
                        cv2.fillPoly(result, [pts], (*fill, alpha // 3))
                        cv2.polylines(result, [pts], True, (*color, alpha), s.stroke_width)

            elif gtype == "MultiLineString":
                for line in coords:
                    pts = [to_px(c[0], c[1]) for c in line]
                    for j in range(len(pts) - 1):
                        cv2.line(result, pts[j], pts[j + 1], (*color, alpha), s.stroke_width)

            elif gtype == "MultiPoint":
                for pt in coords:
                    px, py = to_px(pt[0], pt[1])
                    cv2.circle(result, (px, py), s.point_radius, (*color, alpha), -1)

            # ラベル描画
            label_field = s.label_field or "name"
            props = feat.get("properties", {})
            label = props.get(label_field) or props.get(label_field.upper(), "")
            if label:
                if gtype == "Point":
                    lx, ly = to_px(coords[0], coords[1])
                else:
                    fc = self._extract_all_coords([feat])
                    if fc:
                        arr = np.array(fc)
                        lx, ly = to_px(float(arr[:, 0].mean()), float(arr[:, 1].mean()))
                    else:
                        continue
                cv2.putText(result, str(label), (lx + 8, ly - 4),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.4, (*s.label_color, alpha), 1)

        return result

    def get_bounds(self) -> Optional[BoundingBox]:
        return self._bounds

    def get_geodataframe(self) -> Any:
        """GeoDataFrameを返す（空間解析ツール用）"""
        return self._gdf


# ─── タイルレイヤー ──────────────────────────────────────────────────

class TileLayer(Layer):
    """
    XYZタイルレイヤー。
    OSM, Mapbox等のタイルサーバーからタイルを取得・キャッシュする。
    マルチスレッドでの並列取得をサポート。
    """

    def __init__(
        self, name: str,
        url_template: str = "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        cache_size: int = 512,
        headers: Optional[dict[str, str]] = None,
    ) -> None:
        super().__init__(name, LayerType.TILE)
        self._url_template = url_template
        self._cache: OrderedDict[tuple[int, int, int], np.ndarray] = OrderedDict()
        self._cache_size = cache_size
        self._tile_size = 256
        self._headers = headers or {
            "User-Agent": "GISMapViewer/2.0 (production)"
        }
        self._lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=4)
        self._placeholder = self._make_placeholder()

        # タイルナビゲーション状態
        self.center_lat: float = 35.6762
        self.center_lon: float = 139.6503
        self.zoom_level: int = 4
        self.min_zoom: int = 1
        self.max_zoom: int = 18

    def _make_placeholder(self) -> np.ndarray:
        """タイル読み込み中のプレースホルダー"""
        t = np.full((self._tile_size, self._tile_size, 3), (30, 30, 35), dtype=np.uint8)
        cv2.putText(t, "Loading...", (70, 130),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, (80, 80, 90), 1)
        cv2.rectangle(t, (0, 0), (255, 255), (50, 50, 55), 1)
        return t

    def _fetch_tile(self, z: int, x: int, y: int) -> np.ndarray:
        """単一タイルの取得（キャッシュ優先）"""
        key = (z, x, y)
        with self._lock:
            if key in self._cache:
                self._cache.move_to_end(key)
                return self._cache[key]

        try:
            url = self._url_template.format(z=z, x=x, y=y)
            req = urllib.request.Request(url, headers=self._headers)
            resp = urllib.request.urlopen(req, timeout=5)
            arr = np.frombuffer(resp.read(), np.uint8)
            tile = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if tile is not None:
                with self._lock:
                    self._cache[key] = tile
                    if len(self._cache) > self._cache_size:
                        self._cache.popitem(last=False)
                return tile
        except Exception as e:
            logger.debug("タイル取得失敗 z=%d x=%d y=%d: %s", z, x, y, e)

        return self._placeholder.copy()

    def _lat_lon_to_tile(self, lat: float, lon: float, z: int) -> tuple[int, int]:
        """緯度経度→タイル座標変換"""
        n = 2 ** z
        x = int((lon + 180) / 360 * n)
        lat_r = math.radians(lat)
        y = int((1 - math.log(math.tan(lat_r) + 1 / math.cos(lat_r)) / math.pi) / 2 * n)
        return x, y

    def render(self, view_bbox: BoundingBox, zoom_level: int,
               screen_w: int, screen_h: int) -> Optional[np.ndarray]:
        """タイルを合成してビューポート画像を生成"""
        return self.render_view(screen_w, screen_h)

    def render_view(self, screen_w: int, screen_h: int) -> np.ndarray:
        """ビューポートに合わせたタイル合成"""
        z = self.zoom_level
        ts = self._tile_size
        cx, cy = self._lat_lon_to_tile(self.center_lat, self.center_lon, z)
        n = 2 ** z
        tiles_x = screen_w // ts + 3
        tiles_y = screen_h // ts + 3

        # サブタイルオフセット計算
        x_frac = (self.center_lon + 180) / 360 * n - cx
        lat_r = math.radians(self.center_lat)
        y_frac = (1 - math.log(math.tan(lat_r) + 1 / math.cos(lat_r)) / math.pi) / 2 * n - cy
        off_x = int(x_frac * ts)
        off_y = int(y_frac * ts)

        comp_w = tiles_x * ts
        comp_h = tiles_y * ts
        comp = np.full((comp_h, comp_w, 3), (30, 30, 35), dtype=np.uint8)

        start_tx = cx - tiles_x // 2
        start_ty = cy - tiles_y // 2

        # 並列タイル取得
        tile_requests: list[tuple[int, int, int, int]] = []
        for dy in range(tiles_y):
            for dx in range(tiles_x):
                tx = (start_tx + dx) % n
                ty = start_ty + dy
                if 0 <= ty < n:
                    tile_requests.append((dx, dy, tx, ty))

        # ThreadPoolExecutorで並列取得
        futures = {}
        for dx, dy, tx, ty in tile_requests:
            key = (z, tx, ty)
            with self._lock:
                if key in self._cache:
                    self._cache.move_to_end(key)
                    tile = self._cache[key]
                    px_pos, py_pos = dx * ts, dy * ts
                    h_t = min(ts, comp_h - py_pos)
                    w_t = min(ts, comp_w - px_pos)
                    if h_t > 0 and w_t > 0:
                        comp[py_pos:py_pos + h_t, px_pos:px_pos + w_t] = tile[:h_t, :w_t]
                    continue
            fut = self._executor.submit(self._fetch_tile, z, tx, ty)
            futures[fut] = (dx, dy)

        for fut in as_completed(futures):
            dx, dy = futures[fut]
            try:
                tile = fut.result()
                px_pos, py_pos = dx * ts, dy * ts
                h_t = min(ts, comp_h - py_pos)
                w_t = min(ts, comp_w - px_pos)
                if h_t > 0 and w_t > 0:
                    comp[py_pos:py_pos + h_t, px_pos:px_pos + w_t] = tile[:h_t, :w_t]
            except Exception:
                pass

        # ビューポートの切り出し
        cx_px = (tiles_x // 2) * ts + off_x
        cy_px = (tiles_y // 2) * ts + off_y
        x1 = max(0, min(cx_px - screen_w // 2, comp_w - screen_w))
        y1 = max(0, min(cy_px - screen_h // 2, comp_h - screen_h))
        cropped = comp[y1:y1 + screen_h, x1:x1 + screen_w]

        if cropped.shape[:2] != (screen_h, screen_w):
            cropped = cv2.resize(cropped, (screen_w, screen_h))
        return cropped

    def pan(self, dx_px: float, dy_px: float) -> None:
        """ピクセル単位のパンを地理座標に変換"""
        scale = 360.0 / (2 ** self.zoom_level * self._tile_size)
        self.center_lon = max(-180, min(180, self.center_lon + dx_px * scale))
        self.center_lat = max(-85, min(85, self.center_lat - dy_px * scale * 0.7))

    def zoom_in(self) -> None:
        if self.zoom_level < self.max_zoom:
            self.zoom_level += 1

    def zoom_out(self) -> None:
        if self.zoom_level > self.min_zoom:
            self.zoom_level -= 1

    def get_bounds(self) -> Optional[BoundingBox]:
        """現在のビュー範囲を返す"""
        # 概算値
        span = 360.0 / (2 ** self.zoom_level)
        return BoundingBox(
            self.center_lon - span / 2, self.center_lat - span / 4,
            self.center_lon + span / 2, self.center_lat + span / 4
        )


class WMSLayer(Layer):
    """WMS (Web Map Service) レイヤー"""

    def __init__(self, name: str, url: str, layer_name: str,
                 version: str = "1.1.1", image_format: str = "image/png") -> None:
        super().__init__(name, LayerType.WMS)
        self._url = url
        self._layer_name = layer_name
        self._version = version
        self._format = image_format
        self._wms: Optional[Any] = None
        self._bounds: Optional[BoundingBox] = None

        if HAS_OWSLIB:
            try:
                self._wms = WebMapService(url, version=version)
                if layer_name in self._wms.contents:
                    layer_info = self._wms.contents[layer_name]
                    bb = layer_info.boundingBoxWGS84
                    if bb:
                        self._bounds = BoundingBox(bb[0], bb[1], bb[2], bb[3])
            except Exception as e:
                logger.error("WMS接続失敗: %s", e)

    def render(self, view_bbox: BoundingBox, zoom_level: int,
               screen_w: int, screen_h: int) -> Optional[np.ndarray]:
        """WMSからGetMapリクエストで画像取得"""
        if self._wms is None:
            return self._render_fallback(view_bbox, screen_w, screen_h)

        try:
            response = self._wms.getmap(
                layers=[self._layer_name],
                srs="EPSG:4326",
                bbox=(view_bbox.min_x, view_bbox.min_y,
                      view_bbox.max_x, view_bbox.max_y),
                size=(screen_w, screen_h),
                format=self._format,
            )
            arr = np.frombuffer(response.read(), np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED)
            if img is not None:
                result = np.zeros((screen_h, screen_w, 4), dtype=np.uint8)
                if img.shape[2] == 4:
                    result[:, :, :3] = img[:, :, :3]
                    result[:, :, 3] = (img[:, :, 3] * self.opacity).astype(np.uint8)
                else:
                    result[:, :, :3] = img[:, :, :3]
                    result[:, :, 3] = int(self.opacity * 255)
                return result
        except Exception as e:
            logger.error("WMS GetMap失敗: %s", e)

        return None

    def _render_fallback(self, view_bbox: BoundingBox,
                         screen_w: int, screen_h: int) -> Optional[np.ndarray]:
        """owslibなしのフォールバック（直接HTTPリクエスト）"""
        try:
            params = (
                f"?SERVICE=WMS&VERSION={self._version}&REQUEST=GetMap"
                f"&LAYERS={self._layer_name}&SRS=EPSG:4326"
                f"&BBOX={view_bbox.min_x},{view_bbox.min_y},{view_bbox.max_x},{view_bbox.max_y}"
                f"&WIDTH={screen_w}&HEIGHT={screen_h}&FORMAT={self._format}"
            )
            url = self._url + params
            req = urllib.request.Request(url, headers={"User-Agent": "GISMapViewer/2.0"})
            resp = urllib.request.urlopen(req, timeout=10)
            arr = np.frombuffer(resp.read(), np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                result = np.zeros((screen_h, screen_w, 4), dtype=np.uint8)
                result[:, :, :3] = cv2.resize(img, (screen_w, screen_h))
                result[:, :, 3] = int(self.opacity * 255)
                return result
        except Exception as e:
            logger.error("WMSフォールバック失敗: %s", e)
        return None

    def get_bounds(self) -> Optional[BoundingBox]:
        return self._bounds


class WMTSLayer(Layer):
    """WMTS (Web Map Tile Service) レイヤー"""

    def __init__(self, name: str, url: str, layer_name: str) -> None:
        super().__init__(name, LayerType.WMTS)
        self._url = url
        self._layer_name = layer_name
        self._wmts: Optional[Any] = None
        self._bounds: Optional[BoundingBox] = None
        self._cache: OrderedDict[str, np.ndarray] = OrderedDict()
        self._lock = threading.Lock()

        if HAS_OWSLIB:
            try:
                self._wmts = WebMapTileService(url)
                if layer_name in self._wmts.contents:
                    layer_info = self._wmts.contents[layer_name]
                    bb = layer_info.boundingBoxWGS84
                    if bb:
                        self._bounds = BoundingBox(bb[0], bb[1], bb[2], bb[3])
            except Exception as e:
                logger.error("WMTS接続失敗: %s", e)

    def render(self, view_bbox: BoundingBox, zoom_level: int,
               screen_w: int, screen_h: int) -> Optional[np.ndarray]:
        if self._wmts is None:
            return None
        try:
            tile = self._wmts.gettile(
                layer=self._layer_name,
                tilematrixset="EPSG:3857",
                tilematrix=str(zoom_level),
                row=0, column=0,
                format="image/png",
            )
            arr = np.frombuffer(tile.read(), np.uint8)
            img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
            if img is not None:
                result = np.zeros((screen_h, screen_w, 4), dtype=np.uint8)
                result[:, :, :3] = cv2.resize(img, (screen_w, screen_h))
                result[:, :, 3] = int(self.opacity * 255)
                return result
        except Exception as e:
            logger.debug("WMTSタイル取得失敗: %s", e)
        return None

    def get_bounds(self) -> Optional[BoundingBox]:
        return self._bounds


class WFSLayer(VectorLayer):
    """WFS (Web Feature Service) レイヤー"""

    def __init__(self, name: str, url: str, type_name: str,
                 max_features: int = 1000) -> None:
        # 親クラスの__init__をスキップ（ファイル読み込みではないため）
        Layer.__init__(self, name, LayerType.WFS)
        self._url = url
        self._type_name = type_name
        self._max_features = max_features
        self._features: list[dict[str, Any]] = []
        self._bounds: Optional[BoundingBox] = None
        self._gdf: Optional[Any] = None
        self._load_wfs()

    def _load_wfs(self) -> None:
        """WFSからフィーチャー取得"""
        if HAS_OWSLIB:
            try:
                wfs = WebFeatureService(self._url, version="2.0.0")
                response = wfs.getfeature(
                    typename=self._type_name,
                    maxfeatures=self._max_features,
                    outputFormat="application/json",
                )
                data = json.loads(response.read())
                self._features = data.get("features", [])
                coords = self._extract_all_coords(self._features)
                if coords:
                    arr = np.array(coords)
                    self._bounds = BoundingBox(
                        float(arr[:, 0].min()), float(arr[:, 1].min()),
                        float(arr[:, 0].max()), float(arr[:, 1].max())
                    )
                logger.info("WFS読み込み完了: %s (%d features)", self._type_name, len(self._features))
            except Exception as e:
                logger.error("WFS読み込み失敗: %s", e)
        else:
            # owslib未使用時は直接HTTPでGeoJSON取得
            try:
                params = (
                    f"?SERVICE=WFS&VERSION=2.0.0&REQUEST=GetFeature"
                    f"&TYPENAMES={self._type_name}&COUNT={self._max_features}"
                    f"&OUTPUTFORMAT=application/json"
                )
                req = urllib.request.Request(
                    self._url + params,
                    headers={"User-Agent": "GISMapViewer/2.0"}
                )
                resp = urllib.request.urlopen(req, timeout=15)
                data = json.loads(resp.read())
                self._features = data.get("features", [])
                coords = self._extract_all_coords(self._features)
                if coords:
                    arr = np.array(coords)
                    self._bounds = BoundingBox(
                        float(arr[:, 0].min()), float(arr[:, 1].min()),
                        float(arr[:, 0].max()), float(arr[:, 1].max())
                    )
            except Exception as e:
                logger.error("WFS HTTPフォールバック失敗: %s", e)


class MBTilesLayer(Layer):
    """MBTilesレイヤー（SQLiteベースのタイルストレージ）"""

    def __init__(self, name: str, filepath: str, target_zoom: Optional[int] = None) -> None:
        super().__init__(name, LayerType.TILE)
        self._filepath = filepath
        self._target_zoom = target_zoom
        self._image: Optional[np.ndarray] = None
        self._load()

    def _load(self) -> None:
        """MBTilesファイルを読み込みタイルを合成"""
        if not os.path.exists(self._filepath):
            raise FileNotFoundError(f"MBTilesファイルが見つかりません: {self._filepath}")

        conn = sqlite3.connect(self._filepath)
        cur = conn.cursor()

        cur.execute("SELECT DISTINCT zoom_level FROM tiles ORDER BY zoom_level")
        zooms = [r[0] for r in cur.fetchall()]
        if not zooms:
            conn.close()
            raise ValueError("MBTilesにタイルが含まれていません")

        z = self._target_zoom if self._target_zoom in zooms else zooms[len(zooms) // 2]

        cur.execute(
            "SELECT MIN(tile_column), MAX(tile_column), "
            "MIN(tile_row), MAX(tile_row) FROM tiles WHERE zoom_level=?", (z,)
        )
        min_c, max_c, min_r, max_r = cur.fetchone()

        cols = min(max_c - min_c + 1, 50)
        rows = min(max_r - min_r + 1, 50)
        max_c = min_c + cols - 1
        max_r = min_r + rows - 1

        ts = 256
        img = np.full((rows * ts, cols * ts, 3), 30, dtype=np.uint8)
        loaded = 0

        cur.execute(
            "SELECT tile_column, tile_row, tile_data FROM tiles "
            "WHERE zoom_level=? AND tile_column BETWEEN ? AND ? "
            "AND tile_row BETWEEN ? AND ?",
            (z, min_c, max_c, min_r, max_r),
        )
        for col, row, data in cur:
            tile = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
            if tile is not None:
                px = (col - min_c) * ts
                py = (max_r - row) * ts  # TMS y-flip
                if 0 <= px < img.shape[1] - ts + 1 and 0 <= py < img.shape[0] - ts + 1:
                    img[py:py + ts, px:px + ts] = tile[:ts, :ts]
                    loaded += 1

        conn.close()
        self._image = img
        logger.info("MBTiles (zoom %d): %dタイル読み込み完了", z, loaded)

    def render(self, view_bbox: BoundingBox, zoom_level: int,
               screen_w: int, screen_h: int) -> Optional[np.ndarray]:
        if self._image is None:
            return None
        result = np.zeros((screen_h, screen_w, 4), dtype=np.uint8)
        resized = cv2.resize(self._image, (screen_w, screen_h), interpolation=cv2.INTER_LINEAR)
        result[:, :, :3] = resized
        result[:, :, 3] = int(self.opacity * 255)
        return result

    def get_bounds(self) -> Optional[BoundingBox]:
        return None

    def get_raw_image(self) -> Optional[np.ndarray]:
        return self._image


# ─── PostGISレイヤー ─────────────────────────────────────────────────

class PostGISLayer(VectorLayer):
    """PostGISデータベースからベクターデータを取得するレイヤー"""

    def __init__(self, name: str, connection_string: str, table: str,
                 geom_column: str = "geom", where: Optional[str] = None) -> None:
        Layer.__init__(self, name, LayerType.VECTOR)
        self._conn_str = connection_string
        self._table = table
        self._geom_col = geom_column
        self._where = where
        self._features: list[dict[str, Any]] = []
        self._bounds: Optional[BoundingBox] = None
        self._gdf: Optional[Any] = None
        self._load_postgis()

    def _load_postgis(self) -> None:
        """PostGISからデータ取得"""
        if not HAS_GEOPANDAS:
            raise ImportError("PostGIS接続にはgeopandasが必要です")
        try:
            import sqlalchemy
            engine = sqlalchemy.create_engine(self._conn_str)
            query = f"SELECT * FROM {self._table}"
            if self._where:
                query += f" WHERE {self._where}"
            self._gdf = gpd.read_postgis(query, engine, geom_col=self._geom_col)
            bounds = self._gdf.total_bounds
            self._bounds = BoundingBox(
                float(bounds[0]), float(bounds[1]),
                float(bounds[2]), float(bounds[3])
            )
            self._features = json.loads(self._gdf.to_json())["features"]
            if self._gdf.crs:
                self._crs = str(self._gdf.crs)
            logger.info("PostGIS読み込み完了: %s (%d features)", self._table, len(self._features))
        except Exception as e:
            logger.error("PostGIS接続失敗: %s", e)
            raise


# ─── レイヤーマネージャー ────────────────────────────────────────────

class LayerManager:
    """
    全レイヤーのライフサイクルとレンダリング順序を管理する。
    Z順序によるスタッキング、可視性制御、不透明度管理を提供する。
    """

    def __init__(self) -> None:
        self._layers: list[Layer] = []
        self._lock = threading.Lock()

    def add_layer(self, layer: Layer, z_order: Optional[int] = None) -> None:
        """レイヤーを追加"""
        with self._lock:
            if z_order is not None:
                layer.z_order = z_order
            else:
                layer.z_order = len(self._layers)
            self._layers.append(layer)
            self._layers.sort(key=lambda l: l.z_order)
        logger.info("レイヤー追加: %s (z=%d)", layer.name, layer.z_order)

    def remove_layer(self, name: str) -> bool:
        """名前でレイヤーを削除"""
        with self._lock:
            for i, layer in enumerate(self._layers):
                if layer.name == name:
                    self._layers.pop(i)
                    logger.info("レイヤー削除: %s", name)
                    return True
        return False

    def get_layer(self, name: str) -> Optional[Layer]:
        """名前でレイヤーを取得"""
        with self._lock:
            for layer in self._layers:
                if layer.name == name:
                    return layer
        return None

    def toggle_visibility(self, name: str) -> bool:
        """可視性をトグル"""
        layer = self.get_layer(name)
        if layer:
            layer.visible = not layer.visible
            return True
        return False

    def set_opacity(self, name: str, opacity: float) -> bool:
        """不透明度を設定"""
        layer = self.get_layer(name)
        if layer:
            layer.opacity = max(0.0, min(1.0, opacity))
            return True
        return False

    def move_layer(self, name: str, new_z: int) -> None:
        """レイヤーのZ順序を変更"""
        with self._lock:
            for layer in self._layers:
                if layer.name == name:
                    layer.z_order = new_z
            self._layers.sort(key=lambda l: l.z_order)

    def render_all(self, view_bbox: BoundingBox, zoom_level: int,
                   screen_w: int, screen_h: int) -> np.ndarray:
        """
        全可視レイヤーをZ順序に従い合成して返す。

        Returns:
            合成済みBGR画像
        """
        base = np.full((screen_h, screen_w, 3), (15, 15, 20), dtype=np.uint8)

        with self._lock:
            visible_layers = [l for l in self._layers if l.visible]

        for layer in visible_layers:
            try:
                rendered = layer.render(view_bbox, zoom_level, screen_w, screen_h)
                if rendered is None:
                    continue

                if rendered.shape[2] == 4:
                    # BGRA合成
                    alpha = rendered[:, :, 3:4].astype(np.float32) / 255.0
                    fg = rendered[:, :, :3].astype(np.float32)
                    bg = base.astype(np.float32)
                    base = (fg * alpha + bg * (1.0 - alpha)).astype(np.uint8)
                elif rendered.shape[2] == 3:
                    alpha = layer.opacity
                    base = cv2.addWeighted(rendered, alpha, base, 1.0 - alpha, 0)
            except Exception as e:
                logger.error("レイヤー '%s' の描画失敗: %s", layer.name, e)

        return base

    @property
    def layers(self) -> list[Layer]:
        """全レイヤーのリスト（読み取り専用）"""
        with self._lock:
            return list(self._layers)

    def get_combined_bounds(self) -> Optional[BoundingBox]:
        """全レイヤーの統合バウンディングボックスを返す"""
        bounds_list = [l.get_bounds() for l in self._layers if l.get_bounds()]
        if not bounds_list:
            return None
        return BoundingBox(
            min(b.min_x for b in bounds_list),
            min(b.min_y for b in bounds_list),
            max(b.max_x for b in bounds_list),
            max(b.max_y for b in bounds_list),
        )

    def __len__(self) -> int:
        return len(self._layers)