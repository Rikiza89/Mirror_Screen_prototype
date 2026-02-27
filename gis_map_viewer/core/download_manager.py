"""
ダウンロードマネージャーモジュール
タイル・ラスター・ベクターデータのバックグラウンドダウンロード、
進捗管理、ローカルキャッシュ保存を提供する。
"""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import queue
import sqlite3
import threading
import time
import urllib.request
from dataclasses import dataclass, field
from enum import Enum, auto
from pathlib import Path
from typing import Any, Callable, Optional

import cv2
import numpy as np

from core.config import AppConfig, DownloadConfig
from core.map_state import BoundingBox

logger = logging.getLogger(__name__)

try:
    import rasterio
    from rasterio.transform import from_bounds
    HAS_RASTERIO = True
except ImportError:
    HAS_RASTERIO = False

try:
    import geopandas as gpd
    HAS_GEOPANDAS = True
except ImportError:
    HAS_GEOPANDAS = False


class DownloadStatus(Enum):
    """ダウンロード状態"""
    QUEUED = auto()
    DOWNLOADING = auto()
    COMPLETED = auto()
    FAILED = auto()
    CANCELLED = auto()


class DataProvider(Enum):
    """データプロバイダー定義"""
    OSM = "OpenStreetMap"
    USGS = "USGS"
    NASA_EARTHDATA = "NASA Earthdata"
    MAPBOX = "Mapbox"
    SENTINEL = "Sentinel Hub"
    NATURAL_EARTH = "Natural Earth"
    CUSTOM_WMS = "Custom WMS"
    CUSTOM_WMTS = "Custom WMTS"
    CUSTOM_XYZ = "Custom XYZ"
    CUSTOM_WFS = "Custom WFS"


@dataclass
class ProviderInfo:
    """プロバイダー情報"""
    provider: DataProvider
    name: str
    url_template: str
    requires_token: bool = False
    token_env_var: Optional[str] = None
    max_zoom: int = 18
    attribution: str = ""


# デフォルトプロバイダー定義
DEFAULT_PROVIDERS: list[ProviderInfo] = [
    ProviderInfo(
        DataProvider.OSM, "OpenStreetMap",
        "https://tile.openstreetmap.org/{z}/{x}/{y}.png",
        attribution="© OpenStreetMap contributors",
    ),
    ProviderInfo(
        DataProvider.USGS, "USGS Topo",
        "https://basemap.nationalmap.gov/arcgis/rest/services/USGSTopo/MapServer/tile/{z}/{y}/{x}",
        attribution="© USGS",
    ),
    ProviderInfo(
        DataProvider.NASA_EARTHDATA, "NASA Blue Marble",
        "https://gibs.earthdata.nasa.gov/wmts/epsg4326/best/BlueMarble_ShadedRelief/default/EPSG4326_500m/{z}/{y}/{x}.jpeg",
        max_zoom=8,
        attribution="© NASA",
    ),
    ProviderInfo(
        DataProvider.MAPBOX, "Mapbox Satellite",
        "https://api.mapbox.com/v4/mapbox.satellite/{z}/{x}/{y}.png?access_token={token}",
        requires_token=True,
        token_env_var="MAPBOX_TOKEN",
        attribution="© Mapbox",
    ),
    ProviderInfo(
        DataProvider.NATURAL_EARTH, "Natural Earth",
        "https://tile.openstreetmap.org/{z}/{x}/{y}.png",  # フォールバック
        max_zoom=10,
        attribution="© Natural Earth",
    ),
]


@dataclass
class DownloadJob:
    """個別ダウンロードジョブ"""
    job_id: str
    provider: DataProvider
    bbox: BoundingBox
    zoom_range: tuple[int, int]
    status: DownloadStatus = DownloadStatus.QUEUED
    progress: float = 0.0
    total_tiles: int = 0
    downloaded_tiles: int = 0
    output_path: str = ""
    error_message: str = ""
    _cancel_flag: bool = False

    def cancel(self) -> None:
        """ジョブをキャンセル"""
        self._cancel_flag = True
        self.status = DownloadStatus.CANCELLED


class DownloadManager:
    """
    非同期ダウンロード管理システム。

    機能:
        - タイルダウンロードのキュー管理
        - バックグラウンド並列ダウンロード
        - MBTilesへのローカル保存
        - GeoTIFF変換
        - ベクターデータのGeoPackage保存
        - 進捗表示
        - キャッシュ管理
    """

    def __init__(self, config: Optional[AppConfig] = None) -> None:
        self._config = config or AppConfig()
        self._dl_cfg = self._config.download
        self._jobs: dict[str, DownloadJob] = {}
        self._queue: queue.Queue[str] = queue.Queue()
        self._lock = threading.Lock()
        self._workers: list[threading.Thread] = []
        self._running = True
        self._providers = {p.provider: p for p in DEFAULT_PROVIDERS}
        self._current_provider_index = 0
        self._callbacks: list[Callable[[DownloadJob], None]] = []

        # キャッシュディレクトリ確保
        os.makedirs(self._dl_cfg.cache_dir, exist_ok=True)

        # ワーカースレッド起動
        for i in range(self._dl_cfg.max_concurrent):
            t = threading.Thread(target=self._worker_loop, daemon=True, name=f"dl-worker-{i}")
            t.start()
            self._workers.append(t)

    def add_provider(self, info: ProviderInfo) -> None:
        """カスタムプロバイダーを追加"""
        self._providers[info.provider] = info

    def get_providers(self) -> list[ProviderInfo]:
        """利用可能なプロバイダー一覧"""
        return list(self._providers.values())

    def get_current_provider(self) -> ProviderInfo:
        """現在選択中のプロバイダー"""
        providers = list(self._providers.values())
        idx = self._current_provider_index % len(providers)
        return providers[idx]

    def next_provider(self) -> ProviderInfo:
        """次のプロバイダーに切替"""
        self._current_provider_index += 1
        return self.get_current_provider()

    def prev_provider(self) -> ProviderInfo:
        """前のプロバイダーに切替"""
        self._current_provider_index -= 1
        return self.get_current_provider()

    def on_progress(self, callback: Callable[[DownloadJob], None]) -> None:
        """進捗コールバック登録"""
        self._callbacks.append(callback)

    def queue_download(
        self,
        provider: DataProvider,
        bbox: BoundingBox,
        zoom_min: int = 1,
        zoom_max: int = 14,
        output_format: str = "mbtiles",
    ) -> str:
        """
        ダウンロードジョブをキューに追加する。

        Args:
            provider: データプロバイダー
            bbox: ダウンロード範囲
            zoom_min: 最小ズームレベル
            zoom_max: 最大ズームレベル
            output_format: 出力形式 ("mbtiles" / "geotiff")

        Returns:
            ジョブID
        """
        job_id = hashlib.md5(
            f"{provider.value}_{bbox.min_x}_{bbox.min_y}_{bbox.max_x}_{bbox.max_y}_{time.time()}".encode()
        ).hexdigest()[:12]

        # タイル数概算
        total_tiles = 0
        for z in range(zoom_min, zoom_max + 1):
            x_min, y_min = self._deg_to_tile(bbox.max_y, bbox.min_x, z)
            x_max, y_max = self._deg_to_tile(bbox.min_y, bbox.max_x, z)
            total_tiles += (x_max - x_min + 1) * (y_max - y_min + 1)

        ext = ".mbtiles" if output_format == "mbtiles" else ".tif"
        output_path = os.path.join(self._dl_cfg.cache_dir, f"{job_id}{ext}")

        job = DownloadJob(
            job_id=job_id,
            provider=provider,
            bbox=bbox,
            zoom_range=(zoom_min, zoom_max),
            total_tiles=total_tiles,
            output_path=output_path,
        )

        with self._lock:
            self._jobs[job_id] = job

        self._queue.put(job_id)
        logger.info("ダウンロードキュー追加: %s (%d tiles)", job_id, total_tiles)
        return job_id

    def get_job(self, job_id: str) -> Optional[DownloadJob]:
        """ジョブ情報取得"""
        with self._lock:
            return self._jobs.get(job_id)

    def get_active_jobs(self) -> list[DownloadJob]:
        """アクティブなジョブ一覧"""
        with self._lock:
            return [j for j in self._jobs.values()
                    if j.status in (DownloadStatus.QUEUED, DownloadStatus.DOWNLOADING)]

    def cancel_job(self, job_id: str) -> bool:
        """ジョブキャンセル"""
        with self._lock:
            job = self._jobs.get(job_id)
            if job:
                job.cancel()
                return True
        return False

    def show_progress(self) -> dict[str, dict[str, Any]]:
        """全ジョブの進捗状況を返す"""
        with self._lock:
            result = {}
            for jid, job in self._jobs.items():
                result[jid] = {
                    "status": job.status.name,
                    "progress": job.progress,
                    "downloaded": job.downloaded_tiles,
                    "total": job.total_tiles,
                    "provider": job.provider.value,
                    "output": job.output_path,
                }
            return result

    def _worker_loop(self) -> None:
        """ワーカースレッドのメインループ"""
        while self._running:
            try:
                job_id = self._queue.get(timeout=1.0)
            except queue.Empty:
                continue

            with self._lock:
                job = self._jobs.get(job_id)
                if job is None or job._cancel_flag:
                    continue
                job.status = DownloadStatus.DOWNLOADING

            try:
                self._execute_download(job)
                with self._lock:
                    if not job._cancel_flag:
                        job.status = DownloadStatus.COMPLETED
                        job.progress = 1.0
            except Exception as e:
                logger.error("ダウンロード失敗 %s: %s", job_id, e)
                with self._lock:
                    job.status = DownloadStatus.FAILED
                    job.error_message = str(e)
            finally:
                self._queue.task_done()

    def _execute_download(self, job: DownloadJob) -> None:
        """タイルダウンロードの実行"""
        provider_info = self._providers.get(job.provider)
        if provider_info is None:
            raise ValueError(f"未登録のプロバイダー: {job.provider}")

        url_template = provider_info.url_template

        # トークン置換
        if provider_info.requires_token and provider_info.token_env_var:
            token = os.environ.get(provider_info.token_env_var, "")
            if not token:
                raise ValueError(f"トークンが未設定: {provider_info.token_env_var}")
            url_template = url_template.replace("{token}", token)

        # MBTilesデータベース作成
        if job.output_path.endswith(".mbtiles"):
            self._download_to_mbtiles(job, url_template)
        else:
            self._download_to_geotiff(job, url_template)

    def _download_to_mbtiles(self, job: DownloadJob, url_template: str) -> None:
        """MBTiles形式でタイルを保存"""
        conn = sqlite3.connect(job.output_path)
        cur = conn.cursor()
        cur.execute("""
            CREATE TABLE IF NOT EXISTS tiles (
                zoom_level INTEGER, tile_column INTEGER,
                tile_row INTEGER, tile_data BLOB,
                PRIMARY KEY (zoom_level, tile_column, tile_row)
            )
        """)
        cur.execute("""
            CREATE TABLE IF NOT EXISTS metadata (
                name TEXT, value TEXT, PRIMARY KEY (name)
            )
        """)
        cur.execute("INSERT OR REPLACE INTO metadata VALUES ('name', ?)", (job.job_id,))
        cur.execute("INSERT OR REPLACE INTO metadata VALUES ('format', 'png')")
        conn.commit()

        downloaded = 0
        z_min, z_max = job.zoom_range
        bbox = job.bbox

        for z in range(z_min, z_max + 1):
            if job._cancel_flag:
                break
            x_min, y_min = self._deg_to_tile(bbox.max_y, bbox.min_x, z)
            x_max, y_max = self._deg_to_tile(bbox.min_y, bbox.max_x, z)

            for x in range(x_min, x_max + 1):
                if job._cancel_flag:
                    break
                for y in range(y_min, y_max + 1):
                    if job._cancel_flag:
                        break
                    try:
                        url = url_template.format(z=z, x=x, y=y)
                        req = urllib.request.Request(url, headers={
                            "User-Agent": "GISMapViewer/2.0"
                        })
                        resp = urllib.request.urlopen(req, timeout=self._dl_cfg.timeout_seconds)
                        tile_data = resp.read()

                        # TMS y-flip
                        tms_y = (2 ** z) - 1 - y
                        cur.execute(
                            "INSERT OR REPLACE INTO tiles VALUES (?, ?, ?, ?)",
                            (z, x, tms_y, tile_data),
                        )
                        downloaded += 1
                    except Exception as e:
                        logger.debug("タイル取得失敗 z=%d x=%d y=%d: %s", z, x, y, e)

                    with self._lock:
                        job.downloaded_tiles = downloaded
                        job.progress = downloaded / max(job.total_tiles, 1)

                    # 進捗コールバック通知
                    for cb in self._callbacks:
                        try:
                            cb(job)
                        except Exception:
                            pass

            conn.commit()

        conn.close()
        logger.info("MBTilesダウンロード完了: %s (%d tiles)", job.output_path, downloaded)

    def _download_to_geotiff(self, job: DownloadJob, url_template: str) -> None:
        """GeoTIFF形式でラスターを保存"""
        if not HAS_RASTERIO:
            # rasterioなしの場合はPNG合成で代替
            self._download_to_png_fallback(job, url_template)
            return

        bbox = job.bbox
        z = job.zoom_range[1]  # 最大ズームで取得

        x_min, y_min = self._deg_to_tile(bbox.max_y, bbox.min_x, z)
        x_max, y_max = self._deg_to_tile(bbox.min_y, bbox.max_x, z)

        cols = x_max - x_min + 1
        rows = y_max - y_min + 1
        ts = 256
        composite = np.zeros((rows * ts, cols * ts, 3), dtype=np.uint8)
        downloaded = 0

        for x in range(x_min, x_max + 1):
            if job._cancel_flag:
                break
            for y in range(y_min, y_max + 1):
                if job._cancel_flag:
                    break
                try:
                    url = url_template.format(z=z, x=x, y=y)
                    req = urllib.request.Request(url, headers={"User-Agent": "GISMapViewer/2.0"})
                    resp = urllib.request.urlopen(req, timeout=self._dl_cfg.timeout_seconds)
                    arr = np.frombuffer(resp.read(), np.uint8)
                    tile = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if tile is not None:
                        px = (x - x_min) * ts
                        py = (y - y_min) * ts
                        h_t = min(ts, composite.shape[0] - py)
                        w_t = min(ts, composite.shape[1] - px)
                        composite[py:py + h_t, px:px + w_t] = tile[:h_t, :w_t]
                    downloaded += 1
                except Exception:
                    pass

                with self._lock:
                    job.downloaded_tiles = downloaded
                    job.progress = downloaded / max(job.total_tiles, 1)

        # GeoTIFF書き出し
        transform = from_bounds(
            bbox.min_x, bbox.min_y, bbox.max_x, bbox.max_y,
            composite.shape[1], composite.shape[0],
        )
        # BGR→RGBに変換
        rgb = cv2.cvtColor(composite, cv2.COLOR_BGR2RGB)

        with rasterio.open(
            job.output_path, "w", driver="GTiff",
            height=rgb.shape[0], width=rgb.shape[1], count=3,
            dtype="uint8", crs="EPSG:4326", transform=transform,
        ) as dst:
            for i in range(3):
                dst.write(rgb[:, :, i], i + 1)

        logger.info("GeoTIFFダウンロード完了: %s", job.output_path)

    def _download_to_png_fallback(self, job: DownloadJob, url_template: str) -> None:
        """rasterio不使用時のPNGフォールバック"""
        bbox = job.bbox
        z = job.zoom_range[1]
        x_min, y_min = self._deg_to_tile(bbox.max_y, bbox.min_x, z)
        x_max, y_max = self._deg_to_tile(bbox.min_y, bbox.max_x, z)
        cols = x_max - x_min + 1
        rows = y_max - y_min + 1
        ts = 256
        composite = np.full((rows * ts, cols * ts, 3), 30, dtype=np.uint8)
        downloaded = 0

        for x in range(x_min, x_max + 1):
            for y in range(y_min, y_max + 1):
                if job._cancel_flag:
                    break
                try:
                    url = url_template.format(z=z, x=x, y=y)
                    req = urllib.request.Request(url, headers={"User-Agent": "GISMapViewer/2.0"})
                    resp = urllib.request.urlopen(req, timeout=self._dl_cfg.timeout_seconds)
                    arr = np.frombuffer(resp.read(), np.uint8)
                    tile = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                    if tile is not None:
                        px = (x - x_min) * ts
                        py = (y - y_min) * ts
                        h_t = min(ts, composite.shape[0] - py)
                        w_t = min(ts, composite.shape[1] - px)
                        composite[py:py + h_t, px:px + w_t] = tile[:h_t, :w_t]
                    downloaded += 1
                except Exception:
                    pass
                with self._lock:
                    job.downloaded_tiles = downloaded
                    job.progress = downloaded / max(job.total_tiles, 1)

        out_path = job.output_path.replace(".tif", ".png")
        cv2.imwrite(out_path, composite)
        job.output_path = out_path
        logger.info("PNGフォールバック完了: %s", out_path)

    def save_vector_as_gpkg(self, gdf: Any, name: str) -> str:
        """GeoDataFrameをGeoPackageとして保存"""
        if not HAS_GEOPANDAS:
            raise ImportError("geopandasが必要です")
        output_path = os.path.join(self._dl_cfg.cache_dir, f"{name}.gpkg")
        gdf.to_file(output_path, driver="GPKG")
        logger.info("GeoPackage保存完了: %s", output_path)
        return output_path

    def get_cache_size_mb(self) -> float:
        """キャッシュサイズ（MB）"""
        total = 0
        for dirpath, _, filenames in os.walk(self._dl_cfg.cache_dir):
            for f in filenames:
                total += os.path.getsize(os.path.join(dirpath, f))
        return total / (1024 * 1024)

    def clear_cache(self) -> None:
        """キャッシュをクリア"""
        import shutil
        shutil.rmtree(self._dl_cfg.cache_dir, ignore_errors=True)
        os.makedirs(self._dl_cfg.cache_dir, exist_ok=True)
        logger.info("キャッシュクリア完了")

    def shutdown(self) -> None:
        """ワーカースレッドの終了"""
        self._running = False
        for w in self._workers:
            w.join(timeout=2.0)

    @staticmethod
    def _deg_to_tile(lat: float, lon: float, z: int) -> tuple[int, int]:
        """緯度経度 → タイル座標変換"""
        n = 2 ** z
        x = int((lon + 180.0) / 360.0 * n)
        lat_r = math.radians(lat)
        y = int((1.0 - math.log(math.tan(lat_r) + 1.0 / math.cos(lat_r)) / math.pi) / 2.0 * n)
        return max(0, min(x, n - 1)), max(0, min(y, n - 1))