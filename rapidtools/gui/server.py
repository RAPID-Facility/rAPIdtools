# Copyright (c) 2025 The University of Washington
#
# This file is part of rapidtools.
#
# Redistribution and use in source and binary forms, with or without
# modification, are permitted provided that the following conditions are met:
#
# 1. Redistributions of source code must retain the above copyright notice,
# this list of conditions and the following disclaimer.
#
# 2. Redistributions in binary form must reproduce the above copyright notice,
# this list of conditions and the following disclaimer in the documentation
# and/or other materials provided with the distribution.
#
# 3. Neither the name of the copyright holder nor the names of its contributors
# may be used to endorse or promote products derived from this software without
# specific prior written permission.
#
# THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"
# AND ANY EXPRESS OR IMPLIED WARRANTIES, INCLUDING, BUT NOT LIMITED TO, THE
# IMPLIED WARRANTIES OF MERCHANTABILITY AND FITNESS FOR A PARTICULAR PURPOSE
# ARE DISCLAIMED. IN NO EVENT SHALL THE COPYRIGHT HOLDER OR CONTRIBUTORS BE
# LIABLE FOR ANY DIRECT, INDIRECT, INCIDENTAL, SPECIAL, EXEMPLARY, OR
# CONSEQUENTIAL DAMAGES (INCLUDING, BUT NOT LIMITED TO, PROCUREMENT OF
# SUBSTITUTE GOODS OR SERVICES; LOSS OF USE, DATA, OR PROFITS; OR BUSINESS
# INTERRUPTION) HOWEVER CAUSED AND ON ANY THEORY OF LIABILITY, WHETHER IN
# CONTRACT, STRICT LIABILITY, OR TORT (INCLUDING NEGLIGENCE OR OTHERWISE)
# ARISING IN ANY WAY OUT OF THE USE OF THIS SOFTWARE, EVEN IF ADVISED OF THE
# POSSIBILITY OF SUCH DAMAGE.
#
# You should have received a copy of the BSD 3-Clause License along with
# rapidtools. If not, see <http://www.opensource.org/licenses/>.
#
# Contributors:
# Barbaros Cetiner
#
# Last updated:
# 09-30-2026

"""
Local web server behind the rapidtools asset-analysis GUI.

The server is intentionally built on the Python standard library only
(``http.server``) so that the GUI adds no dependencies to ``rapidtools``. It
serves a single-page application from ``rapidtools/gui/static`` and exposes a
small JSON API to the page.

The server never calls the analysis code directly. Every run (a download, a
detection, an inference, a prompt-assistant request) is written as a *job
file* under ``<output_dir>/jobs`` and handed to :mod:`rapidtools.jobs`, which
executes it on a background thread and reports in a result file next to it.
The same job files run unchanged from a terminal with ``rapidtools-job run``.

Launch with ``rapidtools-gui`` or ``python -m rapidtools.gui``.

Example:
    >>> from rapidtools.gui.server import create_server
    >>>
    >>> server = create_server(port=0, output_dir='out')  # port 0: any free port
    >>> server.url.startswith('http://localhost:')
    True
    >>> server.server_close()
"""

from __future__ import annotations

import argparse
import datetime as _dt
import gzip
import hashlib
import json
import logging
import mimetypes
import os
import secrets
import shutil
import socket
import sys
import tempfile
import threading
import time
import webbrowser
from collections import OrderedDict
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from http import HTTPStatus
from http.cookies import SimpleCookie
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from rapidtools.config import configure_logging
from rapidtools.core import OperationCanceled, PhysicalAssetCollection
from rapidtools.gui.exports import EXPORT_FORMATS, bundle, export_assets
from rapidtools.gui.logging_utils import CallbackLogHandler, LogBuffer, ProgressStream
from rapidtools.gui.notify import JobSummary, NotificationConfig, Notifier
from rapidtools.gui.preview import (
    RasterPreview,
    RasterTiler,
    project_collection,
    render_preview,
)
from rapidtools.gui.prompt_builder import (
    ASSIST_ACTIONS,
    SAMPLE_SPEC,
    PromptSpec,
    assemble_prompt,
    describe_marking,
)
from rapidtools.gui.workflow import (
    BASEMAP_PROVIDERS,
    DEFAULT_GEMINI_MODEL_ID,
    GEMMA4_MODEL_IDS,
    IMAGERY_SOURCES,
    MODEL_BACKENDS,
    STREET_CLASS_EXAMPLES,
    AssetAnalysisWorkflow,
    list_available_models,
    parse_asset_list,
)
from rapidtools.jobs import Job, JobError, JobRunner, Secrets, StepResult, new_job
from rapidtools.jobs.schema import write_json_atomic
from rapidtools.models.catalogs import MODEL_DEFAULTS

logger = logging.getLogger(__name__)

STATIC_DIR = Path(__file__).parent / 'static'
# Job files are written to this folder inside the output directory.
JOBS_DIRNAME = 'jobs'
# How the GUI identifies itself in the job files it writes.
GUI_CLIENT = 'rapidtools-gui'
SAMPLE_RASTERS = ('eaton_patch1', 'eaton_patch2')
# Prompts from the dataset registry offered in the GUI, keyed by short name.
SAMPLE_PROMPTS: dict[str, dict[str, str]] = {
    'aerial_chs': {
        'dataset': 'aerial_chs_prompts',
        'label': 'Aerial CHS combustion level (buildings)',
        'imagery': 'aerial',
    },
    'street_chs': {
        'dataset': 'street_chs_prompts',
        'label': 'Street-level CHS combustion level (buildings)',
        'imagery': 'street',
    },
    'street_recovery': {
        'dataset': 'street_recovery_prompts',
        'label': 'Street-level recovery progress (two dates, JSON)',
        'imagery': 'multi-temporal street',
    },
}
SAMPLE_PROMPT_DATASET = SAMPLE_PROMPTS['aerial_chs']['dataset']
MAPILLARY_TOKEN_DATASET = 'mapillary_token'
# Basemap tiles served to the map picker: cache size and allowed providers.
TILE_CACHE_SIZE = 800
# A tile takes a fraction of a second to arrive from Bing or Google and a
# browser asks for only six at a time, so the tiles of a view are downloaded
# side by side: this many at once, and at most this many per prefetch request.
TILE_FETCH_WORKERS = 16
MAX_TILE_PREFETCH = 256
# Coverage lookups list Mapillary's zoom-14 tiles; cap how many one view may span.
MAX_COVERAGE_TILES = 36
MAX_COVERAGE_POINTS = 4000
_TILE_SESSION = None
_TILE_SESSION_LOCK = threading.Lock()
SEQUENCE_CACHE_SIZE = 600
# Address search goes through OpenStreetMap's Nominatim (no key; keep it light).
GEOCODE_URL = 'https://nominatim.openstreetmap.org/search'
MAX_OVERLAY_FEATURES = 5000
# Low-zoom index of survey routes, built once per server and cached on disk so
# the map can show where street-level imagery exists before the user zooms in.
OVERVIEW_BBOX = (-125.0, 24.0, -66.0, 50.0)  # continental US
OVERVIEW_ZOOM = 6
OVERVIEW_MAX_AGE_S = 7 * 86400
OVERVIEW_WORKERS = 8
# Route database: every RAPID survey route at zoom-13 detail (about 1 m), built
# once from the coverage tiles that the overview says contain routes, stored
# gzipped under the cache directory and served to the map in one request.
ROUTES_ZOOM = 13
ROUTES_FILE = f'survey_routes_z{ROUTES_ZOOM}.json.gz'


def _routes_tiles(
    lines: list[list[float]], zoom: int = ROUTES_ZOOM
) -> list[tuple[int, int, int]]:
    """
    The ``(x, y, zoom)`` tiles touched by longitude/latitude polylines.

    Example:
        >>> _routes_tiles([[-117.49, 47.71, -117.48, 47.72]], zoom=13)
        [(1422, 2857, 13)]
    """
    import math

    n = 2**zoom
    tiles: set[tuple[int, int]] = set()
    for line in lines:
        lons, lats = line[0::2], line[1::2]
        if not lons:
            continue

        def tx(lon: float) -> int:
            return min(n - 1, max(0, int((lon + 180.0) / 360.0 * n)))

        def ty(lat: float) -> int:
            r = math.radians(max(-85.0, min(85.0, lat)))
            return min(
                n - 1,
                max(
                    0,
                    int(
                        (1 - math.log(math.tan(r) + 1 / math.cos(r)) / math.pi) / 2 * n
                    ),
                ),
            )

        for x in range(tx(min(lons)), tx(max(lons)) + 1):
            for y in range(ty(max(lats)), ty(min(lats)) + 1):
                tiles.add((x, y))
    return [(x, y, zoom) for x, y in sorted(tiles)]


def _overview_tiles() -> list[tuple[int, int, int]]:
    """The ``(x, y, z)`` coverage tiles that make up the overview index."""
    from rapidtools.core import BoundingBox
    from rapidtools.data_sources import TileUtils

    return TileUtils.bbox_to_mapbox_tiles(
        BoundingBox(*OVERVIEW_BBOX), zoom=OVERVIEW_ZOOM
    )


mimetypes.add_type('image/webp', '.webp')


def _geocode(query: str, limit: int = 6) -> list[dict[str, Any]]:
    """
    Look an address or place name up with Nominatim.

    Args:
        query (str): Free text such as ``'Altadena, CA'``.
        limit (int): Maximum number of matches.

    Returns:
        list[dict[str, Any]]: ``name``, ``lon``, ``lat`` and ``bbox``
        (``[min_lon, min_lat, max_lon, max_lat]``) per match, best first.

    Raises:
        requests.RequestException: On a network error or non-2xx reply.
    """
    import requests

    from rapidtools.config import REQUESTS_HEADERS, REQUESTS_TIMEOUT_VAL

    params: dict[str, str | int] = {'q': query, 'format': 'jsonv2', 'limit': limit}
    response = requests.get(
        GEOCODE_URL,
        params=params,
        headers={**REQUESTS_HEADERS, 'User-Agent': 'rapidtools-gui (asset analysis)'},
        timeout=REQUESTS_TIMEOUT_VAL,
    )
    response.raise_for_status()
    matches = []
    for item in response.json():
        try:
            south, north, west, east = (float(v) for v in item['boundingbox'])
            matches.append(
                {
                    'name': str(item.get('display_name', '')),
                    'lon': float(item['lon']),
                    'lat': float(item['lat']),
                    'bbox': [west, south, east, north],
                }
            )
        except (KeyError, TypeError, ValueError):
            continue
    return matches


def _fetch_basemap_tile(provider: str, z: int, x: int, y: int) -> bytes | None:
    """
    Download one 256 px satellite tile from Bing or Google.

    Args:
        provider (str): ``'bing'`` or ``'google'``.
        z (int): Zoom level.
        x (int): Tile column.
        y (int): Tile row.

    Returns:
        bytes | None: JPEG/PNG bytes, or ``None`` when the request fails.

    Raises:
        ValueError: For an unknown provider or an off-grid address.
    """
    global _TILE_SESSION
    if provider not in BASEMAP_PROVIDERS:
        raise ValueError(f'Unknown basemap provider {provider!r}.')
    if not (0 <= z <= BASEMAP_PROVIDERS[provider]['max_zoom']) or not (
        0 <= x < 2**z and 0 <= y < 2**z
    ):
        raise ValueError('Tile address is outside the grid.')
    if provider == 'bing':
        from rapidtools.data_sources.bing_aerial_image_extractor import (
            BING_TILE_URL,
            BingAerialImageExtractor,
        )

        url = BING_TILE_URL.format(
            quadkey=BingAerialImageExtractor.tile_to_quadkey(x, y, z)
        )
    else:
        from rapidtools.data_sources.google_aerial_image_extractor import (
            GOOGLE_TILE_URL,
        )

        url = GOOGLE_TILE_URL.format(subdomain=(x + y) % 4, layer='s', x=x, y=y, z=z)
    with _TILE_SESSION_LOCK:
        if _TILE_SESSION is None:
            from requests.adapters import HTTPAdapter

            from rapidtools.config import get_configured_session

            tile_session = get_configured_session()
            # One kept-alive connection per download thread:
            for prefix in ('https://', 'http://'):
                retries = getattr(tile_session.get_adapter(prefix), 'max_retries', 0)
                tile_session.mount(
                    prefix,
                    HTTPAdapter(max_retries=retries, pool_maxsize=TILE_FETCH_WORKERS),
                )
            _TILE_SESSION = tile_session
        session = _TILE_SESSION
    try:
        from rapidtools.config import REQUESTS_TIMEOUT_VAL

        response = session.get(url, timeout=REQUESTS_TIMEOUT_VAL)
        if response.status_code == 200 and response.content:
            return response.content
    except Exception as exc:  # noqa: BLE001 - a missing tile is not an error
        logger.debug(f'Basemap tile {provider} {z}/{x}/{y} failed: {exc}')
    return None


MAX_TEXT_FILE_BYTES = 1_000_000

TOKEN_COOKIE = 'rapidtools_token'

LOGIN_PAGE = """<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>rAPIdtools · Sign in</title>
<style>
body{margin:0;min-height:100vh;display:grid;place-items:center;background:#f3f5f8;
font:14px/1.45 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,Arial,sans-serif;
color:#1c2430}
.card{background:#fff;border:1px solid #e1e6ee;border-radius:14px;padding:28px 30px;
width:min(380px,90vw);box-shadow:0 8px 24px rgba(16,24,40,.08)}
h1{font-size:18px;margin:0 0 6px}p{color:#5d6b7c;margin:0 0 16px}
input{width:100%;box-sizing:border-box;padding:10px;border:1px solid #cfd6e1;
border-radius:8px;font:inherit}
button{margin-top:12px;width:100%;padding:10px;border:0;border-radius:8px;
background:#2f6fed;color:#fff;font-weight:600;cursor:pointer}
.err{color:#d64545;margin-top:10px;display:none}
</style></head><body><form class="card" id="f">
<h1>rAPIdtools · Asset Analysis</h1>
<p>This server is shared. Enter the access token you received from its owner.</p>
<input id="t" type="password" placeholder="Access token" autofocus
 autocomplete="off">
<button type="submit">Continue</button>
<div class="err" id="e">That token was not accepted.</div>
</form><script>
document.getElementById('f').addEventListener('submit',async(ev)=>{ev.preventDefault();
const r=await fetch('/api/login',{method:'POST',
headers:{'Content-Type':'application/json'},
body:JSON.stringify({token:document.getElementById('t').value.trim()})});
if(r.ok){location.replace('/');}
else{document.getElementById('e').style.display='block';}});
</script></body></html>"""

FILE_KINDS: dict[str, tuple[str, ...]] = {
    'raster': ('.tif', '.tiff'),
    'geojson': ('.geojson', '.json'),
    'text': ('.txt', '.md'),
    'dir': (),
}


class ApiError(Exception):
    """
    An error that should be reported to the browser with an HTTP status.

    Handlers raise this for expected failures (bad input, missing files, busy
    server). The request handler converts it into a JSON ``{"error": ...}``
    response with the given status instead of a 500.

    Example:
        >>> from http import HTTPStatus
        >>> from rapidtools.gui.server import ApiError
        >>>
        >>> err = ApiError('Raster not found', HTTPStatus.NOT_FOUND)
        >>> str(err), int(err.status)
        ('Raster not found', 404)
    """

    def __init__(self, message: str, status: int = HTTPStatus.BAD_REQUEST) -> None:
        """
        Initialize the error.

        Args:
            message (str): Human-readable message shown in the browser.
            status (int): HTTP status code. Defaults to ``400 Bad Request``.
        """
        super().__init__(message)
        self.status = status


class AppState:
    """
    All mutable server state, guarded by a single lock.

    One instance lives for the lifetime of a :class:`GuiServer`. It owns the
    loaded raster previews and tilers, the current asset collection, the list
    of result files, the log buffer, the workflow object and the background
    job thread.

    Example:
        >>> from rapidtools.gui.server import AppState
        >>>
        >>> state = AppState('out')
        >>> state.busy(), state.status
        (False, 'Ready.')
        >>> state.to_json()['job']['status']
        'idle'
    """

    def __init__(self, output_dir: Path) -> None:
        """
        Create an idle state rooted at ``output_dir``.

        Args:
            output_dir (Path): Where downloads, crops and results are written.
                ``~`` is expanded and the path is resolved.
        """
        self.lock = threading.RLock()
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.previews: dict[str, RasterPreview] = {}
        self.tilers: dict[str, RasterTiler] = {}
        self.raster_path: Path | None = None
        self.collection: PhysicalAssetCollection | None = None
        # The GeoJSON file that holds the collection; jobs read assets from it.
        self.collection_path: Path | None = None
        self.collection_source = ''
        self.collection_version = 0
        # Attributes the last inference wrote, leading field of the prompt
        # first, and a counter that tells the page a new inference finished.
        self.output_attributes: list[str] = []
        self.output_version = 0
        self.results: list[dict[str, str]] = []
        self.status = 'Ready.'
        self.job: dict[str, Any] = {'name': None, 'status': 'idle', 'message': ''}
        self.log = LogBuffer()
        self.workflow = AssetAnalysisWorkflow(progress_callback=self.set_status)
        self._worker: threading.Thread | None = None
        self.data_root: Path | None = None
        self.token_required = False
        self.basemap_label = ''
        # Where the active raster came from: ``'local'`` for a file of the
        # user's (or a sample), else the provider of a downloaded basemap.
        self.raster_origin = ''
        # The basemap a detection ran on: its provider and file.
        self.detection_basemap: tuple[str, Path] | None = None
        # What the folder loaded in step 1 holds (see
        # rapidtools.gui.inventory.scan_imagery_folder), or None.
        self.inventory: dict[str, Any] | None = None
        # Where to tell the user when the running job ends (email or webhook),
        # the sender, the link put in messages and the last delivery outcome.
        self.notifier = Notifier()
        self.notify: dict[str, str] = {'target': '', 'kind': ''}
        self.notify_last: dict[str, Any] = {'seq': 0, 'ok': None, 'message': ''}
        self.public_url = ''
        # When a browser (not a monitoring probe) last used the API; the
        # idle-shutdown script reads ``idle_s`` from /api/state.
        self.last_activity = time.time()
        # Satellite tiles served to the map, most recent last.
        self.tile_cache: OrderedDict[tuple[str, int, int, int], bytes] = OrderedDict()
        self.tile_lock = threading.Lock()
        # Tiles being downloaded right now, so a tile asked for twice is
        # fetched once, and the threads that download them.
        self.tile_pending: dict[tuple[str, int, int, int], Future[bytes | None]] = {}
        self.tile_pool = ThreadPoolExecutor(
            max_workers=TILE_FETCH_WORKERS, thread_name_prefix='basemap-tile'
        )
        self.mapillary_clients: dict[str, Any] = {}
        # The RAPID Mapillary token, held in memory only once it is downloaded.
        self.rapid_mapillary_token: str | None = None
        self.rapid_token_lock = threading.Lock()
        # Decoded Mapillary coverage tiles (survey sequences), per filter.
        self.sequence_cache: OrderedDict[tuple, dict[str, Any]] = OrderedDict()
        # Low-zoom survey overview, keyed by the RAPID-only flag.
        self.overview: dict[bool, dict[str, Any]] = {}
        # The RAPID route database: build status and the gzipped payload.
        self.routes: dict[str, Any] = {
            'status': 'idle',
            'done': 0,
            'total': 0,
            'n_routes': 0,
            'built_at': '',
            'error': '',
        }
        self.routes_gz: bytes | None = None
        self.cache_dir = Path.home() / '.cache' / 'rapidtools'
        # Outcome of the latest prompt-assistant request; ``seq`` increments
        # per request so the browser can tell a new answer from an old one.
        self.assistant: dict[str, Any] = {
            'seq': 0,
            'status': 'idle',
            'action': None,
            'model': '',
            'result': None,
            'error': '',
        }

    # ------------------------------------------------------------ helpers
    def set_status(self, message: str) -> None:
        """
        Replace the one-line status shown at the top of the GUI.

        Args:
            message (str): The new status text.
        """
        with self.lock:
            self.status = message

    def set_collection(
        self,
        collection: PhysicalAssetCollection | None,
        source: str,
        path: Path | None = None,
        output_attributes: list[str] | None = None,
    ) -> None:
        """
        Replace the active asset collection and bump its version counter.

        Args:
            collection (PhysicalAssetCollection | None): The new collection, or
                ``None`` to clear it.
            source (str): Short provenance label (e.g. ``'detected'``).
            path (Path | None): The GeoJSON file holding the collection, which
                the next job reads its assets from. ``None`` when it was
                never written; a copy is then made on demand.
            output_attributes (list[str] | None): For a collection an
                inference just finished on, the attributes it wrote, leading
                field of the prompt first. The page colors the assets by the
                first of them. ``None`` for any other collection.
        """
        with self.lock:
            self.collection = collection
            self.collection_path = Path(path) if path is not None else None
            self.collection_source = source
            self.collection_version += 1
            self.output_attributes = list(output_attributes or [])
            if output_attributes is not None:
                self.output_version += 1

    def add_result(self, label: str, path: Path | None) -> None:
        """
        Register a downloadable result file, replacing an entry with the same path.

        Args:
            label (str): Label shown in the results list.
            path (Path | None): File path; ``None`` is ignored.
        """
        if path is None:
            return
        with self.lock:
            entry = {'label': label, 'path': str(path), 'name': Path(path).name}
            self.results = [r for r in self.results if r['path'] != entry['path']]
            self.results.append(entry)

    def set_preview(self, key: str, preview: RasterPreview) -> None:
        """
        Store a rendered preview (and a matching tiler) under ``key``.

        The preview's ``version`` is set to one more than the previous preview
        stored under the same key so the browser can invalidate its cache.

        Args:
            key (str): ``'raster'`` for recon imagery or ``'basemap'`` for Bing.
            preview (RasterPreview): The rendered preview.
        """
        with self.lock:
            previous = self.previews.get(key)
            preview.version = (previous.version + 1) if previous else 1
            self.previews[key] = preview
            self.tilers[key] = RasterTiler(preview.path)

    def reset(self) -> None:
        """Forget every loaded raster, collection, result and log line."""
        with self.lock:
            self.previews.clear()
            self.tilers.clear()
            self.raster_path = None
            self.collection = None
            self.collection_path = None
            self.collection_source = ''
            self.collection_version += 1
            self.output_attributes = []
            self.results.clear()
            self.status = 'Ready.'
            self.basemap_label = ''
            self.raster_origin = ''
            self.detection_basemap = None
            self.inventory = None
            self.log.clear()

    def set_assistant(self, **fields: Any) -> None:
        """
        Update the prompt-assistant record shown to the browser.

        Args:
            **fields: Keys of :attr:`assistant` to replace (``status``,
                ``result``, ``error``, ...). Passing ``seq=True`` bumps the
                sequence number.
        """
        with self.lock:
            if fields.pop('seq', False):
                self.assistant['seq'] += 1
            self.assistant.update(fields)

    # --------------------------------------------------------------- jobs
    def busy(self) -> bool:
        """
        Report whether a background job is currently running.

        Returns:
            bool: ``True`` while the worker thread is alive.
        """
        return self._worker is not None and self._worker.is_alive()

    def start_job(
        self,
        name: str,
        target: Callable[[], Any],
        details: dict[str, Any] | None = None,
    ) -> None:
        """
        Run ``target`` on a background thread, streaming logs and tqdm.

        While the job runs, ``sys.stderr`` is swapped for a
        :class:`~rapidtools.gui.logging_utils.ProgressStream` so ``tqdm`` bars
        appear live in the GUI log. The job record is updated to ``done``,
        ``canceled`` (on :class:`~rapidtools.core.OperationCanceled`) or
        ``error`` when the target returns or raises.

        Args:
            name (str): Job name shown in the GUI (e.g. ``'Detection'``).
            target (Callable[[], Any]): The work to perform.
            details (dict[str, Any] | None): Extra fields for the job record
                of ``GET /api/state``; a rapidtools job passes the paths of
                its job file (``file``) and result file (``result_file``).

        Raises:
            ApiError: With status ``409 Conflict`` if a job is already running.

        Example:
            >>> from rapidtools.gui.server import AppState
            >>>
            >>> state = AppState('out')
            >>> state.start_job('Demo', lambda: None)
            >>> state._worker.join()
            >>> state.job['status'], state.status
            ('done', 'Demo finished.')
        """
        with self.lock:
            if self.busy():
                raise ApiError(
                    f'A job is already running ({self.job["name"]}).',
                    HTTPStatus.CONFLICT,
                )
            self.job = {
                'name': name,
                'status': 'running',
                'message': '',
                'started_at': time.time(),
                **(details or {}),
            }
            self.status = f'{name} started...'
            self.log.add_line(f'--- {name} ---')
            if details and details.get('file'):
                self.log.add_line(f'Job file: {details["file"]}')

        def runner() -> None:
            """Thread body: redirect stderr, run the target, record the outcome."""
            original_stderr = sys.stderr
            sys.stderr = ProgressStream(
                on_line=self.log.add_line,
                on_progress=self.log.set_progress,
                on_progress_end=self.log.end_progress,
                fallback=original_stderr,
            )
            try:
                target()
            except OperationCanceled:
                self._finish_job('canceled', f'{name} canceled.')
            except Exception as exc:  # noqa: BLE001 - surfaced to the browser
                logger.exception(f'{name} failed')
                self._finish_job('error', f'{name} failed: {exc}')
            else:
                self._finish_job('done', f'{name} finished.')
            finally:
                sys.stderr = original_stderr

        self._worker = threading.Thread(target=runner, name=name, daemon=True)
        self._worker.start()

    def _finish_job(self, status: str, message: str) -> None:
        """Record the job outcome, append ``message`` to the log and notify."""
        with self.lock:
            self.log.end_progress()
            self.job.update(status=status, message=message, finished_at=time.time())
            self.status = message
            self.log.add_line(message)
            target = self.notify['target']
            summary = JobSummary(
                name=str(self.job.get('name') or 'Job'),
                status=status,
                message=message,
                duration_s=self.job['finished_at'] - self.job.get('started_at', 0),
                results=[dict(r) for r in self.results],
                url=self.notifier.config.public_url or self.public_url,
            )
            if target and status != 'canceled':
                # One notification per request: the address is kept in the
                # browser, so the next run asks again.
                self.notify = {'target': '', 'kind': ''}
        if target and status != 'canceled':
            self.notifier.send_in_background(target, summary, self._on_notified)

    def _on_notified(self, ok: bool, message: str) -> None:
        """Record a notification delivery result in the log and state."""
        with self.lock:
            self.notify_last = {
                'seq': self.notify_last['seq'] + 1,
                'ok': ok,
                'message': message,
            }
            self.log.add_line(message)

    def set_notification(self, target: str) -> dict[str, str]:
        """
        Choose where to send a message when the current job finishes.

        Args:
            target (str): Email address, webhook URL, or ``''`` to clear.

        Returns:
            dict[str, str]: ``{'target', 'kind'}`` as stored.

        Raises:
            ValueError: If the target is unusable (see
                :meth:`~rapidtools.gui.notify.Notifier.validate_target`).
        """
        target = (target or '').strip()
        kind = self.notifier.validate_target(target) if target else ''
        with self.lock:
            self.notify = {'target': target, 'kind': kind}
            if target:
                self.log.add_line(
                    f'Will notify {target} when the job finishes.'
                    if self.busy()
                    else f'Will notify {target} when the next job finishes.'
                )
            return dict(self.notify)

    def cancel_job(self) -> None:
        """Ask the running workflow to stop at the next safe point (if any)."""
        if self.busy():
            self.workflow.cancel()
            self.set_status('Canceling... the current batch or tile will finish first.')
            self.log.add_line('Cancellation requested by user.')

    # -------------------------------------------------------- serialization
    def to_json(self) -> dict[str, Any]:
        """
        Serialize the full GUI state for ``GET /api/state``.

        Returns:
            dict[str, Any]:
                ``output_dir``, ``raster`` and ``basemap`` preview metadata (or
                ``None``), ``raster_origin`` (``'local'`` or the provider of a
                downloaded basemap), ``detection_basemap`` (the provider a
                detection ran on), ``inventory`` (what a loaded folder holds),
                a ``collection`` summary, the ``job`` record, ``busy``,
                ``status``, ``results``, ``log_seq`` and the static ``options``
                the front end needs (sample datasets, model IDs, backends, data
                root, shared flag).
        """
        with self.lock:
            collection = None
            if self.collection is not None:
                keys: set[str] = set()
                for asset in self.collection:
                    keys.update(str(k) for k in asset.attributes)
                collection = {
                    'count': len(self.collection),
                    'source': self.collection_source,
                    'version': self.collection_version,
                    'attribute_keys': sorted(keys),
                    'output_attributes': list(self.output_attributes),
                    'output_version': self.output_version,
                }
            job = dict(self.job)
            assistant = dict(self.assistant)
            return {
                'output_dir': str(self.output_dir),
                'raster': self.previews['raster'].to_json()
                if 'raster' in self.previews
                else None,
                'basemap': self.previews['basemap'].to_json()
                if 'basemap' in self.previews
                else None,
                'collection': collection,
                'basemap_label': self.basemap_label,
                'raster_origin': self.raster_origin,
                'detection_basemap': (
                    self.detection_basemap[0] if self.detection_basemap else None
                ),
                'inventory': self.inventory,
                'job': job,
                'assistant': assistant,
                'notify': {
                    **self.notify,
                    'email_available': self.notifier.email_available,
                    'last': dict(self.notify_last),
                },
                'busy': self.busy(),
                'idle_s': round(time.time() - self.last_activity, 1),
                'status': self.status,
                'results': [{**r, 'size': _file_size(r['path'])} for r in self.results],
                'log_seq': self.log.seq,
                'options': {
                    'sample_rasters': list(SAMPLE_RASTERS),
                    'sample_prompts': {
                        k: {'label': v['label'], 'imagery': v['imagery']}
                        for k, v in SAMPLE_PROMPTS.items()
                    },
                    'gemini_model': DEFAULT_GEMINI_MODEL_ID,
                    'gemma_models': list(GEMMA4_MODEL_IDS),
                    'backends': MODEL_BACKENDS,
                    'model_defaults': MODEL_DEFAULTS,
                    'basemaps': BASEMAP_PROVIDERS,
                    'imagery_sources': IMAGERY_SOURCES,
                    'export_formats': EXPORT_FORMATS,
                    'street_classes': list(STREET_CLASS_EXAMPLES),
                    'assist_actions': list(ASSIST_ACTIONS),
                    'home': str(Path.home()),
                    'cwd': str(Path.cwd()),
                    'data_root': str(self.data_root) if self.data_root else None,
                    'shared': self.token_required,
                },
            }


# ====================================================================== API
class Api:
    """
    Implements each JSON endpoint against an :class:`AppState`.

    Every public method takes the decoded JSON body (``POST``) or the query
    dictionary (``GET``) and returns a JSON-serializable dict, raising
    :class:`ApiError` for expected failures. Long-running work is handed to
    :meth:`AppState.start_job` so the HTTP response returns immediately.

    Example:
        >>> from rapidtools.gui.server import Api, AppState
        >>>
        >>> api = Api(AppState('out'))
        >>> api.table({})
        {'rows': [], 'columns': []}
    """

    def __init__(self, state: AppState, data_root: str | Path | None = None) -> None:
        """
        Bind the API to a state object.

        Args:
            state (AppState): The shared server state.
            data_root (str | Path | None): If given, every user-supplied path must lie
                inside this directory. Defaults to ``None`` (unrestricted).
        """
        self.state = state
        self.data_root = Path(data_root).expanduser().resolve() if data_root else None

    def _user_path(self, raw: str | Path) -> Path:
        """
        Resolve a user-supplied path, enforcing ``data_root`` when set.

        Args:
            raw (str | Path): Path from the request (``~`` is expanded).

        Returns:
            Path: The path (resolved when ``data_root`` is enforced).

        Raises:
            ApiError: ``403 Forbidden`` if the path escapes ``data_root``.
        """
        path = Path(raw).expanduser()
        if self.data_root is None:
            return path
        resolved = path.resolve()
        if not self._is_servable(resolved):
            raise ApiError(
                f'Access is limited to {self.data_root} and {self.state.output_dir}.',
                HTTPStatus.FORBIDDEN,
            )
        return resolved

    def _is_servable(self, path: Path) -> bool:
        """
        Return whether a path may be read or written through the API.

        On a shared server (``data_root`` set) only paths under ``data_root``
        or under the current output directory are allowed. The output
        directory counts because the workflow writes its results, crops and
        basemaps there, and users must be able to browse them, reload a
        previous result and point the output directory back at it; in the
        container it is a separate mount (``/output``) from the data root
        (``/data``).

        Args:
            path (Path): A user-supplied path or one stored on an asset.

        Returns:
            bool: ``True`` when the path may be used.
        """
        if self.data_root is None:
            return True
        resolved = path.resolve()
        for root in (self.data_root, self.state.output_dir):
            if resolved == root or root in resolved.parents:
                return True
        return False

    # ---------------------------------------------------------------- jobs
    def _prepare_job(
        self,
        name: str,
        steps: list[dict[str, Any]],
        secrets: dict[str, str] | None = None,
    ) -> Job:
        """
        Describe a piece of work as a rapidtools job and validate it.

        Everything the package needs is in the returned job: the GUI passes
        no Python objects to it. Credentials are the one exception to "in
        the job file": the steps refer to them as ``{"$secret": name}`` and
        the values travel in a separate, private secrets file.

        Args:
            name (str): Job name shown in the GUI (e.g. ``'Detection'``).
            steps (list[dict[str, Any]]): Step documents, see
                :mod:`rapidtools.jobs`.
            secrets (dict[str, str] | None): Values of the secrets the steps
                refer to.

        Returns:
            Job: The validated job, not yet written to disk.

        Raises:
            ApiError: ``400`` if a step is invalid.
        """
        from rapidtools import __version__

        job = new_job(
            steps,
            output_dir=self.state.output_dir,
            name=name,
            created_by={'client': GUI_CLIENT, 'version': __version__},
        )
        try:
            JobRunner(workflow=self.state.workflow).validate(job, secrets)
        except JobError as exc:
            raise ApiError(str(exc)) from exc
        return job

    def _start_job(
        self,
        job: Job,
        secrets: dict[str, str] | None = None,
        on_failure: Callable[[BaseException], None] | None = None,
    ) -> Path:
        """
        Write the job file and run it on the background thread.

        The file goes to ``<output_dir>/jobs/<job id>.json``; rapidtools
        keeps ``<job id>.result.json`` next to it up to date while the job
        runs. Both paths are reported under ``job`` in ``GET /api/state``.

        Args:
            job (Job): A job from :meth:`_prepare_job`.
            secrets (dict[str, str] | None): Values of its secrets. They are
                written to a private temporary file that is deleted when
                the job ends.
            on_failure (Callable[[BaseException], None] | None): Called with
                the exception when the job fails or is canceled.

        Returns:
            Path: The job file.

        Raises:
            ApiError: ``409 Conflict`` if a job is already running.
        """
        state = self.state
        if state.busy():
            raise ApiError(
                f'A job is already running ({state.job["name"]}).',
                HTTPStatus.CONFLICT,
            )
        job_file = job.save(state.output_dir / JOBS_DIRNAME / f'{job.id}.json')
        secrets_file = _write_secrets(secrets)

        def target() -> None:
            """Run the job file and surface its outcome as an exception."""
            try:
                result = JobRunner(workflow=state.workflow).run(
                    job_file, secrets=secrets_file, on_step=self._publish_step
                )
            finally:
                _discard_secrets(secrets_file)
            if result.exception is not None and on_failure is not None:
                on_failure(result.exception)
            result.raise_for_status()

        try:
            state.start_job(
                job.name,
                target,
                details={'file': str(job_file), 'result_file': str(job.result_path)},
            )
        except ApiError:  # lost a race with another request
            _discard_secrets(secrets_file)
            job_file.unlink(missing_ok=True)
            raise
        return job_file

    def _submit(
        self,
        name: str,
        steps: list[dict[str, Any]],
        secrets: dict[str, str] | None = None,
    ) -> Path:
        """Validate a job, write its file and start it; see :meth:`_start_job`."""
        return self._start_job(self._prepare_job(name, steps, secrets), secrets)

    def _publish_step(self, step: StepResult) -> None:
        """
        Show the outcome of a finished job step in the GUI.

        Called by the job runner after every step, so the results of
        detection are on screen while inference is still running.

        Args:
            step (StepResult): The step that just ended (in any status).
        """
        publish = {
            'imagery.basemap': self._publish_raster,
            'data.download': self._publish_raster,
            'detect.aerial': self._publish_detection,
            'detect.street': self._publish_street,
            'analyze.vlm': self._publish_inference,
            'prompt.assist': self._publish_assistant,
        }.get(step.type)
        if publish is not None:
            publish(step)

    # ----------------------------------------------------------- imagery
    def load_local_raster(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        ``POST /api/imagery/local``: load imagery from this computer.

        A file is loaded as the orthomosaic. A folder is looked through for
        every kind of imagery the interface can use (see
        :func:`~rapidtools.gui.inventory.scan_imagery_folder`): its largest
        orthomosaic becomes the active one and its drone photos become
        available as imagery for analysis. ``GET /api/state`` then lists what
        was found under ``inventory``.

        Args:
            body (dict[str, Any]): Must contain ``path``, a raster or a folder.

        Returns:
            dict[str, Any]: ``{'ok': True}`` once the job is queued.

        Raises:
            ApiError: If ``path`` is missing, outside ``data_root`` or does
                not exist.
        """
        path = self._user_path(_require_path(body, 'path'))
        if path.is_dir():
            self.state.start_job('Load imagery', lambda: self._load_folder(path))
            return {'ok': True}
        if not path.is_file():
            raise ApiError(f'Not found: {path}', HTTPStatus.NOT_FOUND)
        # Switching between the orthomosaics of a loaded folder keeps the
        # folder; any other file starts a new data set.
        with self.state.lock:
            inventory = self.state.inventory
        known = {o['path'] for o in (inventory or {}).get('orthomosaics', [])}
        keep = str(path.resolve()) in known
        self.state.start_job(
            'Load imagery', lambda: self._load_raster(path, keep_inventory=keep)
        )
        return {'ok': True}

    def _load_folder(self, folder: Path) -> None:
        """Sort the imagery in ``folder`` and make it the working data set."""
        from rapidtools.gui.inventory import scan_imagery_folder

        state = self.state
        state.set_status(f'Looking through {folder.name}...')
        found = scan_imagery_folder(folder)
        orthomosaics, drone = found['orthomosaics'], found['drone']
        if not orthomosaics and drone is None:
            raise ValueError(
                f'No orthomosaic (GeoTIFF) or drone photos were found in {folder}.'
            )
        parts = []
        if orthomosaics:
            parts.append(
                f'{len(orthomosaics)} orthomosaic{"s" if len(orthomosaics) > 1 else ""}'
            )
        if drone is not None:
            kind = 'oblique' if drone['oblique'] else 'nadir'
            parts.append(f'{drone["count"]:,} {kind} drone photos')
        if found['other']:
            parts.append(f'{found["other"]:,} other photos (not used)')
        state.log.add_line(f'Found in {folder.name}: {", ".join(parts)}.')
        if orthomosaics:
            self._load_raster(Path(orthomosaics[0]['path']))
        else:
            # Drone photos alone: there is no image to show or detect in yet.
            with state.lock:
                state.previews.clear()
                state.tilers.clear()
                state.raster_path = None
                state.raster_origin = ''
                state.detection_basemap = None
                state.collection = None
                state.collection_path = None
                state.collection_source = ''
                state.collection_version += 1
                state.results.clear()
                state.basemap_label = ''
        with state.lock:
            state.inventory = found

    def download_sample_raster(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        ``POST /api/imagery/sample``: download a sample dataset and preview it.

        Runs a ``data.download`` job.

        Args:
            body (dict[str, Any]): Must contain ``name``, one of
                :data:`SAMPLE_RASTERS`.

        Returns:
            dict[str, Any]: ``{'ok': True}`` once the download job is queued.

        Raises:
            ApiError: If ``name`` is not a known sample dataset.
        """
        name = str(body.get('name', '')).strip()
        if name not in SAMPLE_RASTERS:
            raise ApiError(f'Unknown sample dataset: {name!r}')
        step = {'id': 'download', 'type': 'data.download', 'params': {'dataset': name}}
        self._submit(f'Download {name}', [step])
        return {'ok': True}

    def download_region_imagery(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        ``POST /api/imagery/region``: stitch a satellite basemap and preview it.

        Runs an ``imagery.basemap`` job.

        Args:
            body (dict[str, Any]): ``provider`` (``'bing'`` or ``'google'``),
                ``zoom`` and either ``min_lon``/``min_lat``/``max_lon``/
                ``max_lat`` or ``geojson`` (a file whose extent is used).

        Returns:
            dict[str, Any]: ``{'ok': True}`` once the download job is queued.

        Raises:
            ApiError: If the region or provider is invalid or the GeoJSON is
                outside ``data_root``.
        """
        geojson = str(body.get('geojson', '') or '').strip()
        provider = str(body.get('provider') or 'bing').strip().lower()
        inputs: dict[str, Any] = {}
        try:
            params = {'provider': provider, 'zoom': int(body.get('zoom') or 19)}
            if geojson:
                inputs['region'] = {'geojson': str(self._user_path(geojson))}
            else:
                keys = ('min_lon', 'min_lat', 'max_lon', 'max_lat')
                bounds = [_optional_float(body.get(k)) for k in keys]
                if all(b is not None for b in bounds):
                    inputs['region'] = {'bbox': bounds}
        except (TypeError, ValueError) as exc:
            raise ApiError(str(exc)) from exc
        step = {
            'id': 'basemap',
            'type': 'imagery.basemap',
            'inputs': inputs,
            'params': params,
        }
        label = BASEMAP_PROVIDERS.get(provider, {}).get('label', provider)
        self._submit(f'Download {label} imagery', [step])
        return {'ok': True}

    def _publish_raster(self, step: StepResult) -> None:
        """Preview the raster a download step wrote and make it the active one."""
        path = step.outputs.get('raster') or step.outputs.get('file')
        if step.status == 'done' and path is not None:
            provider = getattr(step.settings, 'provider', None)
            # A basemap is downloaded for the folder at hand (over a flight,
            # say); a sample is a data set of its own.
            self._load_raster(
                path,
                origin=str(provider or 'local'),
                keep_inventory=provider is not None,
            )

    def _load_raster(
        self, path: Path, origin: str = 'local', keep_inventory: bool = False
    ) -> None:
        """
        Render ``path`` and make it the active raster (clears old results).

        ``origin`` is ``'local'`` for imagery of the user's and the provider
        for a downloaded basemap. ``keep_inventory`` leaves the folder loaded
        earlier in place, with its drone photos: a basemap downloaded over
        the flight, or another orthomosaic of the folder, belongs with it.
        """
        state = self.state
        state.set_status(f'Rendering preview of {path.name}...')
        preview = render_preview(path)
        with state.lock:
            state.raster_path = preview.path
            state.raster_origin = origin
            state.detection_basemap = None
            if not keep_inventory:
                state.inventory = None
            state.previews.pop('basemap', None)
            state.tilers.pop('basemap', None)
            state.set_preview('raster', preview)
            state.collection = None
            state.collection_path = None
            state.collection_source = ''
            state.collection_version += 1
            state.results.clear()
            state.basemap_label = ''
        state.set_status(f'Loaded {path.name} ({preview.width}x{preview.height} px).')

    # ------------------------------------------------------------ assets
    def load_assets(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        ``POST /api/assets/load``: load an existing GeoJSON asset file.

        Args:
            body (dict[str, Any]): Must contain ``path`` to a GeoJSON file.

        Returns:
            dict[str, Any]: ``{'ok': True, 'count': <number of assets>}``.

        Raises:
            ApiError: If the file is missing, unreadable as GeoJSON, or empty.
        """
        path = self._user_path(_require_path(body, 'path'))
        if not path.is_file():
            raise ApiError(f'File not found: {path}', HTTPStatus.NOT_FOUND)
        try:
            collection = PhysicalAssetCollection.from_geojson(path)
        except Exception as exc:  # noqa: BLE001
            raise ApiError(f'Could not read GeoJSON: {exc}') from exc
        if len(collection) == 0:
            raise ApiError('The GeoJSON file contains no features.')
        self.state.set_collection(collection, f'loaded from {path.name}', path=path)
        self.state.add_result('Loaded assets', path)
        self.state.set_status(f'Loaded {len(collection)} assets from {path.name}.')
        return {'ok': True, 'count': len(collection)}

    def detect(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        ``POST /api/detect``: start SAM 3 asset detection in the background.

        Runs a ``detect.aerial`` job.

        Args:
            body (dict[str, Any]): Detection options, see
                :meth:`_detection_step`.

        Returns:
            dict[str, Any]: ``{'ok': True}`` once the job is queued.

        Raises:
            ApiError: If no raster is loaded, the options are invalid, or a job
                is already running.
        """
        self._submit('Detection', [self._detection_step(body)])
        return {'ok': True}

    def infer(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        ``POST /api/infer``: run VLM inference on the current collection.

        Runs an ``analyze.vlm`` job that reads the assets from the file the
        current collection was written to (or loaded from).

        Args:
            body (dict[str, Any]): Inference options, see
                :meth:`_inference_step`.

        Returns:
            dict[str, Any]: ``{'ok': True}`` once the job is queued.

        Raises:
            ApiError: If no assets are loaded, the options are invalid, or a job
                is already running.
        """
        with self.state.lock:
            collection = self.state.collection
        if collection is None or len(collection) == 0:
            raise ApiError('Detect assets or load an asset file first.')
        step, secrets = self._inference_step(body)
        step['inputs']['assets'] = self._assets_file()
        self._submit('Inference', [step], secrets)
        return {'ok': True}

    def discover_street(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        ``POST /api/street/discover``: find objects along a Mapillary survey.

        Runs a ``detect.street`` job.

        Args:
            body (dict[str, Any]): Options, see :meth:`_street_step`.

        Returns:
            dict[str, Any]: ``{'ok': True}`` once the job is queued.

        Raises:
            ApiError: If no raster is loaded, the options are invalid, or a job
                is already running.
        """
        step, secrets = self._street_step(body)
        self._submit('Street discovery', [step], secrets)
        return {'ok': True}

    def run_all(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        ``POST /api/run_all``: detection followed by inference as one job.

        The job has two steps; the inference step reads the ``assets``
        output of the detection step.

        Args:
            body (dict[str, Any]): ``{'detect': {...}, 'infer': {...}}`` with the
                options accepted by :meth:`detect` and :meth:`infer`, or
                ``{'mode': 'street', 'street': {...}, 'infer': {...}}`` to run
                :meth:`discover_street` first instead.

        Returns:
            dict[str, Any]: ``{'ok': True}`` once the job is queued.

        Raises:
            ApiError: If either option set is invalid or a job is running.
        """
        inference, secrets = self._inference_step(body.get('infer') or {})
        if body.get('mode') == 'street':
            first, street_secrets = self._street_step(body.get('street') or {})
            secrets.update(street_secrets)
            name = 'Street discovery + inference'
        else:
            first = self._detection_step(body.get('detect') or {})
            name = 'Detection + inference'
        inference['inputs']['assets'] = {'step': first['id'], 'output': 'assets'}
        self._submit(name, [first, inference], secrets)
        return {'ok': True}

    def _publish_street(self, step: StepResult) -> None:
        """Show the objects a ``detect.street`` step found."""
        if step.status != 'done':
            return
        state = self.state
        result = step.objects['result']
        with state.lock:
            state.results = [r for r in state.results if r['label'] != 'Loaded assets']
        state.set_collection(
            result.collection, 'street survey', path=result.geojson_path
        )
        state.add_result('Street objects', result.geojson_path)

    def _publish_detection(self, step: StepResult) -> None:
        """Show the assets a ``detect.aerial`` step found and its basemap."""
        if step.status != 'done':
            return
        state = self.state
        result = step.objects['result']
        settings = step.settings
        with state.lock:
            # A fresh detection supersedes any previously loaded asset file.
            state.results = [r for r in state.results if r['label'] != 'Loaded assets']
        state.set_collection(
            result.collection, 'detected', path=result.combined_geojson
        )
        for name, path in result.per_asset_geojson.items():
            state.add_result(f'{name} footprints', path)
        state.add_result('All detected assets', result.combined_geojson)
        if result.detection_raster != settings.raster_path.resolve():
            provider = result.basemap or settings.basemap
            label = BASEMAP_PROVIDERS.get(provider, {}).get('label', 'Basemap')
            state.set_status(f'Rendering preview of the {label} basemap...')
            state.set_preview('basemap', render_preview(result.detection_raster))
            with state.lock:
                state.basemap_label = f'{label} basemap'
                state.detection_basemap = (provider, Path(result.detection_raster))
            state.add_result(f'{label} basemap', result.detection_raster)

    def _publish_inference(self, step: StepResult) -> None:
        """
        Show the result of an ``analyze.vlm`` step.

        A canceled step keeps what was analyzed before the user pressed
        cancel: attributes are written in place, so the collection the step
        was working on is shown as partially analyzed.
        """
        state = self.state
        if step.status == 'canceled':
            collection = step.objects.get('assets')
            if collection is not None:
                # The file the collection came from is still the complete
                # input, so the next run starts from it.
                with state.lock:
                    source_file = state.collection_path
                state.set_collection(collection, 'partially analyzed', path=source_file)
            state.add_result(
                'Partial inference results', step.outputs.get('partial_assets')
            )
        elif step.status == 'done':
            result = step.objects['result']
            state.set_collection(
                result.collection,
                'analyzed',
                path=result.geojson_path,
                output_attributes=list(getattr(result, 'output_attributes', [])),
            )
            state.add_result('Inference results', result.geojson_path)

    def _assets_file(self) -> str:
        """
        Return the GeoJSON file that holds the current collection.

        That is the file detection or inference wrote, or the one the user
        loaded. A collection that has no file (or whose file is gone) is
        written to ``<output_dir>/jobs/inputs`` first, so that a job always
        reads its assets from disk.
        """
        state = self.state
        with state.lock:
            collection = state.collection
            path = state.collection_path
            version = state.collection_version
        if path is not None and Path(path).is_file():
            return str(path)
        if collection is None:
            raise ApiError('Detect assets or load an asset file first.')
        snapshot = (
            state.output_dir / JOBS_DIRNAME / 'inputs' / f'assets_v{version}.geojson'
        )
        snapshot.parent.mkdir(parents=True, exist_ok=True)
        collection.to_geojson(snapshot)
        with state.lock:
            if state.collection_version == version:
                state.collection_path = snapshot
        return str(snapshot)

    def _raster_path(self) -> Path:
        """
        Return the active raster path.

        Raises:
            ApiError: If no raster has been loaded yet.
        """
        with self.state.lock:
            raster = self.state.raster_path
        if raster is None:
            raise ApiError('Load an aerial image first (step 1).')
        return raster

    def _detection_step(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        Turn a detection request body into a ``detect.aerial`` step.

        Args:
            body (dict[str, Any]): ``assets`` (comma/newline separated string,
                required), ``asset_size_m``, ``basemap`` (``'bing'``,
                ``'google'`` or ``'recon'``; the older ``source`` key is
                accepted), ``threshold``, ``mask_threshold``, ``regularize``
                and ``merge_overlaps``.

        Returns:
            dict[str, Any]: The step document.

        Raises:
            ApiError: If no assets are given, no raster is loaded, or a value
                cannot be coerced.
        """
        assets = parse_asset_list(str(body.get('assets', '')))
        if not assets:
            raise ApiError('Enter at least one asset to detect (e.g. "building").')
        raster = self._raster_path()
        basemap = str(body.get('basemap') or body.get('source') or 'bing')
        try:
            params = {
                'assets': assets,
                'asset_size_m': float(body.get('asset_size_m', 50.0)),
                'basemap': basemap.strip().lower(),
                'threshold': float(body.get('threshold', 0.5)),
                'mask_threshold': float(body.get('mask_threshold', 0.4)),
                'regularize': bool(body.get('regularize', True)),
                'merge_overlaps': bool(body.get('merge_overlaps', True)),
            }
        except (TypeError, ValueError) as exc:
            raise ApiError(str(exc)) from exc
        return {
            'id': 'detect',
            'type': 'detect.aerial',
            'inputs': {'raster': str(raster)},
            'params': params,
        }

    def _street_step(
        self, body: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """
        Turn a street-discovery request body into a ``detect.street`` step.

        Args:
            body (dict[str, Any]): ``classes`` (comma separated, required),
                ``mapillary_token`` (the RAPID token is used when it is left
                out), ``start_date``, ``end_date``,
                ``rapid_only``, ``detection_source``, ``frame_spacing_m``,
                ``min_observations``, ``cluster_radius_m``,
                ``camera_height_m`` and ``max_range_m``. The survey area is
                the extent of the loaded raster unless ``min_lon``,
                ``min_lat``, ``max_lon`` and ``max_lat`` give a box (picked
                on the map), in which case no raster is needed.

        Returns:
            tuple[dict[str, Any], dict[str, str]]: The step document and the
            secrets it refers to.

        Raises:
            ApiError: If neither a raster nor a box defines the area, or a
                value is invalid.
        """
        region = _optional_bbox(body)
        with self.state.lock:
            raster = self.state.raster_path
        if region is None and raster is None:
            raise ApiError(
                'Load an aerial image first (step 1), or pick an area on the map.'
            )
        classes = parse_asset_list(str(body.get('classes', '')))
        if not classes:
            raise ApiError('Enter at least one object class (e.g. "vehicles").')
        inputs: dict[str, Any] = {}
        if region is not None:
            inputs['region'] = {'bbox': list(region.bounds)}
        if raster is not None:
            inputs['raster'] = str(raster)
        secrets: dict[str, str] = {}
        try:
            params: dict[str, Any] = {
                'classes': classes,
                'start_date': str(body.get('start_date', '') or ''),
                'end_date': str(body.get('end_date', '') or ''),
                'filter_rapid_only': bool(body.get('rapid_only', True)),
                'detection_source': str(body.get('detection_source') or 'auto'),
                'frame_spacing_m': float(body.get('frame_spacing_m', 3.0)),
                'min_observations': int(body.get('min_observations', 2)),
                'cluster_radius_m': float(body.get('cluster_radius_m', 4.0)),
                'camera_height_m': float(body.get('camera_height_m', 2.4)),
                'max_range_m': float(body.get('max_range_m', 60.0)),
            }
        except (TypeError, ValueError) as exc:
            raise ApiError(str(exc)) from exc
        _add_secret(
            params,
            secrets,
            'access_token',
            'street_mapillary_token',
            self._mapillary_token(body.get('mapillary_token')),
        )
        step = {
            'id': 'discover',
            'type': 'detect.street',
            'inputs': inputs,
            'params': params,
        }
        return step, secrets

    def _inference_step(
        self, body: dict[str, Any]
    ) -> tuple[dict[str, Any], dict[str, str]]:
        """
        Turn an inference request body into an ``analyze.vlm`` step.

        The caller adds the ``assets`` input: a GeoJSON file, or a reference
        to the detection step of the same job.

        Args:
            body (dict[str, Any]): ``backend`` (a :data:`MODEL_BACKENDS` key),
                ``prompt``, ``api_key``, ``model_id``, ``max_workers``,
                ``batch_size``, ``load_in_4bit``, ``temperature``,
                ``max_tokens``, ``json_mode``, ``overlay_outline`` and the
                optional ``outline_shape``, ``outline_buffer``,
                ``outline_width`` and ``outline_color`` (blank values fall
                back to the extractor defaults); ``imagery`` (one
                :data:`IMAGERY_SOURCES` key or a list of them), with
                ``basemap_provider``, ``drone_max_views``,
                ``drone_max_crop_px``, ``min_footprint_coverage``,
                ``pad_edges``, ``street_search_radius_m``,
                ``street_max_images``, ``street_crop_top``,
                ``street_crop_bottom``, ``mapillary_token``,
                ``mapillary_start_date``, ``mapillary_end_date``,
                ``mapillary_rapid_only``, ``mapillary_max_images``,
                ``object_image_size`` and ``object_crop_buffer``.

        Returns:
            tuple[dict[str, Any], dict[str, str]]: The step document and the
            secrets it refers to.

        Raises:
            ApiError: If the backend is unknown or a value cannot be coerced.
        """
        backend = str(body.get('backend', 'gemini'))
        spec = MODEL_BACKENDS.get(backend)
        if spec is None:
            raise ApiError(f'Unknown inference backend: {backend!r}')
        with self.state.lock:
            raster = self.state.raster_path
            origin = self.state.raster_origin
            detection_basemap = self.state.detection_basemap
            inventory = self.state.inventory
        chosen = body.get('imagery') or 'aerial'
        if isinstance(chosen, str):
            imagery: str | list[str] = chosen.strip().lower()
        elif isinstance(chosen, list) and chosen:
            imagery = [str(v).strip().lower() for v in chosen]
            if len(imagery) == 1:
                imagery = imagery[0]
        else:
            raise ApiError('imagery must be a source or a list of sources.')
        sources = [imagery] if isinstance(imagery, str) else imagery
        secrets: dict[str, str] = {}
        try:
            params: dict[str, Any] = {
                'prompt': str(body.get('prompt', '')),
                'backend': backend,
                'model_id': str(body.get('model_id') or spec['default_model']).strip(),
                'max_workers': int(body.get('max_workers', 5)),
                'batch_size': int(body.get('batch_size', 4)),
                'temperature': float(body.get('temperature', 0.4)),
                'max_tokens': (
                    int(body['max_tokens'])
                    if body.get('max_tokens') not in (None, '')
                    else None
                ),
                'json_mode': bool(body.get('json_mode', False)),
                'load_in_4bit': bool(body.get('load_in_4bit', True)),
                'fallback_model_id': str(body.get('fallback_model_id') or '').strip(),
                'fallback_min_confidence': body.get('fallback_min_confidence') or None,
                'overlay_asset_outline': bool(body.get('overlay_outline', True)),
                'outline_shape': str(body.get('outline_shape') or 'geometry'),
                'outline_buffer': body.get('outline_buffer') or 0,
                'outline_width': body.get('outline_width') or 6,
                'outline_color': str(body.get('outline_color') or 'red'),
                'imagery': imagery,
                'min_footprint_coverage': _optional_float(
                    body.get('min_footprint_coverage')
                ),
                'pad_edges': bool(body['pad_edges']) if 'pad_edges' in body else None,
                'street_search_radius_m': float(body.get('street_search_radius_m', 50)),
                'street_max_images': int(body.get('street_max_images', 1)),
                'street_vertical_crop': [
                    float(body.get('street_crop_top', 0.0) or 0.0),
                    float(body.get('street_crop_bottom', 1.0) or 1.0),
                ],
                'mapillary_start_date': str(body.get('mapillary_start_date', '') or ''),
                'mapillary_end_date': str(body.get('mapillary_end_date', '') or ''),
                'mapillary_rapid_only': bool(body.get('mapillary_rapid_only', True)),
                'mapillary_max_images': int(body.get('mapillary_max_images', 4)),
                'object_image_size': str(body.get('object_image_size') or '2048'),
                'object_crop_buffer': body.get('object_crop_buffer') or '25%',
                'drone_max_views': (
                    int(body['drone_max_views'])
                    if body.get('drone_max_views') not in (None, '')
                    else None
                ),
                'drone_max_crop_px': (
                    int(body['drone_max_crop_px'])
                    if body.get('drone_max_crop_px') not in (None, '')
                    else None
                ),
                'basemap_provider': str(body.get('basemap_provider') or 'bing')
                .strip()
                .lower(),
            }
        except (TypeError, ValueError) as exc:
            raise ApiError(str(exc)) from exc
        _add_secret(params, secrets, 'api_key', 'api_key', body.get('api_key'))
        if any(IMAGERY_SOURCES.get(key, {}).get('needs_token') for key in sources):
            _add_secret(
                params,
                secrets,
                'mapillary_token',
                'mapillary_token',
                self._mapillary_token(body.get('mapillary_token')),
            )
        inputs: dict[str, Any] = {}
        if raster is not None:
            inputs['raster'] = str(raster)
        if 'drone' in sources and inventory and inventory.get('drone'):
            inputs['drone_images'] = inventory['drone']['folder']
        if 'basemap' in sources:
            # A basemap of the same provider that is already on disk (the
            # loaded image, or the one detection ran on) is cropped as it is.
            provider = params['basemap_provider']
            if raster is not None and origin == provider:
                inputs['basemap_raster'] = str(raster)
            elif detection_basemap and detection_basemap[0] == provider:
                inputs['basemap_raster'] = str(detection_basemap[1])
        step = {
            'id': 'analyze',
            'type': 'analyze.vlm',
            'inputs': inputs,
            'params': params,
        }
        return step, secrets

    # ---------------------------------------------------------- utilities
    def set_output_dir(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        ``POST /api/output_dir``: change where results are written.

        Args:
            body (dict[str, Any]): Must contain ``path``; it may not exist yet.

        Returns:
            dict[str, Any]: ``{'ok': True, 'output_dir': <path>}``.

        Raises:
            ApiError: If ``path`` exists but is not a directory, or is outside
                ``data_root``.
        """
        path = self._user_path(_require_path(body, 'path'))
        if path.exists() and not path.is_dir():
            raise ApiError(f'Not a directory: {path}')
        with self.state.lock:
            self.state.output_dir = path
        return {'ok': True, 'output_dir': str(path)}

    def sample_prompt(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        ``POST /api/prompt/sample``: fetch a sample prompt from the registry.

        Args:
            body (dict[str, Any]): Optional ``name``, a :data:`SAMPLE_PROMPTS`
                key (default ``'aerial_chs'``).

        Returns:
            dict[str, Any]: ``{'name': <key>, 'text': <prompt text>}``.

        Raises:
            ApiError: If ``name`` is not a known sample prompt.
        """
        name = str(body.get('name') or 'aerial_chs').strip()
        entry = SAMPLE_PROMPTS.get(name)
        if entry is None:
            raise ApiError(f'Unknown sample prompt: {name!r}')
        text = self._download_text(entry['dataset'])
        return {'name': name, 'text': text}

    def set_notification(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        ``POST /api/notify``: send a message when the current job finishes.

        Args:
            body (dict[str, Any]): ``target``, an email address or a webhook
                URL; empty clears the request.

        Returns:
            dict[str, Any]: ``{'target', 'kind'}`` as stored.

        Raises:
            ApiError: If the target is not deliverable.
        """
        try:
            return self.state.set_notification(str(body.get('target', '') or ''))
        except ValueError as exc:
            raise ApiError(str(exc)) from exc

    def basemap_tile(self, provider: str, z: int, x: int, y: int) -> bytes:
        """
        ``GET /api/basemap_tile/<provider>/<z>/<x>/<y>.jpg``: a satellite tile.

        Tiles are fetched server-side (so the browser needs no cross-origin
        access to Bing or Google) and kept in a bounded cache. A tile that
        ``POST /api/basemap_prefetch`` is already downloading is waited for
        instead of being fetched twice.

        Args:
            provider (str): ``'bing'`` or ``'google'``.
            z (int): Zoom level.
            x (int): Tile column.
            y (int): Tile row.

        Returns:
            bytes: Image data.

        Raises:
            ApiError: ``400`` for a bad address, ``404`` when the tile could
                not be fetched.
        """
        try:
            data = self._basemap_tile_future((provider, z, x, y)).result()
        except ValueError as exc:
            raise ApiError(str(exc)) from exc
        if data is None:
            raise ApiError('Tile unavailable.', HTTPStatus.NOT_FOUND)
        return data

    def _basemap_tile_future(
        self, key: tuple[str, int, int, int]
    ) -> Future[bytes | None]:
        """
        Return the download of a basemap tile, starting it if nobody has.

        A cached tile comes back as a finished future. A tile that is already
        being downloaded returns the same future to every caller, so the
        browser's request for a tile joins the download a prefetch started.

        Args:
            key (tuple[str, int, int, int]): ``(provider, z, x, y)``.

        Returns:
            Future[bytes | None]: Resolves to the image data, or ``None`` when
            the tile could not be fetched; raises ``ValueError`` from
            ``result()`` for a bad address.
        """
        state = self.state
        with state.tile_lock:
            data = state.tile_cache.get(key)
            if data is not None:
                state.tile_cache.move_to_end(key)
                done: Future[bytes | None] = Future()
                done.set_result(data)
                return done
            future = state.tile_pending.get(key)
            if future is None:
                future = state.tile_pool.submit(self._download_basemap_tile, key)
                state.tile_pending[key] = future
            return future

    def _download_basemap_tile(self, key: tuple[str, int, int, int]) -> bytes | None:
        """Fetch one tile on a download thread and put it in the cache."""
        state = self.state
        data = None
        try:
            data = _fetch_basemap_tile(*key)
        finally:
            with state.tile_lock:
                state.tile_pending.pop(key, None)
                if data is not None:
                    state.tile_cache[key] = data
                    while len(state.tile_cache) > TILE_CACHE_SIZE:
                        state.tile_cache.popitem(last=False)
        return data

    def prefetch_basemap_tiles(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        ``POST /api/basemap_prefetch``: start downloading the tiles of a view.

        The map sends the tiles it is about to ask for, most wanted first.
        They are downloaded side by side (:data:`TILE_FETCH_WORKERS` at a
        time) while the browser, which opens only a few connections, collects
        them through ``GET /api/basemap_tile``. Tiles that are cached, already
        on their way or off the grid are skipped.

        Args:
            body (dict[str, Any]): ``provider``, ``z`` and ``tiles``, a list of
                ``[x, y]`` pairs (at most :data:`MAX_TILE_PREFETCH` are used).

        Returns:
            dict[str, Any]: ``{'queued': n}``, the number of tiles accepted.

        Raises:
            ApiError: For an unknown provider or a malformed request.
        """
        provider = str(body.get('provider', ''))
        if provider not in BASEMAP_PROVIDERS:
            raise ApiError(f'Unknown basemap provider {provider!r}.')
        tiles = body.get('tiles')
        if not isinstance(tiles, list):
            raise ApiError('Expected z and a list of [x, y] tiles.')
        try:
            z = int(body.get('z', -1))
            pairs = [(int(t[0]), int(t[1])) for t in tiles[:MAX_TILE_PREFETCH]]
        except (TypeError, ValueError, IndexError, KeyError) as exc:
            raise ApiError('Expected z and a list of [x, y] tiles.') from exc
        if not 0 <= z <= BASEMAP_PROVIDERS[provider]['max_zoom']:
            raise ApiError('Zoom level is outside the grid.')
        queued = 0
        for x, y in pairs:
            if 0 <= x < 2**z and 0 <= y < 2**z:
                self._basemap_tile_future((provider, z, x, y))
                queued += 1
        return {'queued': queued}

    def street_coverage(self, query: dict[str, Any]) -> dict[str, Any]:
        """
        ``GET /api/street/coverage``: where a Mapillary survey has images.

        Lists the images in the box from Mapillary's coverage tiles (no
        per-image requests) so the map picker can show where a street-level
        survey went before an area is chosen.

        Args:
            query (dict[str, Any]): ``min_lon``, ``min_lat``, ``max_lon``,
                ``max_lat``; optional ``token`` (the RAPID token is used when
                empty), ``rapid_only`` (default ``1``), ``start_date`` and
                ``end_date``.

        Returns:
            dict[str, Any]: ``count`` of images, ``points`` as
                ``[[lon, lat], ...]`` (thinned to at most
                :data:`MAX_COVERAGE_POINTS`), ``sequences``, ``first`` and
                ``last`` capture dates and ``truncated``.

        Raises:
            ApiError: If the box is invalid or spans too many tiles.
        """
        from rapidtools.data_sources import TileUtils

        bbox = _optional_bbox(query)
        if bbox is None:
            raise ApiError('Give min_lon, min_lat, max_lon and max_lat.')
        n_tiles = len(TileUtils.bbox_to_mapbox_tiles(bbox, zoom=14))
        if n_tiles > MAX_COVERAGE_TILES:
            raise ApiError(
                f'Zoom in to look up survey coverage: the view spans {n_tiles} '
                f'tiles, at most {MAX_COVERAGE_TILES} are searched at once.'
            )
        client = self._mapillary_client(str(query.get('token', '') or ''))
        rapid_only = str(query.get('rapid_only', '1')).lower() not in ('0', 'false', '')
        images = client.fetch_images_in_bbox(
            bbox,
            start_date=str(query.get('start_date', '') or ''),
            end_date=str(query.get('end_date', '') or ''),
            filter_rapid_only=rapid_only,
        )
        min_lon, min_lat, max_lon, max_lat = bbox.bounds
        points: list[list[float]] = []
        sequences: set[str] = set()
        dates: list[str] = []
        for image in images:
            props = image.properties
            lon, lat = props.get('longitude'), props.get('latitude')
            if lon is None or lat is None:
                continue
            if not (min_lon <= lon <= max_lon and min_lat <= lat <= max_lat):
                continue
            points.append([round(float(lon), 6), round(float(lat), 6)])
            if props.get('sequence'):
                sequences.add(str(props['sequence']))
            if props.get('capture_date'):
                dates.append(str(props['capture_date']))
        total = len(points)
        stride = max(1, -(-total // MAX_COVERAGE_POINTS))
        return {
            'count': total,
            'points': points[::stride],
            'sequences': len(sequences),
            'first': min(dates) if dates else None,
            'last': max(dates) if dates else None,
            'truncated': stride > 1,
        }

    def _mapillary_token(self, given: Any = None) -> str:
        """
        The Mapillary token to use: ``given``, or the RAPID token when blank.

        The RAPID token is downloaded on first use and kept in memory. It is
        never sent to the page, written into the output folder or logged.

        Args:
            given (Any): A token of the caller's own, if any.

        Returns:
            str: The access token.

        Raises:
            ApiError: If the RAPID token is needed and cannot be downloaded.
        """
        given = str(given or '').strip()
        if given:
            return given
        state = self.state
        # The map asks for several survey tiles at once when it opens; the
        # lock makes the first request download the token and the others wait.
        with state.rapid_token_lock:
            if state.rapid_mapillary_token:
                return state.rapid_mapillary_token
            try:
                token = self._download_text(MAPILLARY_TOKEN_DATASET)
            except Exception as exc:  # noqa: BLE001 - surfaced to the browser
                raise ApiError(
                    f'The RAPID Mapillary token could not be downloaded ({exc}). '
                    'Check the internet connection and try again.'
                ) from exc
            if not token:
                raise ApiError('The RAPID Mapillary token file is empty.')
            state.rapid_mapillary_token = token
            return token

    def _mapillary_client(self, token: str):
        """A cached MapillaryClient for ``token`` (the RAPID token when empty)."""
        from rapidtools.data_sources import MapillaryClient

        token = self._mapillary_token(token)
        state = self.state
        with state.lock:
            client = state.mapillary_clients.get(token)
            if client is None:
                client = state.mapillary_clients[token] = MapillaryClient(
                    token, save_dir=state.output_dir / 'mapillary'
                )
        return client

    def street_sequences(
        self, z: int, x: int, y: int, query: dict[str, Any]
    ) -> dict[str, Any]:
        """
        ``GET /api/street/sequences/<z>/<x>/<y>``: survey routes in a tile.

        Decodes the ``sequence`` layer of Mapillary's coverage tile so the
        map can draw where street-level imagery exists at any zoom, from a
        whole state (zoom 6) to a block (zoom 14). Results are cached per
        tile and filter.

        Args:
            z (int): Tile zoom, 6 to 14.
            x (int): Tile column.
            y (int): Tile row.
            query (dict[str, Any]): Optional ``token``, ``rapid_only``
                (default ``1``), ``start_date`` and ``end_date``.

        Returns:
            dict[str, Any]: See
                :meth:`~rapidtools.data_sources.MapillaryClient.fetch_sequence_lines`.

        Raises:
            ApiError: ``400`` for a zoom outside 6 to 14.
        """
        if not 6 <= z <= 14:
            raise ApiError('Coverage tiles exist for zoom levels 6 to 14.')
        token = str(query.get('token', '') or '').strip()
        rapid_only = str(query.get('rapid_only', '1')).lower() not in ('0', 'false', '')
        start = str(query.get('start_date', '') or '')
        end = str(query.get('end_date', '') or '')
        key = (token, z, x, y, rapid_only, start, end)
        state = self.state
        with state.tile_lock:
            cached = state.sequence_cache.get(key)
            if cached is not None:
                state.sequence_cache.move_to_end(key)
                return cached
        client = self._mapillary_client(token)
        data = client.fetch_sequence_lines(
            z, x, y, filter_rapid_only=rapid_only, start_date=start, end_date=end
        )
        with state.tile_lock:
            state.sequence_cache[key] = data
            while len(state.sequence_cache) > SEQUENCE_CACHE_SIZE:
                state.sequence_cache.popitem(last=False)
        return data

    def street_overview(self, query: dict[str, Any]) -> dict[str, Any]:
        """
        ``GET /api/street/overview``: survey routes across the whole country.

        Reads the zoom-6 coverage tiles over :data:`OVERVIEW_BBOX` once (on a
        background thread, cached on disk for a week under
        ``~/.cache/rapidtools``) and returns the routes as longitude/latitude
        polylines, so the map can show where street-level imagery exists
        from its very first view.

        Args:
            query (dict[str, Any]): Optional ``rapid_only`` (default ``1``).

        Returns:
            dict[str, Any]: ``status`` (``'building'`` or ``'ready'``),
                ``done`` and ``total`` tile counts, ``zoom`` and, when ready,
                ``lines`` as flat ``[lon, lat, lon, lat, ...]`` lists. An
                index older than a week is served at once with
                ``stale=True`` while a fresh one is built underneath.
        """
        rapid_only = str(query.get('rapid_only', '1')).lower() not in ('0', 'false', '')
        state = self.state
        with state.lock:
            entry = state.overview.get(rapid_only)
            if entry is not None and entry.get('status') == 'error':
                entry = None  # retry a failed build on the next request
            if entry is None:
                entry = state.overview[rapid_only] = {
                    'status': 'building',
                    'done': 0,
                    'total': 0,
                    'lines': [],
                    'error': '',
                }
                threading.Thread(
                    target=self._build_overview,
                    args=(rapid_only,),
                    name='survey-overview',
                    daemon=True,
                ).start()
            out = {k: v for k, v in entry.items() if k != 'lines'}
            out['zoom'] = OVERVIEW_ZOOM
            if entry['status'] == 'ready':
                out['lines'] = entry['lines']
            return out

    def _build_overview(self, rapid_only: bool) -> None:
        """Fill the overview entry from the disk cache or the coverage tiles."""
        from concurrent.futures import ThreadPoolExecutor

        from rapidtools.data_sources import TileUtils

        state = self.state
        entry = state.overview[rapid_only]
        cache = (
            state.cache_dir / f'survey_overview_z{OVERVIEW_ZOOM}_{int(rapid_only)}.json'
        )
        stale_lines: list[list[float]] | None = None
        try:
            if cache.is_file():
                age_s = time.time() - cache.stat().st_mtime
                lines = json.loads(cache.read_text(encoding='utf-8'))
                with state.lock:
                    entry.update(status='ready', lines=lines, done=1, total=1)
                if age_s < OVERVIEW_MAX_AGE_S:
                    return
                # Older than a week: the map gets the old index right away
                # and the fresh one replaces it when the rebuild finishes.
                stale_lines = lines
                with state.lock:
                    entry['stale'] = True
                logger.info(
                    f'Survey overview cache is {int(age_s // 86400)} days old; '
                    'refreshing it in the background.'
                )
        except (OSError, ValueError) as exc:
            logger.debug(f'Survey overview cache unreadable: {exc}')
        try:
            client = self._mapillary_client('')
            tiles = _overview_tiles()
            with state.lock:
                entry['total'] = len(tiles)

            failures: list[str] = []

            def one(tile):
                x, y, z = tile
                data = client.fetch_sequence_lines(
                    z, x, y, filter_rapid_only=rapid_only
                )
                if not data.get('ok', True):
                    failures.append(f'{z}/{x}/{y}')
                out = []
                for line in data['lines']:
                    flat: list[float] = []
                    for i in range(0, len(line), 2):
                        lon, lat = TileUtils.mvt_to_wgs84(
                            line[i], line[i + 1], x, y, z, extent=data['extent']
                        )
                        flat.append(round(lon, 4))
                        flat.append(round(lat, 4))
                    out.append(flat)
                with state.lock:
                    entry['done'] += 1
                return out

            fetched_lines: list[list[float]] = []
            with ThreadPoolExecutor(max_workers=OVERVIEW_WORKERS) as pool:
                for result in pool.map(one, tiles):
                    fetched_lines.extend(result)
            if failures:
                raise RuntimeError(
                    f'{len(failures)} of {len(tiles)} coverage tiles could not be '
                    'read (is the internet connection up?); nothing was cached.'
                )
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_text(json.dumps(fetched_lines), encoding='utf-8')
            except OSError as exc:
                logger.debug(f'Could not cache the survey overview: {exc}')
            with state.lock:
                entry.update(status='ready', lines=fetched_lines, stale=False)
        except Exception as exc:  # noqa: BLE001 - reported through the state
            logger.warning(f'Survey overview failed: {exc}')
            with state.lock:
                if stale_lines is not None:
                    # Keep serving the old index rather than nothing.
                    entry.update(error=str(exc))
                else:
                    entry.update(status='error', error=str(exc))

    def street_routes(self, query: dict[str, Any]) -> dict[str, Any]:
        """
        ``GET /api/street/routes``: status of the RAPID route database.

        The database holds every RAPID survey route at zoom-13 detail, built
        once (on a background thread) from Mapillary's coverage tiles and
        kept gzipped as ``survey_routes_z13.json.gz`` under
        ``~/.cache/rapidtools``. It is static until
        :meth:`rebuild_routes` is called, so the file can be copied between
        machines or replaced by a published one. The first call starts the
        build when no file exists.

        Returns:
            dict[str, Any]: ``status`` (``'building'``, ``'ready'`` or
                ``'error'``), ``done`` / ``total`` tiles, ``n_routes``,
                ``built_at``, ``zoom``, ``bytes`` of the gzipped payload and
                ``url`` of the payload (``/api/street/routes.json``).
        """
        state = self.state
        with state.lock:
            if state.routes['status'] == 'error' and (
                time.time() - state.routes.get('failed_at', 0) > 60
            ):
                state.routes['status'] = 'idle'  # retry a failed build after a minute
            if state.routes['status'] == 'idle':
                state.routes.update(status='building', error='')
                threading.Thread(
                    target=self._build_routes, name='survey-routes', daemon=True
                ).start()
            out = dict(state.routes)
            out['zoom'] = ROUTES_ZOOM
            out['bytes'] = len(state.routes_gz) if state.routes_gz else 0
            out['url'] = '/api/street/routes.json'
            return out

    def rebuild_routes(self, _body: dict[str, Any]) -> dict[str, Any]:
        """
        ``POST /api/street/routes/rebuild``: fetch the route database afresh.

        Returns:
            dict[str, Any]: ``{'ok': True}``; poll :meth:`street_routes`.

        Raises:
            ApiError: ``409`` while a build is already running.
        """
        state = self.state
        with state.lock:
            if state.routes['status'] == 'building':
                raise ApiError(
                    'The route database is already being built.', HTTPStatus.CONFLICT
                )
            state.routes.update(status='building', done=0, total=0, error='')
            state.overview.pop(True, None)
        threading.Thread(
            target=self._build_routes, args=(True,), name='survey-routes', daemon=True
        ).start()
        return {'ok': True}

    def routes_payload(self) -> tuple[bytes, str] | None:
        """The gzipped route database and its ETag, or ``None`` until ready."""
        with self.state.lock:
            if self.state.routes['status'] != 'ready' or not self.state.routes_gz:
                return None
            return self.state.routes_gz, f'"{self.state.routes["built_at"]}"'

    def _build_routes(self, force: bool = False) -> None:
        """Load the route database from disk or build it from coverage tiles."""
        from concurrent.futures import ThreadPoolExecutor

        from rapidtools.data_sources import TileUtils

        state = self.state
        entry = state.routes
        cache = state.cache_dir / ROUTES_FILE
        if not force and cache.is_file():
            try:
                data = cache.read_bytes()
                meta = json.loads(gzip.decompress(data))
                with state.lock:
                    state.routes_gz = data
                    entry.update(
                        status='ready',
                        done=1,
                        total=1,
                        n_routes=int(meta.get('n_routes', 0)),
                        built_at=str(meta.get('built_at', '')),
                    )
                return
            except (OSError, ValueError) as exc:
                logger.warning(f'Route database unreadable, rebuilding: {exc}')
        try:
            overview = state.overview.get(True)
            if overview is None or overview.get('status') != 'ready' or force:
                with state.lock:
                    state.overview[True] = {
                        'status': 'building',
                        'done': 0,
                        'total': 0,
                        'lines': [],
                        'error': '',
                    }
                if force:
                    stale = state.cache_dir / f'survey_overview_z{OVERVIEW_ZOOM}_1.json'
                    stale.unlink(missing_ok=True)
                self._build_overview(True)
                overview = state.overview[True]
            if overview.get('status') != 'ready':
                raise RuntimeError(
                    overview.get('error') or 'the survey overview failed'
                )
            tiles = _routes_tiles(overview['lines'])
            with state.lock:
                entry.update(total=len(tiles), done=0)
            client = self._mapillary_client('')

            failures: list[str] = []

            def one(tile):
                x, y, z = tile
                data = client.fetch_sequence_lines(z, x, y, filter_rapid_only=True)
                if not data.get('ok', True):
                    failures.append(f'{z}/{x}/{y}')
                out = []
                for line in data['lines']:
                    flat: list[float] = []
                    for i in range(0, len(line), 2):
                        lon, lat = TileUtils.mvt_to_wgs84(
                            line[i], line[i + 1], x, y, z, extent=data['extent']
                        )
                        flat.append(round(lon, 5))
                        flat.append(round(lat, 5))
                    out.append(flat)
                with state.lock:
                    entry['done'] += 1
                return out, data.get('first')

            lines: list[list[float]] = []
            dates: list[str | None] = []
            with ThreadPoolExecutor(max_workers=OVERVIEW_WORKERS) as pool:
                for result, first in pool.map(one, tiles):
                    lines.extend(result)
                    dates.extend([first] * len(result))
            if failures:
                raise RuntimeError(
                    f'{len(failures)} of {len(tiles)} coverage tiles could not be read '
                    '(is the internet connection up?); nothing was cached. Use '
                    'refresh to try again.'
                )
            built_at = _dt.datetime.now(_dt.UTC).strftime('%Y-%m-%dT%H:%M:%SZ')
            payload = {
                'zoom': ROUTES_ZOOM,
                'built_at': built_at,
                'n_routes': len(lines),
                'n_tiles': len(tiles),
                'lines': lines,
                'dates': dates,
            }
            data = gzip.compress(
                json.dumps(payload, separators=(',', ':')).encode('utf-8'),
                compresslevel=6,
            )
            try:
                cache.parent.mkdir(parents=True, exist_ok=True)
                cache.write_bytes(data)
            except OSError as exc:
                logger.debug(f'Could not cache the route database: {exc}')
            with state.lock:
                state.routes_gz = data
                entry.update(status='ready', n_routes=len(lines), built_at=built_at)
            logger.info(
                f'Survey route database ready: {len(lines):,} routes from {len(tiles)} '
                f'tiles ({len(data) / 1e6:.1f} MB gzipped).'
            )
        except Exception as exc:  # noqa: BLE001 - reported through the state
            logger.warning(f'Survey route database failed: {exc}')
            with state.lock:
                entry.update(status='error', error=str(exc), failed_at=time.time())

    def geocode(self, query: dict[str, Any]) -> dict[str, Any]:
        """
        ``GET /api/geocode?q=...``: find a place by address or name.

        Args:
            query (dict[str, Any]): ``q``, the text to look up.

        Returns:
            dict[str, Any]: ``{'matches': [...]}`` as returned by
                :func:`_geocode`.

        Raises:
            ApiError: If ``q`` is empty or the lookup fails.
        """
        text = str(query.get('q', '') or '').strip()
        if not text:
            raise ApiError('Type an address or place name.')
        try:
            return {'matches': _geocode(text)}
        except Exception as exc:  # noqa: BLE001 - surfaced to the browser
            raise ApiError(
                f'Address lookup failed: {exc}', HTTPStatus.BAD_GATEWAY
            ) from exc

    def geo_overlay(self, _query: dict[str, Any]) -> dict[str, Any]:
        """
        ``GET /api/geo_overlay``: the current assets as WGS84 geometries.

        Unlike :meth:`overlay`, which projects assets onto a raster preview,
        this returns longitude/latitude coordinates for drawing on the map.

        Returns:
            dict[str, Any]: ``collection_version``, ``count`` and ``features``
                with ``id``, ``kind`` (``'point'``, ``'line'`` or
                ``'polygon'``), ``coords`` (a ``[lon, lat]`` for points, a
                list of rings/lines otherwise), ``bbox`` and ``attributes``
                (without the bulky observation and image records). At most
                :data:`MAX_OVERLAY_FEATURES` features are returned.
        """
        state = self.state
        with state.lock:
            collection = state.collection
            version = state.collection_version
        features: list[dict[str, Any]] = []
        if collection is not None:
            for asset in collection:
                if len(features) >= MAX_OVERLAY_FEATURES:
                    break
                geom = asset.geometry
                if geom is None or geom.is_empty:
                    continue
                kind, coords = _geometry_coords(geom)
                if kind is None:
                    continue
                attributes = {
                    str(k): v
                    for k, v in asset.attributes.items()
                    if k not in ('observations', 'image_assets')
                    and isinstance(v, (str, int, float, bool))
                    or v is None
                }
                features.append(
                    {
                        'id': asset.id,
                        'kind': kind,
                        'coords': coords,
                        'bbox': [round(v, 6) for v in geom.bounds],
                        'attributes': attributes,
                    }
                )
        return {
            'collection_version': version,
            'count': len(collection) if collection is not None else 0,
            'features': features,
        }

    def _download_text(self, dataset: str) -> str:
        """
        Download a registry text file and return its text.

        The file is kept in ``output_dir``, except for the Mapillary token,
        which is read from a temporary folder so no copy of it is left there.
        """
        from rapidtools import download_dataset

        if dataset == MAPILLARY_TOKEN_DATASET:
            with tempfile.TemporaryDirectory(prefix='rapidtools-') as folder:
                [path] = download_dataset(dataset, output_dir=folder)
                return Path(path).read_text(encoding='utf-8').strip()
        self.state.output_dir.mkdir(parents=True, exist_ok=True)
        [path] = download_dataset(dataset, output_dir=self.state.output_dir)
        return Path(path).read_text(encoding='utf-8').strip()

    # ------------------------------------------------------------ prompts
    def assemble_prompt(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        ``POST /api/prompt/assemble``: render a prompt specification as text.

        Args:
            body (dict[str, Any]): ``spec`` (a
                :class:`~rapidtools.gui.prompt_builder.PromptSpec` object),
                optional ``outline`` (``shape``, ``color``, ``overlay``) used
                to fill an empty ``marking``, and optional ``backend`` whose
                attribute prefix is used to name the resulting attributes.

        Returns:
            dict[str, Any]: ``text`` (the prompt), ``marking``, ``attributes``
            (the asset attribute names the analyzer will write) and the
            normalized ``spec``.

        Raises:
            ApiError: If the specification is invalid.
        """
        try:
            spec = PromptSpec.from_dict(body.get('spec') or {})
        except (TypeError, ValueError) as exc:
            raise ApiError(f'Invalid prompt specification: {exc}') from exc
        outline = body.get('outline') or {}
        if not spec.marking and outline:
            spec.marking = describe_marking(
                str(outline.get('shape') or 'geometry'),
                str(outline.get('color') or 'red'),
                bool(outline.get('overlay', True)),
            )
        backend = MODEL_BACKENDS.get(str(body.get('backend') or ''), {})
        prefix = backend.get('attribute_prefix') or 'vlm'
        return {
            'text': assemble_prompt(spec),
            'marking': spec.marking,
            'attributes': spec.attribute_keys(prefix),
            'spec': spec.to_dict(),
        }

    def prompt_example(self, _body: dict[str, Any]) -> dict[str, Any]:
        """
        ``POST /api/prompt/example``: the CHS sample as a specification.

        Returns:
            dict[str, Any]: ``{'spec': <PromptSpec dict>}``.
        """
        return {'spec': SAMPLE_SPEC.to_dict()}

    def prompt_assist(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        ``POST /api/prompt/assist``: ask a model to help with the prompt.

        The request runs as a background job; the browser reads the outcome
        from ``assistant`` in ``GET /api/state`` once its ``seq`` changes.

        Args:
            body (dict[str, Any]): ``action`` (one of
                :data:`~rapidtools.gui.prompt_builder.ASSIST_ACTIONS`),
                ``backend``, ``api_key``, ``model_id``, ``load_in_4bit`` and
                the action inputs ``brief``, ``instruction``, ``prompt_text``,
                ``class_value``, ``spec`` and ``context``.

        Returns:
            dict[str, Any]: ``{'ok': True, 'seq': <request number>}``.

        Raises:
            ApiError: If the settings are invalid or a job is running.
        """
        backend = str(body.get('backend') or 'gemma4')
        secrets: dict[str, str] = {}
        params: dict[str, Any] = {
            'action': str(body.get('action', '')).strip().lower(),
            'backend': backend,
            'model_id': str(body.get('model_id', '') or ''),
            'load_in_4bit': bool(body.get('load_in_4bit', True)),
            'brief': str(body.get('brief', '') or ''),
            'instruction': str(body.get('instruction', '') or ''),
            'prompt_text': str(body.get('prompt_text', '') or ''),
            'class_value': str(body.get('class_value', '') or ''),
            'spec': body.get('spec') or None,
            'context': body.get('context') or {},
        }
        _add_secret(
            params, secrets, 'api_key', 'assistant_api_key', body.get('api_key')
        )
        step = {'id': 'assist', 'type': 'prompt.assist', 'params': params}
        job = self._prepare_job('Prompt assistant', [step], secrets)
        spec = MODEL_BACKENDS[backend]
        state = self.state
        state.set_assistant(
            seq=True,
            status='running',
            action=params['action'],
            model=f'{spec["label"]} · {params["model_id"] or spec["default_model"]}',
            result=None,
            error='',
        )

        def failed(exc: BaseException) -> None:
            """Record a failure that happened before the step could report."""
            with state.lock:
                still_running = state.assistant['status'] == 'running'
            if still_running:
                state.set_assistant(status='error', error=str(exc))

        try:
            self._start_job(job, secrets, on_failure=failed)
        except ApiError:
            state.set_assistant(status='error', error='Another job is running.')
            raise
        with state.lock:
            seq = state.assistant['seq']
        return {'ok': True, 'seq': seq}

    def _publish_assistant(self, step: StepResult) -> None:
        """Record the answer (or the failure) of a ``prompt.assist`` step."""
        if step.status == 'done':
            self.state.set_assistant(status='done', result=step.data)
        else:
            message = step.error['message'] if step.error else 'No answer.'
            self.state.set_assistant(status='error', error=message)

    def read_text_file(self, query: dict[str, str]) -> dict[str, Any]:
        """
        ``GET /api/textfile``: return the contents of a small text file.

        Args:
            query (dict[str, str]): ``path`` of the file.

        Returns:
            dict[str, Any]: ``{'text': <stripped file contents>}``.

        Raises:
            ApiError: ``404`` if the file is missing, ``400`` if it exceeds
                :data:`MAX_TEXT_FILE_BYTES`, ``403`` if outside ``data_root``.
        """
        path = self._user_path(query.get('path', '') or '.')
        if not path.is_file():
            raise ApiError(f'File not found: {path}', HTTPStatus.NOT_FOUND)
        if path.stat().st_size > MAX_TEXT_FILE_BYTES:
            raise ApiError('File is too large to load as text.')
        return {'text': path.read_text(encoding='utf-8', errors='replace').strip()}

    def list_directory(self, query: dict[str, str]) -> dict[str, Any]:
        """
        ``GET /api/fs``: list a directory for the in-browser file picker.

        Hidden entries are skipped. When ``data_root`` is set, requests outside
        it silently fall back to the root and ``parent`` is ``None`` at the root.

        Args:
            query (dict[str, str]): ``kind`` (a :data:`FILE_KINDS` key selecting
                which file extensions to show; ``'dir'`` lists directories only)
                and optional ``path`` (defaults to ``data_root`` or the home
                directory). A file path lists its parent directory.

        Returns:
            dict[str, Any]: ``path``, ``parent`` (or ``None``), ``dirs`` and
            ``files`` (each file with ``name``, ``path`` and ``size``).

        Raises:
            ApiError: ``400`` for an unknown kind, ``404`` for a missing
                directory, ``403`` when listing is not permitted.
        """
        kind = query.get('kind', 'raster')
        extensions = FILE_KINDS.get(kind)
        if extensions is None:
            raise ApiError(f'Unknown file kind: {kind!r}')
        default_dir = self.data_root or Path.home()
        raw = query.get('path') or str(default_dir)
        try:
            path = self._user_path(raw)
        except ApiError:
            path = default_dir  # outside the allowed root: fall back to it
        if path.is_file():
            path = path.parent
        if not path.is_dir():
            raise ApiError(f'Directory not found: {path}', HTTPStatus.NOT_FOUND)
        path = path.resolve()
        dirs: list[dict[str, Any]] = []
        files: list[dict[str, Any]] = []
        try:
            entries = sorted(path.iterdir(), key=lambda p: p.name.lower())
        except PermissionError as exc:
            raise ApiError(f'Permission denied: {path}', HTTPStatus.FORBIDDEN) from exc
        for entry in entries:
            if entry.name.startswith('.'):
                continue
            try:
                if entry.is_dir():
                    dirs.append({'name': entry.name, 'path': str(entry)})
                elif kind != 'dir' and entry.suffix.lower() in extensions:
                    files.append(
                        {
                            'name': entry.name,
                            'path': str(entry),
                            'size': entry.stat().st_size,
                        }
                    )
            except OSError:
                continue
        at_root = path.parent == path or (
            self.data_root is not None and path == self.data_root
        )
        return {
            'path': str(path),
            'parent': None if at_root else str(path.parent),
            'dirs': dirs,
            'files': files,
        }

    def overlay(self, query: dict[str, str]) -> dict[str, Any]:
        """
        ``GET /api/overlay``: project the collection onto a preview.

        Args:
            query (dict[str, str]): ``preview`` key (``'raster'`` by default or
                ``'basemap'``).

        Returns:
            dict[str, Any]: The :func:`~rapidtools.gui.preview.project_collection`
            payload plus ``collection_version``; empty ``features`` when either
            the preview or the collection is missing.
        """
        key = query.get('preview', 'raster')
        with self.state.lock:
            preview = self.state.previews.get(key)
            collection = self.state.collection
            version = self.state.collection_version
        if preview is None or collection is None:
            return {
                'features': [],
                'count': 0,
                'attribute_keys': [],
                'collection_version': version,
            }
        # A running analyzer mutates asset attributes in place; retry if a
        # dictionary changes size while we are serializing it.
        for attempt in range(3):
            try:
                data = project_collection(collection, preview)
                break
            except RuntimeError:
                if attempt == 2:
                    raise
                time.sleep(0.05)
        data['collection_version'] = version
        return data

    def table(self, query: dict[str, str]) -> dict[str, Any]:
        """
        ``GET /api/table``: tabulate asset attributes for the results grid.

        Args:
            query (dict[str, str]): Optional ``limit`` (default ``500`` rows).

        Returns:
            dict[str, Any]: ``rows`` (``id``, ``images`` count and JSON-safe
            ``attributes``), ``columns`` in first-seen order and ``total``;
            ``{'rows': [], 'columns': []}`` when no collection is loaded.
        """
        limit = int(query.get('limit', 500))
        with self.state.lock:
            collection = self.state.collection
        if collection is None:
            return {'rows': [], 'columns': []}
        rows = []
        columns: list[str] = []
        for asset in list(collection)[:limit]:
            attrs = {str(k): v for k, v in asset.attributes.items()}
            for key in attrs:
                if key not in columns:
                    columns.append(key)
            rows.append(
                {
                    'id': asset.id,
                    'images': len(asset.image_assets),
                    'attributes': {
                        k: (v if isinstance(v, (int, float, str, bool)) else str(v))
                        for k, v in attrs.items()
                    },
                }
            )
        return {'rows': rows, 'columns': columns, 'total': len(collection)}

    def list_models(self, body: dict[str, Any]) -> dict[str, Any]:
        """
        ``POST /api/models``: list the model IDs available for a backend.

        Args:
            body (dict[str, Any]): ``backend`` and optional ``api_key``.

        Returns:
            dict[str, Any]: ``{'backend': <name>, 'models': [<ids>]}``.

        Raises:
            ApiError: If the backend is unknown.
        """
        backend = str(body.get('backend', 'gemini'))
        if backend not in MODEL_BACKENDS:
            raise ApiError(f'Unknown inference backend: {backend!r}')
        models = list_available_models(backend, str(body.get('api_key', '')))
        return {'backend': backend, 'models': models}

    def tile(self, key: str, downsample: int, tx: int, ty: int) -> bytes:
        """
        ``GET /api/tile/<key>/<d>/<tx>/<ty>.jpg``: a full-resolution JPEG tile.

        Args:
            key (str): Preview key (``'raster'`` or ``'basemap'``).
            downsample (int): Downsample factor.
            tx (int): Tile column.
            ty (int): Tile row.

        Returns:
            bytes: JPEG data.

        Raises:
            ApiError: ``404`` if no raster is loaded or the tile is off-raster.
        """
        with self.state.lock:
            tiler = self.state.tilers.get(key)
        if tiler is None:
            raise ApiError('No raster loaded.', HTTPStatus.NOT_FOUND)
        data = tiler.tile(downsample, tx, ty)
        if data is None:
            raise ApiError('Tile is outside the raster.', HTTPStatus.NOT_FOUND)
        return data

    def _find_asset(self, asset_id: str):
        """
        Look up an asset by ID in the current collection.

        Raises:
            ApiError: ``404`` if no collection is loaded or the ID is unknown.
        """
        with self.state.lock:
            collection = self.state.collection
        if collection is None:
            raise ApiError('No assets loaded.', HTTPStatus.NOT_FOUND)
        asset = collection.get(asset_id)
        if asset is None:
            raise ApiError(f'Unknown asset: {asset_id}', HTTPStatus.NOT_FOUND)
        return asset

    def asset_details(self, query: dict[str, str]) -> dict[str, Any]:
        """
        ``GET /api/asset``: attributes and linked images for one asset.

        Args:
            query (dict[str, str]): ``id`` of the asset.

        Returns:
            dict[str, Any]: ``id``, JSON-safe ``attributes`` and ``images`` (each
            with ``id``, ``name``, ``exists``, a ``url`` to fetch it and its
            ``properties``).

        Raises:
            ApiError: ``404`` if the asset is unknown.
        """
        asset = self._find_asset(query.get('id', ''))
        images = []
        for image in asset.image_assets:
            path = Path(image.path)
            images.append(
                {
                    'id': image.id,
                    'name': path.name,
                    'exists': self._is_servable(path) and path.is_file(),
                    'url': f'/api/asset_image?asset={asset.id}&image={image.id}',
                    'properties': {
                        str(k): _json_primitive(v)
                        for k, v in (image.properties or {}).items()
                    },
                }
            )
        return {
            'id': asset.id,
            'attributes': {
                str(k): _json_primitive(v) for k, v in asset.attributes.items()
            },
            'images': images,
        }

    def asset_image_path(self, query: dict[str, str]) -> Path:
        """
        ``GET /api/asset_image``: resolve the file behind an asset's image.

        Args:
            query (dict[str, str]): ``asset`` and ``image`` IDs.

        Returns:
            Path: Path to the image file.

        Raises:
            ApiError: ``404`` if the asset or image is unknown or the file is
                missing on disk.
        """
        asset = self._find_asset(query.get('asset', ''))
        image_id = query.get('image', '')
        for image in asset.image_assets:
            if image.id == image_id:
                path = Path(image.path)
                if not self._is_servable(path):
                    raise ApiError(
                        f'Access is limited to {self.data_root}.',
                        HTTPStatus.FORBIDDEN,
                    )
                if not path.is_file():
                    raise ApiError('Image file is missing.', HTTPStatus.NOT_FOUND)
                return path
        raise ApiError('Unknown image.', HTTPStatus.NOT_FOUND)

    def download_path(self, query: dict[str, str]) -> Path:
        """
        ``GET /api/download``: resolve a result file for download.

        Only files previously registered through :meth:`AppState.add_result`
        may be downloaded, so arbitrary paths cannot be read through the API.

        Args:
            query (dict[str, str]): ``path`` of the result file.

        Returns:
            Path: The resolved file path.

        Raises:
            ApiError: ``403`` if the path is not a registered, existing result.
        """
        path = Path(query.get('path', '')).expanduser().resolve()
        allowed = {r['path'] for r in self.state.results}
        if str(path) not in allowed or not path.is_file():
            raise ApiError('File is not available for download.', HTTPStatus.FORBIDDEN)
        return path

    def _exports_dir(self, source: Path) -> Path:
        """Folder the other formats of one result file are written to."""
        tag = hashlib.sha1(str(source).encode()).hexdigest()[:8]
        return self.state.output_dir / 'exports' / tag

    def _export_format(self, query: dict[str, str]) -> str:
        """The ``format`` of a download request, checked."""
        fmt = str(query.get('format') or 'geojson').strip().lower()
        if fmt not in EXPORT_FORMATS:
            raise ApiError(
                f'Unknown format {fmt!r}. Choose one of: {", ".join(EXPORT_FORMATS)}.'
            )
        return fmt

    def download_file(self, query: dict[str, str]) -> tuple[Path, str]:
        """
        ``GET /api/download``: a result file, optionally in another format.

        A GeoJSON result can be asked for as ``format=gpkg``, ``shp``, ``kml``
        or ``csv`` (see :data:`~rapidtools.gui.exports.EXPORT_FORMATS`); it is
        converted the first time and the copy kept under
        ``<output_dir>/exports``. A shapefile comes as a zip of its parts.
        Other files are sent as they are, whatever the format.

        Args:
            query (dict[str, str]): ``path`` of a registered result file and
                an optional ``format``.

        Returns:
            tuple[Path, str]: The file to send and the name to give it.

        Raises:
            ApiError: ``403`` if the path is not a registered result, ``400``
                for an unknown format or a file that cannot be converted.
        """
        source = self.download_path(query)
        fmt = self._export_format(query)
        if fmt == 'geojson' or source.suffix.lower() != '.geojson':
            return source, source.name
        folder = self._exports_dir(source)
        try:
            files = export_assets(source, fmt, folder)
            if fmt == 'shp':
                archive = folder / f'{source.stem}_shapefile.zip'
                bundle([(f, f.name) for f in files], archive)
                return archive, archive.name
        except ValueError as exc:
            raise ApiError(str(exc)) from exc
        return files[0], files[0].name

    def download_all(self, query: dict[str, str]) -> tuple[Path, str]:
        """
        ``GET /api/download_all``: every result file in one zip archive.

        GeoJSON files are written in the requested ``format``; the parts of
        a shapefile go into the archive directly. Imagery and other files
        are added as they are.

        Args:
            query (dict[str, str]): Optional ``format`` for the GeoJSON files.

        Returns:
            tuple[Path, str]: The archive, which the caller deletes after
            sending it, and the name to give it.

        Raises:
            ApiError: ``404`` when there is nothing to download, ``400`` for
                an unknown format.
        """
        fmt = self._export_format(query)
        with self.state.lock:
            results = [dict(r) for r in self.state.results]
        members: list[tuple[Path, str]] = []
        for entry in results:
            source = Path(entry['path'])
            if not source.is_file():
                continue
            if fmt == 'geojson' or source.suffix.lower() != '.geojson':
                members.append((source, source.name))
                continue
            try:
                files = export_assets(source, fmt, self._exports_dir(source))
            except ValueError:
                # A file without assets has nothing to convert; keep it as is.
                members.append((source, source.name))
                continue
            members += [(f, f.name) for f in files]
        if not members:
            raise ApiError('There are no files to download yet.', HTTPStatus.NOT_FOUND)
        stamp = _dt.datetime.now().strftime('%Y%m%d_%H%M%S')
        folder = self.state.output_dir / 'exports'
        folder.mkdir(parents=True, exist_ok=True)
        # An archive is removed as soon as it is sent. One that could not be,
        # because the server stopped or another program held it, goes now.
        for stale in folder.glob('all_*.zip'):
            if time.time() - stale.stat().st_mtime > 3600:
                _remove_quietly(stale)
        handle, name = tempfile.mkstemp(prefix='all_', suffix='.zip', dir=folder)
        os.close(handle)
        archive = bundle(members, name)
        return archive, f'rapidtools_results_{stamp}.zip'


_EXPORT_MIME_TYPES = {
    '.geojson': 'application/geo+json',
    '.gpkg': 'application/geopackage+sqlite3',
    '.kml': 'application/vnd.google-earth.kml+xml',
    '.csv': 'text/csv; charset=utf-8',
    '.zip': 'application/zip',
}


def _remove_quietly(path: Path) -> None:
    """Delete a file if it is there and can be deleted."""
    try:
        path.unlink(missing_ok=True)
    except OSError as exc:
        # Windows refuses while another program, such as a virus scanner,
        # has the file open. It is removed with the next download instead.
        logger.debug(f'Could not remove {path.name}: {exc}')


def _file_size(path: str) -> int | None:
    """Size of a result file in bytes, ``None`` if it is gone."""
    try:
        return os.path.getsize(path)
    except OSError:
        return None


def _add_secret(
    params: dict[str, Any],
    secrets: dict[str, str],
    param: str,
    name: str,
    value: Any,
) -> None:
    """
    Pass a credential to a job step without writing it into the job file.

    A non-blank ``value`` is stored in ``secrets`` under ``name`` and the
    parameter becomes the reference ``{"$secret": name}``; a blank one leaves
    the parameter out, so the step reports the missing credential itself.

    Example:
        >>> params, secrets = {}, {}
        >>> _add_secret(params, secrets, 'api_key', 'api_key', ' k-1 ')
        >>> params, secrets
        ({'api_key': {'$secret': 'api_key'}}, {'api_key': 'k-1'})
    """
    text = str(value or '').strip()
    if text:
        secrets[name] = text
        params[param] = {'$secret': name}


def _write_secrets(values: dict[str, str] | None) -> Path | None:
    """
    Write the secrets of a job to a private temporary file.

    The file lives in its own ``0700`` folder outside the output directory
    (which the file browser of a shared server can read) and is readable by
    the server's user only.

    Args:
        values (dict[str, str] | None): Secret values by name.

    Returns:
        Path | None: The secrets file, or ``None`` when there are no secrets.
    """
    if not values:
        return None
    folder = Path(tempfile.mkdtemp(prefix='rapidtools-job-'))
    return write_json_atomic(
        folder / 'secrets.json', Secrets.document(values), private=True
    )


def _discard_secrets(path: Path | None) -> None:
    """Delete a secrets file written by :func:`_write_secrets`."""
    if path is not None:
        shutil.rmtree(path.parent, ignore_errors=True)


def _json_primitive(value: Any) -> Any:
    """
    Coerce a value to something JSON can carry.

    Args:
        value (Any): Any attribute value.

    Returns:
        Any: ``value`` if it is an int, float, str or bool, else ``str(value)``.
    """
    return value if isinstance(value, (int, float, str, bool)) else str(value)


def _geometry_coords(geom: Any) -> tuple[str | None, Any]:
    """
    Reduce a shapely geometry to a drawable ``(kind, coords)`` pair.

    Example:
        >>> from shapely.geometry import Point, box
        >>> _geometry_coords(Point(1, 2))
        ('point', [1.0, 2.0])
        >>> _geometry_coords(box(0, 0, 1, 1))[0]
        'polygon'
    """
    kind = geom.geom_type
    rnd = lambda xy: [round(float(xy[0]), 6), round(float(xy[1]), 6)]  # noqa: E731
    if kind == 'Point':
        return 'point', rnd((geom.x, geom.y))
    if kind == 'LineString':
        return 'line', [[rnd(c) for c in geom.coords]]
    if kind == 'MultiLineString':
        return 'line', [[rnd(c) for c in part.coords] for part in geom.geoms]
    if kind == 'Polygon':
        return 'polygon', [[rnd(c) for c in geom.exterior.coords]]
    if kind == 'MultiPolygon':
        return 'polygon', [
            [rnd(c) for c in part.exterior.coords] for part in geom.geoms
        ]
    if kind in ('MultiPoint', 'GeometryCollection'):
        c = geom.centroid
        return 'point', rnd((c.x, c.y))
    return None, None


def _optional_bbox(body: dict[str, Any]):
    """
    Read ``min_lon``/``min_lat``/``max_lon``/``max_lat`` as a BoundingBox.

    Returns ``None`` when all four are blank.

    Raises:
        ApiError: If some but not all are given, or the box is invalid.

    Example:
        >>> _optional_bbox({}) is None
        True
        >>> box = {'min_lon': -1, 'min_lat': 0, 'max_lon': 1, 'max_lat': 2}
        >>> _optional_bbox(box).bounds
        (-1.0, 0.0, 1.0, 2.0)
    """
    keys = ('min_lon', 'min_lat', 'max_lon', 'max_lat')
    try:
        values = [_optional_float(body.get(k)) for k in keys]
    except ValueError as exc:
        raise ApiError('Longitudes and latitudes must be numbers.') from exc
    if all(v is None for v in values):
        return None
    min_lon, min_lat, max_lon, max_lat = values
    if min_lon is None or min_lat is None or max_lon is None or max_lat is None:
        raise ApiError('Give all four of min/max longitude and latitude.')
    if not (-180 <= min_lon < max_lon <= 180 and -85 <= min_lat < max_lat <= 85):
        raise ApiError(
            'The box must satisfy min < max with longitudes in [-180, 180] and '
            'latitudes in [-85, 85].'
        )
    from rapidtools.core import BoundingBox

    return BoundingBox(min_x=min_lon, min_y=min_lat, max_x=max_lon, max_y=max_lat)


def _optional_float(value: Any) -> float | None:
    """
    Coerce a request value to ``float``, treating blanks as ``None``.

    Raises:
        ValueError: If the value is neither blank nor numeric.
    """
    if value is None or (isinstance(value, str) and not value.strip()):
        return None
    return float(value)


def _require_path(body: dict[str, Any], key: str) -> Path:
    """
    Extract a non-empty path from a request body.

    Args:
        body (dict[str, Any]): Decoded JSON body.
        key (str): The key holding the path.

    Returns:
        Path: The path with ``~`` expanded.

    Raises:
        ApiError: If the key is missing or blank.
    """
    raw = str(body.get(key, '')).strip()
    if not raw:
        raise ApiError(f'Missing "{key}".')
    return Path(raw).expanduser()


# ================================================================== HTTP
class GuiRequestHandler(BaseHTTPRequestHandler):
    """
    Routes HTTP requests to :class:`Api` methods and static files.

    ``GET`` serves the single-page app, static assets, previews, tiles and
    the read-only JSON endpoints; ``POST`` drives the actions. When the server
    was created with a token, every request must present it via the
    ``X-Rapidtools-Token`` header, the :data:`TOKEN_COOKIE` cookie, or a
    one-time ``?token=`` share link that is exchanged for the cookie.

    Example:
        >>> import threading
        >>> from http.client import HTTPConnection
        >>> from rapidtools.gui.server import create_server
        >>>
        >>> server = create_server(port=0, output_dir='out')
        >>> threading.Thread(target=server.serve_forever, daemon=True).start()
        >>> conn = HTTPConnection('127.0.0.1', server.server_address[1])
        >>> conn.request('GET', '/api/state')
        >>> conn.getresponse().status
        200
        >>> server.shutdown(); server.server_close()
    """

    server: GuiServer  # type: ignore[assignment]
    protocol_version = 'HTTP/1.1'

    def log_message(self, fmt: str, *args: Any) -> None:  # silence access log
        """Emit the access log at DEBUG level only when the server is verbose."""
        if self.server.verbose:
            logger.debug('%s - %s', self.address_string(), fmt % args)

    # --------------------------------------------------------------- auth
    def _presented_token(self) -> str | None:
        """
        Return the token sent with this request, if any.

        Returns:
            str | None: The ``X-Rapidtools-Token`` header, else the
            :data:`TOKEN_COOKIE` cookie value, else ``None``.
        """
        header = self.headers.get('X-Rapidtools-Token')
        if header:
            return header.strip()
        raw_cookie = self.headers.get('Cookie')
        if raw_cookie:
            cookie = SimpleCookie()
            try:
                cookie.load(raw_cookie)
            except Exception:  # noqa: BLE001 - malformed cookie header
                return None
            morsel = cookie.get(TOKEN_COOKIE)
            if morsel is not None:
                return morsel.value
        return None

    def _authorized(self, presented: str | None = None) -> bool:
        """
        Check whether the request may use the app.

        Args:
            presented (str | None): A token to check instead of the one carried
                by the request (used for share links and the login form).

        Returns:
            bool: ``True`` if no token is configured or the presented token
            matches (compared in constant time).
        """
        token = self.server.token
        if token is None:
            return True
        presented = presented if presented is not None else self._presented_token()
        if not presented:
            return False
        return secrets.compare_digest(presented, token)

    def _note_activity(self) -> None:
        """
        Record that someone is using the app.

        Health checks and the idle-shutdown script send the
        ``X-Rapidtools-Probe`` header so their own polling does not count as
        activity.
        """
        if self.headers.get('X-Rapidtools-Probe'):
            return
        self.server.state.last_activity = time.time()

    def _token_cookie(self) -> str:
        """Return the ``Set-Cookie`` value that remembers the access token."""
        return (
            f'{TOKEN_COOKIE}={self.server.token}; Path=/; HttpOnly; SameSite=Lax; '
            'Max-Age=2592000'
        )

    def _send_login_page(self) -> None:
        """Send the sign-in form with a ``401 Unauthorized`` status."""
        self._send_bytes(
            LOGIN_PAGE.encode('utf-8'),
            'text/html; charset=utf-8',
            status=HTTPStatus.UNAUTHORIZED,
        )

    # --------------------------------------------------------------- GET
    def do_GET(self) -> None:  # noqa: N802 - http.server API
        """
        Serve the app, static files, previews, tiles and read-only endpoints.

        Errors raised as :class:`ApiError` become JSON responses with their
        status; anything else is logged and reported as ``500``.
        """
        parts = urlsplit(self.path)
        path = unquote(parts.path)
        query = {k: v[-1] for k, v in parse_qs(parts.query).items()}
        api = self.server.api
        state = self.server.state
        try:
            # A share link carries the token once; exchange it for a cookie.
            if path == '/' and 'token' in query and self.server.token is not None:
                if self._authorized(query['token']):
                    self.send_response(HTTPStatus.FOUND)
                    self.send_header('Location', '/')
                    self.send_header('Set-Cookie', self._token_cookie())
                    self.send_header('Content-Length', '0')
                    self.end_headers()
                    return
                self._send_login_page()
                return
            if not self._authorized():
                if path in ('/', '/index.html'):
                    self._send_login_page()
                    return
                raise ApiError('Sign in required.', HTTPStatus.UNAUTHORIZED)
            self._note_activity()
            if path in ('/', '/index.html'):
                self._send_file(STATIC_DIR / 'index.html')
            elif path.startswith('/static/'):
                target = (STATIC_DIR / path[len('/static/') :]).resolve()
                if STATIC_DIR.resolve() not in target.parents or not target.is_file():
                    raise ApiError('Not found', HTTPStatus.NOT_FOUND)
                self._send_file(target)
            elif path == '/api/state':
                self._send_json(state.to_json())
            elif path == '/api/log':
                since = int(query.get('since', 0))
                self._send_json(
                    {'entries': state.log.since(since), 'seq': state.log.seq}
                )
            elif path == '/api/fs':
                self._send_json(api.list_directory(query))
            elif path == '/api/overlay':
                self._send_json(api.overlay(query))
            elif path == '/api/table':
                self._send_json(api.table(query))
            elif path == '/api/textfile':
                self._send_json(api.read_text_file(query))
            elif path == '/api/street/coverage':
                self._send_json(api.street_coverage(query))
            elif path == '/api/geocode':
                self._send_json(api.geocode(query))
            elif path == '/api/street/overview':
                self._send_json(api.street_overview(query))
            elif path == '/api/street/routes':
                self._send_json(api.street_routes(query))
            elif path == '/api/street/routes.json':
                payload = api.routes_payload()
                if payload is None:
                    raise ApiError(
                        'The route database is not ready.', HTTPStatus.NOT_FOUND
                    )
                data, etag = payload
                if self.headers.get('If-None-Match') == etag:
                    self.send_response(HTTPStatus.NOT_MODIFIED)
                    self.send_header('ETag', etag)
                    self.end_headers()
                    return
                headers = {'Cache-Control': 'no-cache', 'ETag': etag}
                if 'gzip' in (self.headers.get('Accept-Encoding') or ''):
                    headers['Content-Encoding'] = 'gzip'
                else:
                    data = gzip.decompress(data)
                self._send_bytes(data, 'application/json', extra_headers=headers)
            elif path == '/api/geo_overlay':
                self._send_json(api.geo_overlay(query))
            elif path.startswith('/api/street/sequences/'):
                parts_ = path[len('/api/street/sequences/') :].split('/')
                if len(parts_) != 3:
                    raise ApiError('Not found', HTTPStatus.NOT_FOUND)
                try:
                    z, x, y = (int(v) for v in parts_)
                except ValueError as exc:
                    raise ApiError('Bad tile address') from exc
                self._send_json(api.street_sequences(z, x, y, query))
            elif path.startswith('/api/basemap_tile/'):
                parts_ = (
                    path[len('/api/basemap_tile/') :].removesuffix('.jpg').split('/')
                )
                if len(parts_) != 4:
                    raise ApiError('Not found', HTTPStatus.NOT_FOUND)
                try:
                    data = api.basemap_tile(parts_[0], *(int(v) for v in parts_[1:]))
                except ValueError as exc:
                    raise ApiError('Bad tile address') from exc
                self._send_bytes(
                    data,
                    'image/jpeg',
                    extra_headers={'Cache-Control': 'max-age=86400'},
                )
            elif path.startswith('/api/tile/'):
                parts_ = path[len('/api/tile/') :].removesuffix('.jpg').split('/')
                if len(parts_) != 4:
                    raise ApiError('Not found', HTTPStatus.NOT_FOUND)
                key, d, tx, ty = parts_
                try:
                    data = api.tile(key, int(d), int(tx), int(ty))
                except ValueError as exc:
                    raise ApiError('Bad tile address') from exc
                self._send_bytes(
                    data,
                    'image/jpeg',
                    extra_headers={'Cache-Control': 'max-age=3600'},
                )
            elif path == '/api/asset':
                self._send_json(api.asset_details(query))
            elif path == '/api/asset_image':
                self._send_file(api.asset_image_path(query))
            elif path.startswith('/api/preview/'):
                key = path[len('/api/preview/') :].removesuffix('.png')
                with state.lock:
                    preview = state.previews.get(key)
                if preview is None:
                    raise ApiError('No preview available.', HTTPStatus.NOT_FOUND)
                self._send_bytes(preview.png, 'image/png')
            elif path == '/api/download':
                target, name = api.download_file(query)
                self._send_file(target, attachment=True, download_name=name)
            elif path == '/api/download_all':
                target, name = api.download_all(query)
                self._send_file(
                    target, attachment=True, download_name=name, delete=True
                )
            else:
                raise ApiError('Not found', HTTPStatus.NOT_FOUND)
        except ApiError as exc:
            self._send_json({'error': str(exc)}, status=exc.status)
        except Exception as exc:  # noqa: BLE001
            logger.exception('Unhandled error in GET %s', path)
            self._send_json(
                {'error': str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR
            )

    # -------------------------------------------------------------- POST
    def do_POST(self) -> None:  # noqa: N802 - http.server API
        """
        Dispatch an action endpoint (``/api/login``, ``/api/detect``, ...).

        The JSON body is decoded with :meth:`_read_json` and passed to the
        matching :class:`Api` method; the returned dict is sent as JSON.
        """
        path = unquote(urlsplit(self.path).path)
        api = self.server.api
        state = self.server.state

        def cancel(_body: dict[str, Any]) -> dict[str, Any]:
            state.cancel_job()
            return {'ok': True}

        def reset(_body: dict[str, Any]) -> dict[str, Any]:
            state.reset()
            return {'ok': True}

        routes: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
            '/api/imagery/local': api.load_local_raster,
            '/api/imagery/sample': api.download_sample_raster,
            '/api/imagery/region': api.download_region_imagery,
            '/api/output_dir': api.set_output_dir,
            '/api/assets/load': api.load_assets,
            '/api/detect': api.detect,
            '/api/street/discover': api.discover_street,
            '/api/infer': api.infer,
            '/api/run_all': api.run_all,
            '/api/prompt/sample': api.sample_prompt,
            '/api/prompt/assemble': api.assemble_prompt,
            '/api/prompt/example': api.prompt_example,
            '/api/prompt/assist': api.prompt_assist,
            '/api/notify': api.set_notification,
            '/api/basemap_prefetch': api.prefetch_basemap_tiles,
            '/api/street/routes/rebuild': api.rebuild_routes,
            '/api/models': api.list_models,
            '/api/cancel': cancel,
            '/api/reset': reset,
        }
        try:
            if path == '/api/login':
                body = self._read_json()
                if self.server.token is None:
                    self._send_json({'ok': True})
                elif self._authorized(str(body.get('token', '')).strip()):
                    self._send_bytes(
                        b'{"ok": true}',
                        'application/json; charset=utf-8',
                        extra_headers={'Set-Cookie': self._token_cookie()},
                    )
                else:
                    raise ApiError('Invalid token.', HTTPStatus.UNAUTHORIZED)
                return
            if not self._authorized():
                raise ApiError('Sign in required.', HTTPStatus.UNAUTHORIZED)
            self._note_activity()
            handler = routes.get(path)
            if handler is None:
                raise ApiError('Not found', HTTPStatus.NOT_FOUND)
            body = self._read_json()
            self._send_json(handler(body))
        except ApiError as exc:
            self._send_json({'error': str(exc)}, status=exc.status)
        except Exception as exc:  # noqa: BLE001
            logger.exception('Unhandled error in POST %s', path)
            self._send_json(
                {'error': str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR
            )

    # ------------------------------------------------------------ helpers
    def _read_json(self) -> dict[str, Any]:
        """
        Read and decode the request body as a JSON object.

        Returns:
            dict[str, Any]: The decoded object (``{}`` for an empty body).

        Raises:
            ApiError: If the body is not valid JSON or not a JSON object.
        """
        length = int(self.headers.get('Content-Length') or 0)
        if length <= 0:
            return {}
        raw = self.rfile.read(length)
        try:
            data = json.loads(raw.decode('utf-8') or '{}')
        except json.JSONDecodeError as exc:
            raise ApiError(f'Invalid JSON body: {exc}') from exc
        if not isinstance(data, dict):
            raise ApiError('JSON body must be an object.')
        return data

    def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
        """Send ``payload`` as a UTF-8 JSON response with ``status``."""
        self._send_bytes(
            json.dumps(payload).encode('utf-8'),
            'application/json; charset=utf-8',
            status=status,
        )

    def _send_bytes(
        self,
        data: bytes,
        content_type: str,
        status: int = HTTPStatus.OK,
        extra_headers: dict[str, str] | None = None,
    ) -> None:
        """
        Send a complete response with ``Content-Length`` and ``no-store`` caching.

        Args:
            data (bytes): Response body.
            content_type (str): Value for the ``Content-Type`` header.
            status (int): HTTP status. Defaults to ``200``.
            extra_headers (dict[str, str] | None): Additional headers; they
                override the default ``Cache-Control``.
        """
        headers = {'Cache-Control': 'no-store', **(extra_headers or {})}
        try:
            self.send_response(status)
            self.send_header('Content-Type', content_type)
            self.send_header('Content-Length', str(len(data)))
            for key, value in headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(data)
        except ConnectionError:
            # The browser gave up on the request, as the map does for tiles
            # of a view it has left; there is nobody to answer.
            self.close_connection = True

    def _send_file(
        self,
        path: Path,
        attachment: bool = False,
        download_name: str | None = None,
        delete: bool = False,
    ) -> None:
        """
        Send a file from disk, guessing its MIME type.

        The file is copied to the connection in pieces, so a large image or
        archive is never held in memory as a whole.

        Args:
            path (Path): The file to send.
            attachment (bool): If ``True``, add a ``Content-Disposition``
                header so the browser downloads rather than displays it.
            download_name (str | None): File name the browser saves it
                under. Defaults to the name of ``path``.
            delete (bool): Remove the file once it is read, for an archive
                made for this request. The last piece is held back until the
                file is gone, so whoever has received the whole download
                finds nothing left behind; Windows also cannot delete a file
                that is still open.

        Raises:
            ApiError: ``404`` if ``path`` is not a file.
        """
        if not path.is_file():
            raise ApiError('Not found', HTTPStatus.NOT_FOUND)
        name = download_name or path.name
        content_type = mimetypes.guess_type(name)[0] or 'application/octet-stream'
        content_type = _EXPORT_MIME_TYPES.get(Path(name).suffix.lower(), content_type)
        piece = 1024 * 1024
        try:
            with path.open('rb') as handle:
                self.send_response(HTTPStatus.OK)
                self.send_header('Content-Type', content_type)
                self.send_header('Content-Length', str(path.stat().st_size))
                self.send_header('Cache-Control', 'no-store')
                if attachment:
                    safe = name.replace('"', '').replace('\\', '')
                    self.send_header(
                        'Content-Disposition', f'attachment; filename="{safe}"'
                    )
                self.end_headers()
                last = handle.read(piece)
                while following := handle.read(piece):
                    self.wfile.write(last)
                    last = following
            if delete:
                _remove_quietly(path)
            self.wfile.write(last)
        except ConnectionError:
            # The browser canceled the download.
            self.close_connection = True
        finally:
            if delete:
                _remove_quietly(path)


def _not_propagated_rapidtools_record(record: logging.LogRecord) -> bool:
    """
    Filter for the root-logger copy of the GUI log handler.

    Package records are already captured by the handler on the ``rapidtools``
    logger; when that logger propagates to the root logger they would arrive
    a second time here, so they are dropped.
    """
    if record.name == 'rapidtools' or record.name.startswith('rapidtools.'):
        return not logging.getLogger('rapidtools').propagate
    return True


class GuiServer(ThreadingHTTPServer):
    """
    ``ThreadingHTTPServer`` that carries the shared application state.

    While the server exists, a
    :class:`~rapidtools.gui.logging_utils.CallbackLogHandler` is attached to
    the root logger so that log output from the workflow shows up in the
    browser; :meth:`server_close` removes it again.

    Example:
        >>> from rapidtools.gui.server import AppState, GuiServer
        >>>
        >>> server = GuiServer(('127.0.0.1', 0), AppState('out'), token='s3cret')
        >>> server.share_urls()[0].endswith('?token=s3cret')
        True
        >>> server.server_close()
    """

    daemon_threads = True
    allow_reuse_address = True

    def __init__(
        self,
        address: tuple[str, int],
        state: AppState,
        verbose: bool = False,
        token: str | None = None,
        data_root: str | Path | None = None,
        notification: NotificationConfig | None = None,
    ) -> None:
        """
        Bind the server.

        Args:
            address (tuple[str, int]): ``(host, port)``; port ``0`` picks a free
                one.
            state (AppState): The shared application state.
            verbose (bool): Log every HTTP request at DEBUG level.
            token (str | None): Shared access token; empty/``None`` disables
                authentication.
            data_root (str | Path | None): Restrict all file access to this
                directory.
            notification (NotificationConfig | None): SMTP relay and public
                link for job notifications; read from the environment when
                omitted.

        Raises:
            OSError: If the address cannot be bound.
        """
        self.state = state
        if notification is not None:
            state.notifier = Notifier(notification)
        self.token = token or None
        self.api = Api(state, data_root=data_root)
        state.data_root = self.api.data_root
        state.token_required = self.token is not None
        self.verbose = verbose
        self._log_handler: CallbackLogHandler | None = None
        self._root_log_handler: CallbackLogHandler | None = None
        super().__init__(address, GuiRequestHandler)
        state.public_url = self.share_urls()[-1] if self.token else self.url
        # The log pane listens on the ``rapidtools`` logger directly, because
        # ``configure_logging()`` (called by ``rapidtools-gui``) stops that
        # logger from propagating to the root logger; a second handler on the
        # root logger picks up third-party records. When the package logger
        # does propagate, the root handler skips its records so nothing is
        # shown twice.
        self._log_handler = CallbackLogHandler(state.log.add_line)
        logging.getLogger('rapidtools').addHandler(self._log_handler)
        self._root_log_handler = CallbackLogHandler(state.log.add_line)
        self._root_log_handler.addFilter(_not_propagated_rapidtools_record)
        logging.getLogger().addHandler(self._root_log_handler)

    def server_close(self) -> None:
        """Detach the GUI log handlers and release the listening socket."""
        if self._log_handler is not None:
            logging.getLogger('rapidtools').removeHandler(self._log_handler)
            self._log_handler = None
        if self._root_log_handler is not None:
            logging.getLogger().removeHandler(self._root_log_handler)
            self._root_log_handler = None
        super().server_close()

    def _host_port(self) -> tuple[str, int]:
        """Return the bound ``(host, port)`` with the host as text."""
        host, port = self.server_address[:2]
        if isinstance(host, bytes):
            host = host.decode()
        return str(host), int(port)

    @property
    def url(self) -> str:
        """
        Return the URL to open locally.

        Returns:
            str: ``http://localhost:<port>/`` for loopback / wildcard binds,
            otherwise the bound host.
        """
        host, port = self._host_port()
        display_host = 'localhost' if host in ('0.0.0.0', '127.0.0.1', '') else host
        return f'http://{display_host}:{port}/'

    def share_urls(self) -> list[str]:
        """
        Links colleagues can open, including the token when one is set.

        When bound to all interfaces the hostname and the best-effort LAN IP
        are both listed; otherwise the bound host is used.

        Returns:
            list[str]: Unique URLs, each ending in ``?token=<token>`` when a
            token is configured.
        """
        host, port = self._host_port()
        hosts: list[str] = []
        if host in ('0.0.0.0', ''):
            hosts.append(socket.gethostname())
            lan_ip = _lan_ip()
            if lan_ip:
                hosts.append(lan_ip)
        else:
            hosts.append('localhost' if host == '127.0.0.1' else host)
        suffix = f'?token={self.token}' if self.token else ''
        return [f'http://{h}:{port}/{suffix}' for h in dict.fromkeys(hosts)]


def _lan_ip() -> str | None:
    """
    Best-effort LAN address of this machine (no packets are sent).

    Returns:
        str | None: The IPv4 address the OS would use to reach a remote host,
        or ``None`` when the machine has no route (offline).
    """
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sock:
            sock.connect(('10.255.255.255', 1))
            return sock.getsockname()[0]
    except OSError:
        return None


def create_server(
    host: str = '127.0.0.1',
    port: int = 8765,
    output_dir: str | Path | None = None,
    verbose: bool = False,
    token: str | None = None,
    data_root: str | Path | None = None,
    notification: NotificationConfig | None = None,
) -> GuiServer:
    """
    Build (but do not start) the GUI server.

    Args:
        host: Interface to bind. Use ``'0.0.0.0'`` to let colleagues connect.
        port: TCP port.
        output_dir: Where downloads, crops and results are written.
        verbose: Log every HTTP request.
        token: Shared access token. ``'auto'`` generates a random one. When
            set, every visitor must present it (via the share link or the
            sign-in page) before using the app.
        data_root: Restrict the file browser and every user-supplied path to
            this directory.
        notification: SMTP relay and public link for job notifications (see
            :mod:`rapidtools.gui.notify`); the environment is read when
            omitted.

    Returns:
        GuiServer: A bound (not yet serving) server.

    Raises:
        OSError: If ``host:port`` cannot be bound.

    Example:
        >>> from rapidtools.gui.server import create_server
        >>>
        >>> server = create_server(port=0, output_dir='out', token='auto')
        >>> len(server.token) > 0
        True
        >>> server.server_close()
    """
    output_dir = Path(output_dir or Path.cwd() / 'asset_analysis_output')
    if token == 'auto':
        token = secrets.token_urlsafe(18)
    return GuiServer(
        (host, port),
        AppState(output_dir),
        verbose=verbose,
        token=token,
        data_root=data_root,
        notification=notification,
    )


def launch_asset_analysis_app(
    host: str = '127.0.0.1',
    port: int = 8765,
    output_dir: str | Path | None = None,
    open_browser: bool = True,
    token: str | None = None,
    data_root: str | Path | None = None,
    notification: NotificationConfig | None = None,
) -> None:
    """
    Start the GUI server, open a browser tab, and block until Ctrl+C.

    Args:
        host (str): Interface to bind. Defaults to ``'127.0.0.1'``. A warning
            is logged when binding a non-loopback interface without a token.
        port (int): TCP port. Defaults to ``8765``.
        output_dir (str | Path | None): Where downloads and results are
            written. Defaults to ``./asset_analysis_output``.
        open_browser (bool): Open the app in the default browser shortly
            after start-up. Defaults to ``True``.
        token (str | None): Shared access token; ``'auto'`` generates one.
        data_root (str | Path | None): Restrict all file access to this
            directory.

    Raises:
        SystemExit: With code ``1`` if the port cannot be bound (e.g. another
            instance is already running).

    Example:
        >>> from rapidtools.gui.server import launch_asset_analysis_app
        >>>
        >>> launch_asset_analysis_app(port=9000, open_browser=False)  # doctest: +SKIP
    """
    if host not in ('127.0.0.1', 'localhost', '::1') and not token:
        logger.warning(
            'The GUI is reachable from other machines without an access token. '
            'Add --token auto (or --token <secret>) before sharing it.'
        )
    try:
        server = create_server(
            host=host,
            port=port,
            output_dir=output_dir,
            token=token,
            data_root=data_root,
            notification=notification,
        )
    except OSError as exc:
        logger.error(
            f'Could not start the rapidtools GUI on {host}:{port} ({exc}). '
            'Is another instance already running? Pick another port with --port.'
        )
        raise SystemExit(1) from exc
    url = server.url
    logger.info(f'rapidtools GUI is running at {url} (press Ctrl+C to stop)')
    if server.token:
        logger.info(f'Access token: {server.token}')
        for link in server.share_urls():
            logger.info(f'Share this link with colleagues: {link}')
    if server.api.data_root:
        logger.info(f'File access is limited to {server.api.data_root}')
    if server.state.notifier.email_available:
        logger.info(
            f'Email notifications go through {server.state.notifier.config.smtp_host}'
        )
    if open_browser:
        first = server.share_urls()[-1] if server.token else url
        if server.token:
            first = f'{url}?token={server.token}'
        threading.Timer(0.5, lambda: webbrowser.open(first)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        logger.info('Shutting down the rapidtools GUI.')
    finally:
        server.server_close()


def main(argv: list[str] | None = None) -> int:
    """
    Console-script entry point (``rapidtools-gui``).

    Parses ``--host``, ``--port``, ``--output-dir``, ``--no-browser``,
    ``--token`` (also read from ``RAPIDTOOLS_GUI_TOKEN``) and ``--data-root``,
    then calls :func:`launch_asset_analysis_app`. Setting the
    ``RAPIDTOOLS_GUI_NO_BROWSER`` environment variable implies
    ``--no-browser``.

    Args:
        argv (list[str] | None): Arguments to parse instead of
            ``sys.argv[1:]``.

    Returns:
        int: Process exit code (``0``).

    Example:
        >>> from rapidtools.gui.server import main
        >>>
        >>> main(['--port', '9000', '--no-browser'])  # doctest: +SKIP
        0
    """
    parser = argparse.ArgumentParser(
        prog='rapidtools-gui',
        description=(
            'Detect assets in aerial or street-level imagery and run VLM '
            'inference on them.'
        ),
    )
    parser.add_argument('--host', default='127.0.0.1', help='interface to bind')
    parser.add_argument('--port', type=int, default=8765, help='port to listen on')
    parser.add_argument(
        '--output-dir',
        default=None,
        help='where downloads and results are written '
        '(default: ./asset_analysis_output)',
    )
    parser.add_argument(
        '--no-browser', action='store_true', help='do not open a browser tab'
    )
    parser.add_argument(
        '--token',
        default=os.environ.get('RAPIDTOOLS_GUI_TOKEN'),
        help='shared access token required to use the app; "auto" generates one '
        '(also read from RAPIDTOOLS_GUI_TOKEN)',
    )
    parser.add_argument(
        '--data-root',
        default=None,
        help='limit the file browser and all file paths to this directory',
    )
    notify = parser.add_argument_group(
        'notifications',
        'email users when a long job finishes (webhooks need no setup); '
        'the password is read from RAPIDTOOLS_SMTP_PASSWORD',
    )
    notify.add_argument(
        '--smtp-host', default=None, help='SMTP relay host (or RAPIDTOOLS_SMTP_HOST)'
    )
    notify.add_argument(
        '--smtp-port',
        type=int,
        default=None,
        help='SMTP port (587, or 465 with --smtp-ssl)',
    )
    notify.add_argument(
        '--smtp-user', default=None, help='SMTP login (or RAPIDTOOLS_SMTP_USER)'
    )
    notify.add_argument(
        '--smtp-from', default=None, help='sender address (or RAPIDTOOLS_SMTP_FROM)'
    )
    notify.add_argument(
        '--smtp-ssl', action='store_true', help='use implicit TLS instead of STARTTLS'
    )
    notify.add_argument(
        '--public-url',
        default=None,
        help='link put in notifications when the server sits behind a proxy or tunnel',
    )
    args = parser.parse_args(argv)
    notification = NotificationConfig.from_env(
        smtp_host=args.smtp_host,
        smtp_port=args.smtp_port,
        smtp_user=args.smtp_user,
        smtp_from=args.smtp_from,
        smtp_ssl=args.smtp_ssl,
        public_url=args.public_url,
    )
    if os.environ.get('RAPIDTOOLS_GUI_NO_BROWSER'):
        args.no_browser = True
    # The console script is an application: show library progress on stdout.
    configure_logging()
    launch_asset_analysis_app(
        host=args.host,
        port=args.port,
        output_dir=args.output_dir,
        token=args.token,
        data_root=args.data_root,
        open_browser=not args.no_browser,
        notification=notification,
    )
    return 0


if __name__ == '__main__':  # pragma: no cover
    raise SystemExit(main())
