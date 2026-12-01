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
# 12-01-2026

"""
Ground elevations for placing assets under a camera.

A perspective photo shows a point of the world at a pixel that depends on
how far below the camera the point is. On flat land one number does for the
whole site; on a hillside the ground under two neighboring houses can differ
by ten meters, which at an oblique view moves a building by its own width in
the photo. :class:`TerrainModel` holds a grid of ground elevations and
answers ``(lon, lat) -> elevation``, so it can be passed wherever a ground
elevation is asked for (for example the ``ground_elevation`` argument of
:class:`~rapidtools.processing.DroneViewSelector`).

Example:
    >>> import numpy as np
    >>> from rapidtools.data_sources import TerrainModel
    >>> slope = np.array([[20.0, 30.0], [0.0, 10.0]])  # rows run north to south
    >>> terrain = TerrainModel(slope, bounds=(-118.0, 34.0, -117.9, 34.1))
    >>> round(terrain(-117.95, 34.05), 6)
    15.0
"""

from __future__ import annotations

import io
import logging
import math
from collections.abc import Iterable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import requests
from PIL import Image

logger = logging.getLogger(__name__)

#: USGS 3D Elevation Program image service (bare-earth elevations, NAVD 88).
USGS_3DEP_URL = (
    'https://elevation.nationalmap.gov/arcgis/rest/services/'
    '3DEPElevation/ImageServer/exportImage'
)
#: NOAA geoid height service (GEOID18, conterminous United States).
NOAA_GEOID_URL = 'https://geodesy.noaa.gov/api/geoid/ght'
#: Largest raster side requested from the image service in one call.
_MAX_REQUEST_PX = 4000
_METERS_PER_DEGREE = 111_320.0


class TerrainModel:
    """
    Ground elevations on a regular longitude/latitude grid.

    Args:
        elevations (numpy.ndarray):
            ``rows x columns`` elevations in meters, first row at the north
            edge and first column at the west edge (the layout of a
            north-up raster). Cell centers are sampled.
        bounds (Sequence[float]):
            ``(west, south, east, north)`` of the grid's outer edges in
            degrees.
        vertical_offset_m (float):
            Added to every elevation returned, to bring the grid into the
            vertical datum of the camera altitudes. Defaults to 0.

    Example:
        >>> import numpy as np
        >>> terrain = TerrainModel(
        ...     np.full((4, 4), 250.0), bounds=(-118.58, 34.07, -118.57, 34.08)
        ... )
        >>> terrain(-118.575, 34.075)
        250.0
        >>> terrain.sample([-118.575, -118.571], [34.075, 34.071]).tolist()
        [250.0, 250.0]
    """

    def __init__(
        self,
        elevations: np.ndarray,
        bounds: Sequence[float],
        vertical_offset_m: float = 0.0,
    ) -> None:
        grid = np.asarray(elevations, dtype=float)
        if grid.ndim != 2 or not grid.size:
            raise ValueError('elevations must be a non-empty 2-D array.')
        west, south, east, north = (float(v) for v in bounds)
        if east <= west or north <= south:
            raise ValueError('bounds must be (west, south, east, north).')
        if np.isnan(grid).any():
            # Holes (water, no-data) take the median so a lookup never fails.
            grid = np.where(np.isnan(grid), np.nanmedian(grid), grid)
        self.elevations = grid
        self.bounds = (west, south, east, north)
        self.vertical_offset_m = float(vertical_offset_m)

    # ------------------------------------------------------------- lookups
    def sample(self, lons: Any, lats: Any) -> np.ndarray:
        """
        Elevations at many points (bilinear interpolation).

        Points outside the grid take the elevation of the nearest edge.

        Args:
            lons: Longitudes in degrees.
            lats: Latitudes in degrees, same shape.

        Returns:
            numpy.ndarray: Elevations in meters, in the shape of the input.

        Example:
            >>> import numpy as np
            >>> ramp = np.array([[0.0, 10.0], [0.0, 10.0]])
            >>> terrain = TerrainModel(ramp, bounds=(0.0, 0.0, 2.0, 2.0))
            >>> terrain.sample([0.5, 1.0, 1.5], [1.0, 1.0, 1.0]).tolist()
            [0.0, 5.0, 10.0]
        """
        west, south, east, north = self.bounds
        rows, columns = self.elevations.shape
        x = (np.asarray(lons, dtype=float) - west) / (east - west) * columns - 0.5
        y = (north - np.asarray(lats, dtype=float)) / (north - south) * rows - 0.5
        x = np.clip(x, 0.0, columns - 1.0)
        y = np.clip(y, 0.0, rows - 1.0)
        x0 = np.minimum(np.floor(x).astype(int), max(columns - 2, 0))
        y0 = np.minimum(np.floor(y).astype(int), max(rows - 2, 0))
        x1 = np.minimum(x0 + 1, columns - 1)
        y1 = np.minimum(y0 + 1, rows - 1)
        fx, fy = x - x0, y - y0
        grid = self.elevations
        top = grid[y0, x0] * (1 - fx) + grid[y0, x1] * fx
        bottom = grid[y1, x0] * (1 - fx) + grid[y1, x1] * fx
        return top * (1 - fy) + bottom * fy + self.vertical_offset_m

    def __call__(self, lon: float, lat: float) -> float:
        """Elevation at one point, in meters."""
        return float(self.sample(lon, lat))

    def footprint_elevation(self, geometry: Any, statistic: str = 'median') -> float:
        """
        Ground elevation under a footprint.

        The ground under a building on a slope is not one number. The
        median of the elevations along the outline is a base that keeps the
        footprint centered on the building in a photo; ``'min'`` gives the
        downhill corner, where the tallest wall stands.

        Args:
            geometry: A shapely geometry in longitude/latitude.
            statistic: ``'median'`` (default), ``'min'``, ``'max'`` or
                ``'mean'`` over the outline vertices and the centroid.

        Returns:
            float: Elevation in meters.

        Example:
            >>> import numpy as np
            >>> from shapely.geometry import box
            >>> ramp = np.array([[0.0, 10.0], [0.0, 10.0]])
            >>> terrain = TerrainModel(ramp, bounds=(0.0, 0.0, 2.0, 2.0))
            >>> terrain.footprint_elevation(box(0.5, 0.5, 1.5, 1.5), 'min')
            0.0
        """
        if statistic not in ('median', 'min', 'max', 'mean'):
            raise ValueError("statistic must be 'median', 'min', 'max' or 'mean'.")
        outline = getattr(geometry, 'exterior', None)
        if outline is None and geometry.geom_type in ('Point', 'LineString'):
            outline = geometry
        if outline is None:
            outline = getattr(geometry.convex_hull, 'exterior', geometry.centroid)
        points = [(x, y) for x, y, *_ in outline.coords]
        if len(points) > 1 and points[0] == points[-1]:
            points.pop()  # a closed ring repeats its first vertex
        center = geometry.centroid
        points.append((center.x, center.y))
        lons, lats = zip(*points, strict=True)
        values = self.sample(lons, lats)
        if statistic == 'median':
            return float(np.median(values))
        if statistic == 'min':
            return float(values.min())
        if statistic == 'max':
            return float(values.max())
        return float(values.mean())

    def assign(
        self,
        assets: Iterable[Any],
        attribute: str = 'ground_elevation_m',
        statistic: str = 'median',
    ) -> None:
        """
        Write the ground elevation under every asset to an attribute.

        Args:
            assets: Assets with a geometry (a collection or any iterable).
            attribute: Attribute to write. Defaults to
                ``'ground_elevation_m'``.
            statistic: See :meth:`footprint_elevation`.

        Example:
            >>> terrain.assign(buildings)  # doctest: +SKIP
            >>> buildings[0].attributes['ground_elevation_m']  # doctest: +SKIP
            281.4
        """
        for asset in assets:
            if asset.geometry is None or asset.geometry.is_empty:
                continue
            asset.attributes[attribute] = round(
                self.footprint_elevation(asset.geometry, statistic), 2
            )

    # -------------------------------------------------------------- sources
    @classmethod
    def from_usgs(
        cls,
        bounds: Sequence[float],
        resolution_m: float = 2.0,
        cache_path: str | Path | None = None,
        timeout_s: float = 180.0,
    ) -> TerrainModel:
        """
        Bare-earth elevations from the USGS 3D Elevation Program.

        Covers the United States; no key is needed. Elevations are heights
        above sea level (NAVD 88), from lidar at 1 m where it has been flown
        and coarser products elsewhere.

        Args:
            bounds: ``(west, south, east, north)`` in degrees.
            resolution_m: Cell size requested. Defaults to 2.
            cache_path: An ``.npz`` file to keep the grid in. When it exists
                and covers ``bounds`` it is read instead of downloading.
            timeout_s: Time allowed for the download.

        Returns:
            TerrainModel: The grid over ``bounds``.

        Example:
            >>> terrain = TerrainModel.from_usgs(
            ...     (-118.574, 34.0735, -118.5545, 34.082)
            ... )  # doctest: +SKIP
            >>> round(terrain(-118.5716, 34.0784))  # doctest: +SKIP
            277
        """
        west, south, east, north = (float(v) for v in bounds)
        if cache_path is not None and Path(cache_path).exists():
            cached = cls.load(cache_path)
            c_west, c_south, c_east, c_north = cached.bounds
            if (
                c_west <= west + 1e-9
                and c_south <= south + 1e-9
                and c_east >= east - 1e-9
                and c_north >= north - 1e-9
            ):
                return cached
        mid_lat = math.radians((south + north) / 2)
        width_m = (east - west) * _METERS_PER_DEGREE * math.cos(mid_lat)
        height_m = (north - south) * _METERS_PER_DEGREE
        columns = max(2, int(math.ceil(width_m / resolution_m)))
        rows = max(2, int(math.ceil(height_m / resolution_m)))
        grid = np.empty((rows, columns), dtype=np.float32)
        for row0 in range(0, rows, _MAX_REQUEST_PX):
            for col0 in range(0, columns, _MAX_REQUEST_PX):
                n_rows = min(_MAX_REQUEST_PX, rows - row0)
                n_cols = min(_MAX_REQUEST_PX, columns - col0)
                tile_west = west + (east - west) * col0 / columns
                tile_east = west + (east - west) * (col0 + n_cols) / columns
                tile_north = north - (north - south) * row0 / rows
                tile_south = north - (north - south) * (row0 + n_rows) / rows
                query: dict[str, str] = {
                    'bbox': f'{tile_west},{tile_south},{tile_east},{tile_north}',
                    'bboxSR': '4326',
                    'imageSR': '4326',
                    'size': f'{n_cols},{n_rows}',
                    'format': 'tiff',
                    'pixelType': 'F32',
                    'interpolation': 'RSP_BilinearInterpolation',
                    'f': 'image',
                }
                reply = requests.get(USGS_3DEP_URL, params=query, timeout=timeout_s)
                reply.raise_for_status()
                with Image.open(io.BytesIO(reply.content)) as tile:
                    values = np.asarray(tile, dtype=np.float32)
                if values.shape != (n_rows, n_cols):
                    raise ValueError(
                        'The USGS elevation service returned a raster of '
                        f'{values.shape}, expected {(n_rows, n_cols)}.'
                    )
                grid[row0 : row0 + n_rows, col0 : col0 + n_cols] = values
        # The service marks cells without data with a large negative number.
        grid = np.where(grid < -1000.0, np.nan, grid)
        if np.isnan(grid).all():
            raise ValueError('The USGS elevation service has no data for these bounds.')
        terrain = cls(grid, (west, south, east, north))
        if cache_path is not None:
            terrain.save(cache_path)
        return terrain

    @classmethod
    def from_geotiff(cls, path: str | Path, band: int = 1) -> TerrainModel:
        """
        Elevations from a GeoTIFF (a DEM from a lidar or photogrammetry
        survey, for example).

        The raster is reprojected to longitude/latitude when it is in
        another coordinate system.

        Args:
            path: The raster.
            band: Band holding the elevations. Defaults to 1.

        Returns:
            TerrainModel: The grid over the raster's extent.

        Example:
            >>> terrain = TerrainModel.from_geotiff('site_dem.tif')  # doctest: +SKIP
        """
        import rasterio
        from rasterio.warp import Resampling, calculate_default_transform, reproject

        with rasterio.open(path) as source:
            nodata = source.nodata
            if source.crs is None or source.crs.to_epsg() == 4326:
                values = source.read(band).astype(float)
                bounds = source.bounds
            else:
                transform, width, height = calculate_default_transform(
                    source.crs, 'EPSG:4326', source.width, source.height, *source.bounds
                )
                values = np.full((height, width), np.nan)
                reproject(
                    rasterio.band(source, band),
                    values,
                    dst_transform=transform,
                    dst_crs='EPSG:4326',
                    dst_nodata=np.nan,
                    resampling=Resampling.bilinear,
                )
                bounds = rasterio.transform.array_bounds(height, width, transform)
                bounds = rasterio.coords.BoundingBox(*bounds)
        if nodata is not None:
            values = np.where(values == nodata, np.nan, values)
        return cls(values, (bounds.left, bounds.bottom, bounds.right, bounds.top))

    # ---------------------------------------------------------------- files
    def save(self, path: str | Path) -> Path:
        """
        Write the grid to an ``.npz`` file (read back with :meth:`load`).

        Example:
            >>> terrain.save('terrain.npz')  # doctest: +SKIP
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            path,
            elevations=self.elevations.astype(np.float32),
            bounds=np.asarray(self.bounds),
            vertical_offset_m=self.vertical_offset_m,
        )
        return path

    @classmethod
    def load(cls, path: str | Path) -> TerrainModel:
        """Read a grid written by :meth:`save`."""
        with np.load(path) as data:
            return cls(
                data['elevations'], data['bounds'], float(data['vertical_offset_m'])
            )


def geoid_height(lon: float, lat: float, timeout_s: float = 60.0) -> float:
    """
    Height of the geoid above the ellipsoid, from the NOAA GEOID18 service.

    GPS receivers measure heights above the ellipsoid; maps and elevation
    models use heights above sea level. The two differ by the geoid height
    (about -35 m in Los Angeles). A camera logger that records ellipsoidal
    heights needs this value as ``geoid_height_m`` when its photos are read.
    Covers the conterminous United States.

    Args:
        lon: Longitude in degrees.
        lat: Latitude in degrees.
        timeout_s: Time allowed for the request.

    Returns:
        float: Geoid height in meters.

    Example:
        >>> geoid_height(-118.57, 34.079)  # doctest: +SKIP
        -35.137
    """
    reply = requests.get(
        NOAA_GEOID_URL, params={'lat': lat, 'lon': lon}, timeout=timeout_s
    )
    reply.raise_for_status()
    return float(reply.json()['geoidHeight'])
