"""Tests for ground elevation grids (rapidtools.data_sources.terrain)."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image
from shapely.geometry import LineString, Point, box

from rapidtools.core import PhysicalAsset
from rapidtools.data_sources import TerrainModel, geoid_height
from rapidtools.data_sources import terrain as terrain_module
from rapidtools.processing import DroneViewSelector

BOUNDS = (-118.0, 34.0, -117.98, 34.01)


def ramp() -> TerrainModel:
    """Ground rising 1 m per column to the east and 10 m per row to the north."""
    rows, columns = np.mgrid[0:5, 0:20]
    return TerrainModel(100.0 + columns + 10.0 * (4 - rows), BOUNDS)


def tiff_bytes(values: np.ndarray) -> bytes:
    buffer = io.BytesIO()
    Image.fromarray(values.astype(np.float32), mode='F').save(buffer, 'TIFF')
    return buffer.getvalue()


def test_lookup_interpolates_between_cell_centers_and_clamps_outside():
    terrain = ramp()
    west, south, east, north = BOUNDS
    cell_x, cell_y = (east - west) / 20, (north - south) / 5
    # Center of the south-west cell, then half a cell east and north of it.
    assert terrain(west + cell_x / 2, south + cell_y / 2) == pytest.approx(100.0)
    assert terrain(west + cell_x, south + cell_y) == pytest.approx(105.5)
    values = terrain.sample(
        [west + cell_x / 2, east - cell_x / 2], [north - cell_y / 2] * 2
    )
    assert values.tolist() == pytest.approx([140.0, 159.0])
    assert terrain(west - 1.0, south - 1.0) == pytest.approx(100.0)  # clamped
    shifted = TerrainModel(terrain.elevations, BOUNDS, vertical_offset_m=-35.0)
    assert shifted(west - 1.0, south - 1.0) == pytest.approx(65.0)


def test_invalid_grids_and_holes():
    with pytest.raises(ValueError, match='2-D'):
        TerrainModel(np.zeros(4), BOUNDS)
    with pytest.raises(ValueError, match='bounds'):
        TerrainModel(np.zeros((2, 2)), (1.0, 0.0, 0.0, 1.0))
    holed = TerrainModel(np.array([[10.0, np.nan], [10.0, 30.0]]), BOUNDS)
    assert holed.elevations[0, 1] == 10.0  # the median fills the hole


def test_footprint_elevation_and_assign():
    terrain = ramp()
    west, south, east, north = BOUNDS
    footprint = box(west + 0.004, south + 0.003, west + 0.012, south + 0.007)
    low = terrain.footprint_elevation(footprint, 'min')
    high = terrain.footprint_elevation(footprint, 'max')
    middle = terrain.footprint_elevation(footprint)
    assert low < middle < high
    assert middle == pytest.approx(terrain(footprint.centroid.x, footprint.centroid.y))
    assert terrain.footprint_elevation(Point(west, south)) == pytest.approx(100.0)
    line = LineString([(west, south), (east, south)])
    assert terrain.footprint_elevation(line, 'mean') > 100.0
    with pytest.raises(ValueError, match='statistic'):
        terrain.footprint_elevation(footprint, 'mode')
    assets = [
        PhysicalAsset(id='a', geometry=footprint, attributes={}),
        PhysicalAsset(id='empty', geometry=Point(), attributes={}),
    ]
    terrain.assign(assets, statistic='min')
    assert assets[0].attributes['ground_elevation_m'] == pytest.approx(low, abs=0.01)
    assert 'ground_elevation_m' not in assets[1].attributes
    # A terrain model is a ground elevation source for view selection.
    selector = DroneViewSelector([], ground_elevation=terrain)
    assert selector.asset_ground(assets[0]) == pytest.approx(middle)


def test_save_and_load_round_trip(tmp_path):
    terrain = TerrainModel(ramp().elevations, BOUNDS, vertical_offset_m=2.5)
    restored = TerrainModel.load(terrain.save(tmp_path / 'nested' / 'terrain.npz'))
    assert restored.bounds == terrain.bounds and restored.vertical_offset_m == 2.5
    assert np.allclose(restored.elevations, terrain.elevations)


def test_from_usgs_requests_tiles_and_caches(tmp_path, requests_mock, monkeypatch):
    monkeypatch.setattr(terrain_module, '_MAX_REQUEST_PX', 8)

    def reply(request, context):
        columns, rows = (int(v) for v in request.qs['size'][0].split(','))
        tile_west = float(request.qs['bbox'][0].split(',')[0])
        values = np.full((rows, columns), 200.0 + (tile_west - BOUNDS[0]) * 1e4)
        values[0, 0] = -3.4e38  # the service's no-data value
        return tiff_bytes(values)

    mock = requests_mock.get(terrain_module.USGS_3DEP_URL, content=reply)
    bounds = (BOUNDS[0], BOUNDS[1], BOUNDS[0] + 0.00012, BOUNDS[1] + 0.00006)
    cache = tmp_path / 'terrain.npz'
    terrain = TerrainModel.from_usgs(bounds, resolution_m=1.0, cache_path=cache)
    rows, columns = terrain.elevations.shape
    assert (rows, columns) == (7, 12) and mock.call_count == 2  # two tiles wide
    assert terrain.elevations[3, 2] == pytest.approx(200.0)
    assert terrain.elevations[3, 10] > 200.5  # from the second tile
    assert not np.isnan(terrain.elevations).any()  # no-data cells were filled
    assert mock.last_request.qs['pixeltype'] == ['f32']
    # A cached grid that covers the bounds is reused; a larger area is not.
    again = TerrainModel.from_usgs(bounds, resolution_m=1.0, cache_path=cache)
    assert mock.call_count == 2 and np.allclose(again.elevations, terrain.elevations)
    wider = (bounds[0], bounds[1], bounds[2] + 0.0001, bounds[3])
    TerrainModel.from_usgs(wider, resolution_m=1.0, cache_path=cache)
    assert mock.call_count > 2


def test_from_usgs_rejects_wrong_or_empty_rasters(requests_mock):
    bounds = (BOUNDS[0], BOUNDS[1], BOUNDS[0] + 0.00005, BOUNDS[1] + 0.00005)
    requests_mock.get(terrain_module.USGS_3DEP_URL, content=tiff_bytes(np.ones((2, 2))))
    with pytest.raises(ValueError, match='expected'):
        TerrainModel.from_usgs(bounds, resolution_m=1.0)
    requests_mock.get(
        terrain_module.USGS_3DEP_URL, content=tiff_bytes(np.full((6, 5), -3.4e38))
    )
    with pytest.raises(ValueError, match='no data'):
        TerrainModel.from_usgs(bounds, resolution_m=1.0)


def test_from_geotiff_reads_and_reprojects(tmp_path):
    import rasterio
    from rasterio.transform import from_origin

    values = np.arange(12, dtype=np.float32).reshape(3, 4) + 50
    values[0, 0] = -9999
    path = tmp_path / 'dem.tif'
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        width=4,
        height=3,
        count=1,
        dtype='float32',
        crs='EPSG:4326',
        transform=from_origin(-118.0, 34.003, 0.001, 0.001),
        nodata=-9999,
    ) as raster:
        raster.write(values, 1)
    terrain = TerrainModel.from_geotiff(path)
    assert terrain.bounds == pytest.approx((-118.0, 34.0, -117.996, 34.003))
    assert terrain(-117.9965, 34.0005) == pytest.approx(61.0)
    assert terrain.elevations[0, 0] > 0  # the no-data cell was filled
    projected = tmp_path / 'dem_utm.tif'
    with rasterio.open(
        projected,
        'w',
        driver='GTiff',
        width=40,
        height=30,
        count=1,
        dtype='float32',
        crs='EPSG:32611',
        transform=from_origin(361000.0, 3763000.0, 10.0, 10.0),
    ) as raster:
        raster.write(np.full((30, 40), 123.0, dtype=np.float32), 1)
    flat = TerrainModel.from_geotiff(projected)
    west, south, east, north = flat.bounds
    assert -118.6 < west < east < -118.4 and 33.9 < south < north < 34.1
    assert flat((west + east) / 2, (south + north) / 2) == pytest.approx(123.0)


def test_geoid_height_asks_noaa(requests_mock):
    mock = requests_mock.get(
        terrain_module.NOAA_GEOID_URL, json={'geoidHeight': -35.137, 'error': 0.03}
    )
    assert geoid_height(-118.57, 34.079) == -35.137
    assert mock.last_request.qs == {'lat': ['34.079'], 'lon': ['-118.57']}
