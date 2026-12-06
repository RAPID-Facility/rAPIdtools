"""Tests for sorting a folder of imagery into orthomosaics and drone photos."""

from pathlib import Path

import numpy as np
import pytest
import rasterio
from PIL import Image
from rasterio.transform import from_origin

from rapidtools.data_sources.drone_images import DroneCamera, write_pose_metadata
from rapidtools.gui.inventory import (
    is_orthomosaic,
    read_drone_folder,
    scan_imagery_folder,
)


def write_orthomosaic(path: Path, size: int = 32) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    with rasterio.open(
        path,
        'w',
        driver='GTiff',
        width=size,
        height=size,
        count=3,
        dtype='uint8',
        crs='EPSG:32611',
        transform=from_origin(395000.0, 3783000.0, 0.5, 0.5),
    ) as dst:
        dst.write(np.full((3, size, size), 90, dtype=np.uint8))
    return path


def write_drone_photos(folder: Path, count: int, pitch: float = -45.0) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        camera = DroneCamera(
            image_id=f'DJI_{i:04d}',
            lon=-118.14 + 0.0002 * i,
            lat=34.186,
            elevation_m=80.0,
            yaw_deg=90.0,
            pitch_deg=pitch,
            width=64,
            height=48,
            focal_px=60.0,
            relative_altitude_m=80.0,
        )
        write_pose_metadata(
            Image.new('RGB', (64, 48), 'gray'), folder / f'DJI_{i:04d}.JPG', camera
        )


def write_plain_photos(folder: Path, count: int) -> None:
    folder.mkdir(parents=True, exist_ok=True)
    for i in range(count):
        Image.new('RGB', (40, 30), 'green').save(folder / f'IMG_{i}.jpg')


@pytest.fixture
def deployment(tmp_path) -> Path:
    root = tmp_path / 'deployment'
    write_orthomosaic(root / 'ortho' / 'small.tif', size=16)
    write_orthomosaic(root / 'ortho' / 'large.tif', size=64)
    write_drone_photos(root / 'obliques' / 'flight_a', 5)
    write_drone_photos(root / 'obliques' / 'flight_b', 4)
    write_plain_photos(root / 'phone', 3)
    # A TIFF that is a picture, not a map, and a hidden folder:
    Image.new('RGB', (20, 20)).save(root / 'phone' / 'scan.tif')
    write_drone_photos(root / '.trash', 2)
    (root / 'notes.txt').write_text('not imagery')
    return root


def test_scan_sorts_a_mixed_folder(deployment):
    found = scan_imagery_folder(deployment)
    assert found['root'] == str(deployment.resolve())
    # Largest orthomosaic first; the plain TIFF is not one:
    assert [o['name'] for o in found['orthomosaics']] == ['large.tif', 'small.tif']
    assert found['orthomosaics'][0]['width'] == 64
    drone = found['drone']
    assert drone['count'] == 9 and drone['oblique'] is True
    assert drone['pitch_deg'] == -45.0
    assert drone['folder'] == str((deployment / 'obliques').resolve())
    assert sorted(Path(f['path']).name for f in drone['folders']) == [
        'flight_a',
        'flight_b',
    ]
    west, south, east, north = drone['bounds']
    assert west == pytest.approx(-118.14) and east == pytest.approx(-118.1392)
    assert south == pytest.approx(34.186) and north == pytest.approx(34.186)
    assert found['other'] == 4  # three phone photos and the plain TIFF


def test_scan_tells_nadir_from_oblique_and_handles_one_kind(tmp_path):
    write_drone_photos(tmp_path / 'nadir', 3, pitch=-90.0)
    found = scan_imagery_folder(tmp_path / 'nadir')
    assert found['orthomosaics'] == [] and found['other'] == 0
    assert found['drone']['oblique'] is False
    assert found['drone']['folder'] == str((tmp_path / 'nadir').resolve())

    write_plain_photos(tmp_path / 'phone', 2)
    found = scan_imagery_folder(tmp_path / 'phone')
    assert found['drone'] is None and found['other'] == 2

    (tmp_path / 'empty').mkdir()
    assert scan_imagery_folder(tmp_path / 'empty') == {
        'root': str((tmp_path / 'empty').resolve()),
        'orthomosaics': [],
        'drone': None,
        'other': 0,
    }
    with pytest.raises(NotADirectoryError):
        scan_imagery_folder(tmp_path / 'missing')


def test_is_orthomosaic(tmp_path):
    assert is_orthomosaic(write_orthomosaic(tmp_path / 'map.tif'))
    Image.new('RGB', (8, 8)).save(tmp_path / 'picture.tif')
    assert not is_orthomosaic(tmp_path / 'picture.tif')
    (tmp_path / 'broken.tif').write_bytes(b'not a tiff')
    assert not is_orthomosaic(tmp_path / 'broken.tif')
    assert not is_orthomosaic(tmp_path / 'photo.jpg')


def test_read_drone_folder_leaves_out_everything_else(deployment, tmp_path):
    cameras = read_drone_folder(deployment)
    assert len(cameras) == 9
    assert {c.properties['pose_source'] for c in cameras} == {'gimbal'}
    assert all(
        'phone' not in str(c.path) and 'ortho' not in str(c.path) for c in cameras
    )
    with pytest.raises(ValueError, match='No drone photos'):
        read_drone_folder(deployment / 'phone')
