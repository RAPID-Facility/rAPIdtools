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
# 12-06-2026

"""
Sorting a folder of imagery into what the GUI can work with.

A deployment folder usually holds more than one kind of imagery: one or more
orthomosaics, the oblique or nadir drone photos they were made from, and
photos of other kinds. :func:`scan_imagery_folder` walks such a folder and
reports what is in it, so that the interface can offer the orthomosaics for
detection and aerial crops, and the drone photos as imagery for analysis.

A file is an orthomosaic when it is a georeferenced TIFF. A photo is a drone
photo when its metadata holds the pose of the camera (the gimbal block a DJI
aircraft writes, the tags of a survey camera's PPK logger, or a flight yaw);
a position alone, as a phone or a street camera records, is not enough.
Folders are judged from a few of their photos, so a survey of tens of
thousands of photos is sorted in seconds.

Example:
    >>> from rapidtools.gui.inventory import scan_imagery_folder
    >>> found = scan_imagery_folder('deployment/')  # doctest: +SKIP
    >>> [o['name'] for o in found['orthomosaics']]  # doctest: +SKIP
    ['site_ortho.tif']
    >>> found['drone']['count'], found['drone']['oblique']  # doctest: +SKIP
    (1840, True)
"""

from __future__ import annotations

import logging
import os
import statistics
import warnings
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

#: Extensions of files that can be an orthomosaic.
ORTHO_SUFFIXES = ('.tif', '.tiff')
#: Where a drone photo's orientation can come from; other photos carry at
#: most a position and a compass direction.
DRONE_POSE_SOURCES = ('gimbal', 'pix4d_camera', 'flight_yaw', 'sidecar')
#: Photos read per folder to tell what the folder holds and where it was shot.
SAMPLES_PER_FOLDER = 12
#: A lens tilted up from straight down by more than this is an oblique view.
OBLIQUE_PITCH_DEG = -80.0


def is_orthomosaic(path: str | Path) -> bool:
    """
    Tell whether a file is a georeferenced raster.

    Args:
        path (str | Path): The file.

    Returns:
        bool: ``True`` for a TIFF that carries a coordinate system or a
        geotransform; ``False`` for a photograph or an unreadable file.

    Example:
        >>> from rapidtools.gui.inventory import is_orthomosaic
        >>> is_orthomosaic('photo.jpg')
        False
    """
    path = Path(path)
    if path.suffix.lower() not in ORTHO_SUFFIXES:
        return False
    import rasterio
    from rasterio.errors import NotGeoreferencedWarning

    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', NotGeoreferencedWarning)
            with rasterio.open(path) as src:
                return src.crs is not None or not src.transform.is_identity
    except Exception:  # noqa: BLE001 - not a raster rasterio can read
        return False


def _photo_files(folder: Path) -> dict[Path, list[Path]]:
    """Return the image files below ``folder``, grouped by their folder."""
    from rapidtools.data_sources.drone_images import IMAGE_SUFFIXES

    groups: dict[Path, list[Path]] = {}
    for root, dirs, files in os.walk(folder):
        dirs[:] = sorted(d for d in dirs if not d.startswith('.'))
        names = sorted(
            f
            for f in files
            if not f.startswith('.') and f.lower().endswith(IMAGE_SUFFIXES)
        )
        if names:
            groups[Path(root)] = [Path(root) / name for name in names]
    return groups


def _evenly(items: list[Path], count: int) -> list[Path]:
    """Return up to ``count`` items spread over the whole list."""
    if len(items) <= count:
        return list(items)
    step = (len(items) - 1) / (count - 1)
    return [items[round(i * step)] for i in range(count)]


def _drone_pose(path: Path):
    """Return the camera of a drone photo, or ``None`` for any other photo."""
    from rapidtools.data_sources.drone_images import read_drone_image

    previous = logging.getLogger('rapidtools.data_sources.drone_images').level
    # Photos without a pose are expected here and not worth a warning each:
    logging.getLogger('rapidtools.data_sources.drone_images').setLevel(logging.ERROR)
    try:
        camera = read_drone_image(path)
    except Exception:  # noqa: BLE001 - an unreadable file is not a drone photo
        camera = None
    finally:
        logging.getLogger('rapidtools.data_sources.drone_images').setLevel(previous)
    if camera is None:
        return None
    if camera.properties.get('pose_source') not in DRONE_POSE_SOURCES:
        return None
    return camera


def scan_imagery_folder(folder: str | Path) -> dict[str, Any]:
    """
    Sort the imagery in a folder (and its sub-folders) by kind.

    Args:
        folder (str | Path): The folder to look through.

    Returns:
        dict[str, Any]:
            ``root``, the folder; ``orthomosaics``, a list of ``{'path',
            'name', 'size', 'width', 'height'}`` for every georeferenced
            TIFF, largest first; ``drone``, ``None`` or ``{'folder',
            'folders', 'count', 'oblique', 'pitch_deg', 'bounds'}`` for the
            drone photos (``folder`` is the one folder that holds them all,
            ``pitch_deg`` the typical lens pitch with ``-90`` straight down,
            ``bounds`` the west, south, east and north limits of the camera
            positions that were read); and ``other``, the number of photos
            that are neither.

    Raises:
        NotADirectoryError: If ``folder`` is not a folder.

    Example:
        >>> import tempfile
        >>> from rapidtools.gui.inventory import scan_imagery_folder
        >>> with tempfile.TemporaryDirectory() as empty:
        ...     found = scan_imagery_folder(empty)
        >>> found['orthomosaics'], found['drone'], found['other']
        ([], None, 0)
    """
    folder = Path(folder).expanduser().resolve()
    if not folder.is_dir():
        raise NotADirectoryError(f'Not a folder: {folder}')
    orthomosaics: list[dict[str, Any]] = []
    drone_folders: list[dict[str, Any]] = []
    other = 0
    pitches: list[float] = []
    lons: list[float] = []
    lats: list[float] = []
    for directory, files in _photo_files(folder).items():
        photos = []
        for path in files:
            if path.suffix.lower() in ORTHO_SUFFIXES and is_orthomosaic(path):
                orthomosaics.append(_describe_raster(path))
            else:
                photos.append(path)
        if not photos:
            continue
        cameras = [_drone_pose(path) for path in _evenly(photos, SAMPLES_PER_FOLDER)]
        found = [camera for camera in cameras if camera is not None]
        if len(found) * 2 <= len(cameras):
            other += len(photos)
            continue
        drone_folders.append({'path': str(directory), 'count': len(photos)})
        pitches.extend(camera.pitch_deg for camera in found)
        lons.extend(camera.lon for camera in found)
        lats.extend(camera.lat for camera in found)
    orthomosaics.sort(key=lambda item: -item['size'])
    drone = None
    if drone_folders:
        paths = [item['path'] for item in drone_folders]
        pitch = statistics.median(pitches)
        drone = {
            'folder': os.path.commonpath(paths),
            'folders': drone_folders,
            'count': sum(item['count'] for item in drone_folders),
            'oblique': pitch > OBLIQUE_PITCH_DEG,
            'pitch_deg': round(pitch, 1),
            'bounds': [min(lons), min(lats), max(lons), max(lats)],
        }
    return {
        'root': str(folder),
        'orthomosaics': orthomosaics,
        'drone': drone,
        'other': other,
    }


def _describe_raster(path: Path) -> dict[str, Any]:
    """Return the name, size and pixel dimensions of an orthomosaic."""
    import rasterio

    with rasterio.open(path) as src:
        width, height = src.width, src.height
    return {
        'path': str(path),
        'name': path.name,
        'size': path.stat().st_size,
        'width': width,
        'height': height,
    }


def read_drone_folder(folder: str | Path) -> list:
    """
    Read the cameras of the drone photos in a folder that may hold more.

    Orthomosaics and photos without a camera pose (see the module notes)
    that sit in the same folder tree are left out, so a deployment folder
    can be handed over as it is.

    Args:
        folder (str | Path): Folder of photos, searched with its sub-folders.

    Returns:
        list[DroneCamera]: The cameras of the drone photos.

    Raises:
        ValueError: If the folder holds no drone photo.

    Example:
        >>> from rapidtools.gui.inventory import read_drone_folder
        >>> cameras = read_drone_folder('deployment/')  # doctest: +SKIP
        >>> cameras[0].properties['pose_source']  # doctest: +SKIP
        'gimbal'
    """
    from rapidtools.data_sources import read_drone_images

    folder = Path(folder)
    files = [
        path
        for group in _photo_files(folder).values()
        for path in group
        if not (path.suffix.lower() in ORTHO_SUFFIXES and is_orthomosaic(path))
    ]
    cameras = [
        camera
        for camera in (read_drone_images(files) if files else [])
        if camera.properties.get('pose_source') in DRONE_POSE_SOURCES
    ]
    if not cameras:
        raise ValueError(f'No drone photos with a camera pose were found in {folder}.')
    return cameras
