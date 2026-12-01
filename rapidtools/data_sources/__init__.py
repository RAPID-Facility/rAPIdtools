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

"""
Clients and readers for fetching raw geospatial data and imagery.

This subpackage groups the data-acquisition layer of rapidtools: clients
for external APIs (Mapillary and Google street-level imagery, Bing and
Google aerial tiles - the latter without API keys),
a reader for local orthomosaic GeoTIFFs, a reader for the camera poses of
drone photographs, and Web Mercator tile helpers.

Example:
    >>> from rapidtools.data_sources import OrthomosaicReader, TileUtils
    >>>
    >>> with OrthomosaicReader('path/to/map.tif') as reader:
    ...     bbox = reader.get_mosaic_bbox_wgs84()
    >>> TileUtils.latlon_to_tile(bbox[1], bbox[0], 16)[0] > 0
    True
"""

from .bing_aerial_image_extractor import BingAerialImageExtractor
from .drone_images import (
    DroneCamera,
    read_drone_image,
    read_drone_images,
    read_pose_table,
    read_survey_xmp_tags,
    repair_frame_shift,
    write_pose_metadata,
)
from .google_aerial_image_extractor import GoogleAerialImageExtractor
from .google_streetview import GoogleStreetViewClient, StreetViewPanorama
from .mapillary_client import MapillaryClient
from .mapillary_labels import MapillaryLabels
from .orthomosaic_reader import OrthomosaicReader
from .terrain import TerrainModel, geoid_height
from .tile_utils import TileUtils

# Explicitly define the public API of this module.
__all__ = [
    'BingAerialImageExtractor',
    'DroneCamera',
    'GoogleAerialImageExtractor',
    'GoogleStreetViewClient',
    'MapillaryClient',
    'MapillaryLabels',
    'OrthomosaicReader',
    'StreetViewPanorama',
    'TerrainModel',
    'TileUtils',
    'geoid_height',
    'read_drone_image',
    'read_drone_images',
    'read_pose_table',
    'read_survey_xmp_tags',
    'repair_frame_shift',
    'write_pose_metadata',
]
