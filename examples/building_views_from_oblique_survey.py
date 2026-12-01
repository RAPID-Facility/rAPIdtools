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
#
# Last updated:
# 12-01-2026

"""
Every side of every building from an oblique drone survey.

A survey flown with a tilted camera in several directions photographs each
building from all around. This example turns such a survey into a set of
crops per building that together show its whole exterior (the roof and each
side) at the best resolution the flight offers:

1. Read the camera poses from the photos. Survey cameras tagged by a PPK
   logger (Pix4D-style ``Camera`` tags) are read like DJI photos, and
   sessions in which the logger wrote the poses a frame off are re-paired.
2. Detect building footprints in Bing imagery of the surveyed area.
3. Fetch the ground elevations of the area from the USGS.
4. ``DroneImageExtractor`` picks the photos of each building, corrects each
   photo's remaining pose error against the buildings SAM 3 sees in it, and
   crops the photos around the building.
5. Outputs: the crops, a GeoJSON with the resolution reached on every side
   of every building, a GeoJSON of the walls the flight did not capture,
   and contact sheets.

It was written for a survey of Pacific Palisades after the January 2025
fire: 3,274 photos from a Sony ILX-LR1 on a WISPR SkyScout, 80 m above the
ground with the camera 30 degrees off straight down. Point ``FLIGHT_DIR``
at any folder of photos that carry their poses. Steps 2 and 4 need a GPU;
the whole run takes about an hour on that survey.
"""

from __future__ import annotations

import logging
from pathlib import Path

from PIL import Image, ImageDraw

import rapidtools as rt
from rapidtools.data_sources import TerrainModel, read_drone_images

FLIGHT_DIR = Path('survey_photos')  # may hold one sub-folder per flight
OUTPUT_DIR = Path('out/oblique_survey')
# Longer side of the saved crops in pixels. A house in a 60-megapixel photo
# is 2,000 to 4,000 pixels across; None keeps all of them.
MAX_CROP_PX = 2048
# Set to a number to stop after that many buildings on a first run.
MAX_BUILDINGS = None
N_CONTACT_SHEETS = 12

logging.basicConfig(level=logging.INFO, format='%(message)s')
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# --------------------------------------------------------------- Step 1
# Photos looking at the horizon (taken on the ground before take-off) show
# no building from above and are left out.
cameras = [c for c in read_drone_images(FLIGHT_DIR) if c.pitch_deg < -20]
print(f'{len(cameras)} photos with a pose.')

# --------------------------------------------------------------- Step 2
# Footprints from Bing imagery of the area the cameras flew over (see
# building_detection_from_bing.py for the refinement step left out here).
longitudes = [c.lon for c in cameras]
latitudes = [c.lat for c in cameras]
margin = 0.0004  # about 40 m
region = rt.BoundingBox(
    min(longitudes) - margin,
    min(latitudes) - margin,
    max(longitudes) + margin,
    max(latitudes) + margin,
)
footprint_path = OUTPUT_DIR / 'footprints.geojson'
if not footprint_path.exists():
    ortho_path = rt.BingOrthomosaicExtractor(zoom_level=19, max_workers=10)(
        region=region, output_path=str(OUTPUT_DIR / 'bing.tiff')
    )
    detector = rt.SAM3OrthoFeatureExtractor(
        prompt='building', patch_size=50, unit='meters', batch_size=4
    )
    detector(ortho_path).to_geojson(footprint_path)
buildings = rt.PhysicalAssetCollection.from_geojson(footprint_path)
print(f'{len(buildings)} building footprints.')

# --------------------------------------------------------------- Step 3
# The neighborhood is on a hillside: ground elevations decide where a
# footprint appears in an oblique photo. USGS elevations are heights above
# sea level, as are the altitudes this logger records. For a logger that
# records ellipsoidal heights, pass geoid_height_m to read_drone_images
# (rapidtools.data_sources.geoid_height looks the value up).
terrain = TerrainModel.from_usgs(
    region.bounds, resolution_m=1.0, cache_path=OUTPUT_DIR / 'terrain.npz'
)

# --------------------------------------------------------------- Step 4
# Views are added until the set shows 95% of what the whole flight shows of
# a building. Footprints from imagery carry no height, so the buildings are
# modeled as 6 m boxes; every footprint takes part in the selection because
# neighbors hide one another.
extractor = rt.DroneImageExtractor(
    cameras,
    save_directory=OUTPUT_DIR / 'crops',
    ground_elevation=terrain,
    default_height_m=6.0,
    max_crop_px=MAX_CROP_PX,
    refine_poses=True,
)
if MAX_BUILDINGS:
    # Choose views with every footprint in place, crop only the first few.
    view_sets = extractor.selector.select(buildings)
    kept = list(buildings)[:MAX_BUILDINGS]
    extractor.selector.select = lambda assets, allowed=None: {  # type: ignore[method-assign]
        asset.id: view_sets[asset.id] for asset in assets if asset.id in view_sets
    }
    buildings = rt.PhysicalAssetCollection(kept)
buildings = extractor(buildings)

# --------------------------------------------------------------- Step 5
with_views = [a for a in buildings if a.attributes.get('n_drone_views')]
print(
    f'\n{len(with_views)} of {len(buildings)} buildings have views, '
    f'{sum(a.attributes["n_drone_views"] for a in with_views) / len(with_views):.1f} '
    'photos each on average.'
)
for side in ('roof', 'north', 'east', 'south', 'west'):
    values = [
        a.attributes[f'drone_px_per_m_{side}']
        for a in with_views
        if f'drone_px_per_m_{side}' in a.attributes
    ]
    print(f'  {side:5s} {sum(values) / len(values):6.1f} px per meter of surface')

buildings.to_geojson(
    OUTPUT_DIR / 'buildings_views.geojson', ignore_properties=['image_assets']
)
gaps = extractor.coverage_gaps()
gaps.to_geojson(OUTPUT_DIR / 'coverage_gaps.geojson')
print(f'{len(gaps)} walls were not captured; see coverage_gaps.geojson.')


def contact_sheet(asset: rt.PhysicalAsset, path: Path, height: int = 480) -> None:
    """The chosen views of one building in rows of five, with their labels."""
    images = list(asset.image_assets)
    rows = [images[i : i + 5] for i in range(0, len(images), 5)]
    tiles = []
    for row in rows:
        crops = [Image.open(image.path) for image in row]
        tiles.append(
            [c.resize((max(1, c.width * height // c.height), height)) for c in crops]
        )
    width = max(sum(c.width + 10 for c in crops) + 10 for crops in tiles)
    sheet = Image.new(
        'RGB', (max(width, 1100), 34 + (height + 44) * len(rows)), 'white'
    )
    draw = ImageDraw.Draw(sheet)
    attributes = asset.attributes
    resolution = '  '.join(
        f'{side} {attributes[f"drone_px_per_m_{side}"]:.0f}'
        for side in ('roof', 'north', 'east', 'south', 'west')
        if f'drone_px_per_m_{side}' in attributes
    )
    draw.text(
        (10, 8),
        f'{asset.id}   {attributes["n_drone_views"]} views   px/m: {resolution}   '
        f'unseen sides: {attributes["drone_unseen_sides"] or "none"}',
        fill='black',
    )
    y = 30
    for row, crops in zip(rows, tiles, strict=True):
        x = 10
        for crop, image in zip(crops, row, strict=True):
            p = image.properties
            draw.text(
                (x, y),
                f'{p["view_rank"]}. {p["image_id"]}  from {p["view_azimuth_deg"]:.0f} '
                f'deg, {p["distance_m"]:.0f} m\nadds {p["coverage_gain"]:.1%}: '
                f'{", ".join(p["shows"]) or "detail"}',
                fill='black',
            )
            sheet.paste(crop, (x, y + 32))
            x += crop.width + 10
        y += height + 44
    sheet.save(path, quality=88)


(OUTPUT_DIR / 'contact_sheets').mkdir(exist_ok=True)
step = max(1, len(with_views) // N_CONTACT_SHEETS)
for asset in with_views[::step][:N_CONTACT_SHEETS]:
    contact_sheet(asset, OUTPUT_DIR / 'contact_sheets' / f'{asset.id}.jpg')
print(f'Results in {OUTPUT_DIR.resolve()}')
