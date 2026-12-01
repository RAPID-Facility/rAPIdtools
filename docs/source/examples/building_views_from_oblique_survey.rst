Every side of a building from an oblique survey
===============================================

A survey flown with a tilted camera in several directions photographs each
building from all around. This example turns such a survey into a set of
crops per building that together show its whole exterior, the roof and each
side, at the best resolution the flight offers.

Source: ``examples/building_views_from_oblique_survey.py``.

The survey
----------

The example was written for a survey of Pacific Palisades flown in March
2025, two months after the fire: 3,274 photos from a Sony ILX-LR1 (61
megapixels, 35 mm lens) on a WISPR SkyScout, 80 m above the ground with
terrain following and the camera 30 degrees off straight down. The photos
are not distributed with the package. Point ``FLIGHT_DIR`` at any folder of
photos that carry their poses, with one sub-folder per flight if you like.

The pipeline
------------

.. code-block:: python

   import rapidtools as rt
   from rapidtools.data_sources import TerrainModel, read_drone_images

   cameras = [c for c in read_drone_images('survey_photos') if c.pitch_deg < -20]

   # Footprints from Bing imagery of the area the cameras flew over.
   lons, lats = [c.lon for c in cameras], [c.lat for c in cameras]
   region = rt.BoundingBox(min(lons), min(lats), max(lons), max(lats))
   ortho = rt.BingOrthomosaicExtractor(zoom_level=19)(
       region=region, output_path='bing.tiff'
   )
   buildings = rt.SAM3OrthoFeatureExtractor(
       prompt='building', patch_size=50, unit='meters'
   )(ortho)

   terrain = TerrainModel.from_usgs(region.bounds, resolution_m=1.0)

   extractor = rt.DroneImageExtractor(
       cameras,
       save_directory='out/oblique_survey/crops',
       ground_elevation=terrain,
       max_crop_px=2048,
       refine_poses=True,
   )
   buildings = extractor(buildings)
   extractor.coverage_gaps().to_geojson('coverage_gaps.geojson')

Reading the photos takes care of two things particular to survey cameras.
The poses are in the Pix4D-style tags a PPK logger writes, and in one of the
seven flight sessions of this survey the logger had written every pose into
the neighboring file, which the reader detects from the time stamps and
undoes. :doc:`../user_guide/drone_imagery` explains both.

What comes out
--------------

Each building gets seven or eight crops on average: usually one from each
of the four flight directions with the whole building in frame, one from
nearly overhead, and a few closer ones of walls that the first views show
at a shallow angle. The crops are ordered by how much each adds.

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Selection
     - Photos
     - Roof
     - Walls
     - Worst side
   * - Four photos, scored by area (before)
     - 3.8
     - 75
     - 47
     - 32
   * - Default
     - 7.5
     - 117
     - 55
     - 43
   * - Every photo of the flight
     - 28.7
     - 122
     - 59
     - 48

The figures are pixels per meter of surface, averaged over the 150
buildings well inside the survey.

Outputs
-------

- ``crops/``: the chosen views, marked with corner brackets around the
  building.
- ``buildings_views.geojson``: the footprints with the number of views, the
  resolution reached on the roof and on each side
  (``drone_px_per_m_north`` and so on), and the sides no photo shows.
- ``coverage_gaps.geojson``: the walls the flight did not capture, each
  with a suggested camera position.
- ``contact_sheets/``: the views of a few buildings side by side.

What to keep in mind
--------------------

Trees are not modeled. A wall the numbers call well covered can be behind a
canopy in every chosen photo, so look at the contact sheets before relying
on a side.

The flying height sets the ceiling for walls. A wall gets at most half the
resolution a roof gets from overhead, and this survey reaches that; a
steeper tilt would not raise it, a lower flight would. Direction is what
the flight plan can get wrong. In this survey the east-west lines of one
area were flown straight down, and the east and west walls there came out
a third coarser than the others.
