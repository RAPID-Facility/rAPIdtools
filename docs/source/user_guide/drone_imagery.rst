Drone imagery
=============

A drone flight photographs every building dozens of times: from above, from
each side, half out of frame, partly behind a neighbor. An orthomosaic keeps
only the roofs. The original perspective photos also show the walls, the
windows and the debris piled against them. rAPIdtools picks, for each
building, the photos that together show its whole exterior at the best
resolution the flight offers, and attaches them as a multi-view record.

.. code-block:: python

   import rapidtools as rt

   buildings = rt.PhysicalAssetCollection.from_geojson('footprints.geojson')
   cameras = rt.read_drone_images('flight_01/')        # poses from EXIF/XMP

   extractor = rt.DroneImageExtractor(cameras, save_directory='output/drone_crops')
   buildings = extractor(buildings)

   house = buildings['bldg_17']
   house.attributes['n_drone_views']             # 7
   house.attributes['drone_px_per_m_south']      # 58.2 pixels per meter of wall
   house.attributes['drone_unseen_sides']        # ['north']
   [img.properties['shows'] for img in house.image_assets]
   # [['roof', 'east', 'south'], ['west'], ['roof'], ['south'], ...]

The crops are ordinary image assets, so
:class:`~rapidtools.processing.AssetAnalyzer` and the other analysis steps
use them as they are. They come in order of how much each adds, so a model
that takes fewer images than the set holds (the analyzer's
``max_images_per_asset``) gets the most informative ones. To cap the set
itself, pass ``max_views``.

Camera poses
------------

:func:`~rapidtools.data_sources.read_drone_images` reads a folder of photos
and returns one :class:`~rapidtools.data_sources.DroneCamera` per photo. For
DJI aircraft everything comes from the photo itself. The position comes from
the GPS tags; the viewing direction from the gimbal yaw, pitch and roll in
the ``drone-dji`` XMP block; the lens from the calibrated focal length or
the 35 mm equivalent. A photo without gimbal angles is treated as a
straight-down shot along the flight direction.

Two settings deserve a moment's thought.

Altitude
   Consumer drones measure height above the take-off point well and
   absolute altitude badly. The camera height is therefore the recorded
   relative altitude plus ``takeoff_elevation_m``. On flat ground, leave
   that at ``0``, which makes the take-off point the ground level
   everywhere. If your assets carry ground elevations (see below), give the
   elevation of the take-off point in the same datum.

Other aircraft
   Pass ``sidecar='poses.csv'``, or a GeoJSON of points, with the columns
   ``image``, ``lon``, ``lat``, ``altitude``, ``yaw`` and ``pitch``, and
   optionally ``roll`` and ``focal_px`` or ``hfov_deg``. Poses refined in
   photogrammetry software come in the same way.

Survey cameras with a PPK logger
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

A full-frame camera carried under a survey drone (a Sony ILX-LR1 on a WISPR
SkyScout, for example) is tagged by a separate logger, not by the aircraft.
These loggers write the pose in the ``Camera`` tags Pix4D defined, and
:func:`~rapidtools.data_sources.read_drone_images` reads them without any
setting. Three things differ from a DJI photo.

The tilt is measured from straight down. A ``Camera:Pitch`` of 30 is a lens
30 degrees off nadir, which rAPIdtools stores as a pitch of -60.

The altitude is absolute, and whether it is a height above sea level or
above the ellipsoid depends on the logger. The two differ by the geoid
height, about -35 m in Los Angeles, which is enough to put every footprint
on the wrong house. If the footprints land far from the buildings in an
overlay, get the value from
:func:`~rapidtools.data_sources.geoid_height` and pass it as
``geoid_height_m``. The SkyScout writes heights above sea level and needs
no correction.

The logger does not know which file an exposure became. After a battery
change it can be one frame off, and every photo of that session then
carries the pose of the exposure before or after it, an error of one photo
spacing along the flight line. The reader finds this from the time stamps
alone. The logger stamps each pose with GPS time and the camera keeps the
fraction of a second of its own clock; for photos that carry their own pose
the two differ by a constant, and with shifted poses they do not. Sessions
that are off are re-paired and reported in the log
(:func:`~rapidtools.data_sources.repair_frame_shift`). On the Palisades
survey below, one of seven sessions (547 of 3,274 photos) was a frame off,
which had put its footprints 11 m from the buildings.

Photos of several flights often share file names (``DSC00001.JPG`` in every
folder). When names repeat, the image IDs get the folder path in front, as
in ``Area2A_Group1_DSC00001``.

Ground elevation
----------------

A photo shows a building at a place that depends on how far below the
camera it stands. On a hillside the ground under two neighbors can differ
by ten meters, which moves a building by its own width in an oblique view.
:class:`~rapidtools.data_sources.TerrainModel` holds a grid of ground
elevations and can be passed straight to the extractor:

.. code-block:: python

   terrain = rt.data_sources.TerrainModel.from_usgs(
       (-118.574, 34.073, -118.554, 34.083), cache_path='output/terrain.npz'
   )
   extractor = rt.DroneImageExtractor(
       cameras, 'output/drone_crops', ground_elevation=terrain
   )

``from_usgs`` downloads bare-earth elevations from the USGS 3D Elevation
Program (United States, no key needed); ``from_geotiff`` reads any DEM. The
camera altitudes must be in the same vertical datum as the terrain, which
for USGS data means heights above sea level.

A :class:`~rapidtools.data_sources.DroneCamera` is a pinhole camera.
``project_lonlat`` maps a point in the world to a pixel, ``pixel_to_ground``
maps a pixel back to the ground, and ``ground_footprint`` outlines the area
the photo covers.

How the views are chosen
------------------------

Each footprint is raised into a box, and the box's surface is divided into
patches: rows of wall patches along every edge and a grid of roof patches.
Walls shared with an adjoining footprint (an attached garage, the next unit
of a row house) are left out, since they are not part of the exterior.

What a photo is worth
~~~~~~~~~~~~~~~~~~~~~

For every photo and every patch, the extractor works out how many pixels
per meter the photo resolves on the patch's surface. A photo resolves
``focal length / distance`` pixels per meter on a surface that faces the
camera. Seen at an angle the surface is foreshortened in one direction, and
the resolution in that direction drops by the cosine of the angle. That
coarser direction decides what can be made out on a facade, so it is the
number used. It is zero when the patch is outside the frame, faces away, or
is hidden by the building itself or a neighbor (rays are cast against the
boxes around it).

For a camera at a fixed height this favors walls seen about 45 degrees off
straight down. Closer in, the wall is too foreshortened; further out, it is
too far away.

A patch's score is its resolution as a share of a target. By default the
target is the finest resolution any photo of the flight has at that
building, so the selection always prefers the photo that puts the most
detail on a surface. Set ``target_px_per_m`` to a number instead to say
what is enough: every view at or above it then counts as equally good, and
fewer photos are needed.

All sides count the same
~~~~~~~~~~~~~~~~~~~~~~~~

The roof is the largest surface of most houses and every photo shows it. If
patches counted by area, a set of four roof views would score well while a
gable end went unseen. The roof and each of the four wall sides therefore
contribute equally, whatever their area (``balance_sides``). Sides follow
the building's own axes and are named after the nearest compass direction,
so the two halves of a facade that faces north-east stay on one side.

Building the set
~~~~~~~~~~~~~~~~

The extractor looks for the set of photos that maximizes the total, over
all patches, of the best score any chosen photo gives each patch. It builds
the set one photo at a time. The first pick is the photo that shows the
most on its own, usually an oblique shot with the roof and two walls in
view. Each following pick is the photo that adds the most to what is
already covered. A second frame from nearly the same spot adds almost
nothing and is never chosen, while a photo from the far side is. Of two
photos that add about the same, the one that shows the whole building is
taken first, but a photo that cuts the building off is still used when it
shows a wall better than any other.

Photos are added until the set shows 95% of what all the photos of the
flight together show of the building (``completeness``), or until the best
remaining photo would add less than 1% (``min_gain``). ``max_views`` caps
the set. This greedy method is guaranteed to reach at least 63% of the best
possible score for a set of the same size, and in practice it comes within
a few percent.

These are the arguments you are most likely to change:

.. list-table::
   :header-rows: 1
   :widths: 28 72

   * - Argument
     - Effect
   * - ``completeness``, ``min_gain``, ``max_views``
     - How many photos each building gets. The defaults keep adding photos
       until the set holds 95% of what the flight captured.
   * - ``target_px_per_m``
     - The surface resolution that counts as enough. Leave it unset to
       chase the finest the flight offers.
   * - ``roof_weight``
     - How much the roof counts against one side. ``0`` selects for
       facades only; values above ``1`` favor views of the roof.
   * - ``default_height_m``, ``height_attribute``
     - The height of the boxes. A ``height`` or story-count attribute on the
       asset is used when there is one.
   * - ``ground_elevation``
     - The ground level under the assets: a number, the name of an asset
       attribute, a :class:`~rapidtools.data_sources.TerrainModel`, or any
       function ``(lon, lat) -> elevation``.
   * - ``obstacles``
     - Footprints of things that block the view but are not being
       analyzed, such as large trees or buildings outside the collection.
   * - ``position_error_m``, ``angle_error_deg``
     - The expected pose error. Crops grow by the shift such an error
       causes, so a pose that is a few meters off still frames the asset.
   * - ``max_crop_px``
     - Scales large crops down before saving. A building in a 60-megapixel
       photo is 2,000 to 4,000 pixels across; keep that for detail work,
       or scale down for a model that reads small images.

What to expect
~~~~~~~~~~~~~~

The settings were tuned on a survey of Pacific Palisades flown in March
2025, two months after the fire: 3,274 photos from a Sony ILX-LR1 (61
megapixels, 35 mm lens) on a WISPR SkyScout, 80 m above the ground with
terrain following, the camera 30 degrees off straight down, in a crosshatch
of four flight directions. Footprints came from Bing imagery with
:class:`~rapidtools.processing.SAM3OrthoFeatureExtractor`, and the ground
from the USGS. The table gives the resolution reached on the 150 buildings
well inside the survey, in pixels per meter of surface.

.. list-table::
   :header-rows: 1
   :widths: 40 15 15 15 15

   * - Selection
     - Photos
     - Roof
     - Walls
     - Worst side
   * - Before (four photos, scored by area)
     - 3.8
     - 75
     - 47
     - 32
   * - Now, capped at four photos
     - 4.0
     - 106
     - 46
     - 30
   * - Now, default
     - 7.5
     - 117
     - 55
     - 43
   * - Every photo of the flight
     - 28.7
     - 122
     - 59
     - 48

The default reaches 95% of what the whole flight holds with a quarter of
the photos. Walls come out at about half the resolution of roofs, which is
the ceiling for a camera at this height: a wall is seen best 45 degrees off
straight down, where it gets half of what a roof gets from overhead.

A steeper tilt would not have raised it. Scoring the same camera positions
with the tilt changed to 45 degrees leaves the walls at 55 pixels per meter
and drops the roofs from 117 to 99, because a frame at 30 degrees already
reaches 49 degrees at its far edge and, with a photo every 11 m, each wall
is caught near its best angle. Flying lower or a longer lens raises wall
resolution; tilt in this range does not.

The same numbers showed a gap in the flight plan. In one of the two areas
the east-west lines were flown with the camera straight down, and the east
and west walls there reached 39 pixels per meter against 56 for the north
and south walls. Scored with those lines tilted like the others, they come
out at 56 as well.

Building heights mattered little. The footprints carry none, so every
building was a 6 m box. On the 72 buildings that have a county height (3 to
10 m), choosing the views with the real heights raised the wall resolution
from 53.8 to 54.4 pixels per meter.

Finding what the flight missed
------------------------------

Coverage is reported for each asset: ``drone_view_coverage`` for the chosen
photos and ``drone_flight_coverage`` for all photos together, the score
(``drone_coverage_roof``, ``drone_coverage_north`` and so on) and the
resolution in pixels per meter (``drone_px_per_m_roof`` and so on) of each
side, and ``drone_unseen_sides``. For planning a follow-up flight, it is
also available as geometry:

.. code-block:: python

   gaps = extractor.coverage_gaps()
   gaps.to_geojson('coverage_gaps.geojson')

Each feature is a wall that none of the chosen photos shows. It records the
direction the wall faces and a camera position from which it would be seen
squarely (``fly_to_lon``, ``fly_to_lat``, ``fly_height_m``,
``fly_yaw_deg``, ``fly_pitch_deg``). Load the file in a GIS or a flight
planner and you can see where the survey has holes while the crew is still
on site.

To run the selection without cropping anything, for example to check a
flight plan, use :class:`~rapidtools.processing.DroneViewSelector`
directly:

.. code-block:: python

   selector = rt.DroneViewSelector(cameras)
   view_sets = selector.select(buildings)
   view_sets['bldg_17'].resolution_by_side      # pixels per meter
   # {'roof': 118.2, 'north': 0.0, 'east': 52.4, 'south': 61.0, 'west': 47.9}

When the poses are off
----------------------

Consumer GPS is good to a few meters and a compass to a degree or two. In a
45-degree view from 70 m, that moves a house by about a third of its own
size in the photo. The choice of photos barely changes, but the crop and the
outline drawn on it drift off the building.

The extractor handles this in two ways. First, the crop margin grows with
``position_error_m`` and ``angle_error_deg`` (2 m and 1 degree by default),
which keeps the building inside the crop. Second, with
``refine_poses=True`` it asks SAM 3 where the buildings are in each photo it
is about to crop, and shifts that photo's projected footprints until they
line up best with the segmented buildings. A photo keeps its recorded pose
when the match is weak (few standing structures in view) or the shift would
gain little. The shift applied to each crop is stored as ``pose_shift_px``.

On a simulated flight over Altadena with 3 m and 2 degrees of noise added to
the poses, the default margin kept the whole building in 88% of the crops
(98% with the margin set to the true error). Refinement cut the median
offset of the outline from 28% to 15% of the building's size. With exact
poses it leaves nearly every photo alone, so it is safe to leave on.

Precise positions do not make it unnecessary. On the Palisades survey the
positions were good to centimeters, yet the projected footprints sat a
median of 1.3 m from the roofs SAM 3 segmented (130 photos checked), and
3 to 5 m in one flight: the gimbal angles, the footprints and the terrain
all carry their own error.

.. code-block:: python

   extractor = rt.DroneImageExtractor(
       cameras, 'output/drone_crops',
       position_error_m=3.0, angle_error_deg=2.0,
       refine_poses=True,                # needs a GPU; about a second per photo
   )

Limitations
-----------

- Buildings are modeled as boxes with flat roofs. Pitched roofs, overhangs
  and courtyards are ignored, so the scores are estimates rather than
  measurements.
- Trees hide walls, but they are only taken into account if you pass them
  as ``obstacles``. A wall the numbers call well covered can be behind a
  canopy in every chosen photo.
- Poses are used as recorded. The crop margin absorbs a few meters and a
  degree or two. A compass that is tens of degrees off, which happens near
  steel structures, needs ``yaw_offset_deg`` or refined poses passed in
  through a sidecar file.

:doc:`../examples/building_inference_from_drone` shows a complete run, from
a simulated flight to the model's answers.
:doc:`../examples/building_views_from_oblique_survey` runs the selection on
a survey flown with a tilted camera, from footprint detection to the crops.
