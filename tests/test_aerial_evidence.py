"""Tests for overhead evidence in occupancy fusion (``aerial_evidence``)."""

import json
import math

import numpy as np
import pytest
from scipy.spatial import ConvexHull
from shapely.geometry import Point, Polygon, box

from rapidtools.core import Observation, PhysicalAsset, PhysicalAssetCollection
from rapidtools.processing.aerial_evidence import (
    AerialEvidence,
    LocalAerialEvidence,
    Registration,
    estimate_offset,
    register_to_image,
)
from rapidtools.processing.street_fusion import fuse_observations, object_attributes
from rapidtools.processing.street_localization import local_projection
from rapidtools.processing.street_tracking import CameraFrame

LON0, LAT0 = -117.4, 47.7
CAMERA_HEIGHT = 2.4
PROJECT, UNPROJECT = local_projection(LON0, LAT0)


def _box_outline(camera_xy, center_xy, length=4.5, width=1.8, height=1.5, yaw=0.0):
    """Outline, in a level north-facing panorama, of a box standing on the ground."""
    cx, cy = center_xy
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for dx in (-length / 2, length / 2):
        for dy in (-width / 2, width / 2):
            for z in (0.0, height):
                x = cx + c * dx - s * dy - camera_xy[0]
                y = cy + s * dx + c * dy - camera_xy[1]
                az = math.degrees(math.atan2(x, y))
                el = math.degrees(math.atan2(z - CAMERA_HEIGHT, math.hypot(x, y)))
                pts.append((0.5 + az / 360.0, 0.5 - el / 180.0))
    pts = np.array(pts)
    return [tuple(pts[i]) for i in ConvexHull(pts).vertices]


def _drive(cars, n=14, spacing=3.0, y=0.0, prefix='f', x0=-20.0):
    """A pass east along ``y``; one sighting per car per frame within 30 m."""
    sightings, frames = [], []
    for i in range(n):
        cam = (x0 + spacing * i, y)
        lon, lat = UNPROJECT(*cam)
        frames.append(
            CameraFrame(f'{prefix}{i}', lon, lat, 0.0, True, '2026-08-27T10:00:00')
        )
        for car in cars:
            center, kwargs = (car['at'], car) if isinstance(car, dict) else (car, {})
            kwargs = {k: v for k, v in kwargs.items() if k != 'at'}
            if math.hypot(center[0] - cam[0], center[1] - cam[1]) > 30.0:
                continue
            sightings.append(
                Observation(
                    image_id=f'{prefix}{i}',
                    label='object--vehicle--car',
                    polygon=_box_outline(cam, center, **kwargs),
                    camera_lon=lon,
                    camera_lat=lat,
                    compass_angle=0.0,
                    is_pano=True,
                    sequence_id='seq',
                    captured_at='2026-08-27T10:00:00+00:00',
                    image_width=4096,
                    image_height=2048,
                )
            )
    return sightings, frames


def _lonlat_box(x0, y0, x1, y1):
    """A rectangle given in local meters, as a longitude/latitude polygon."""
    return Polygon(
        [UNPROJECT(x0, y0), UNPROJECT(x1, y0), UNPROJECT(x1, y1), UNPROJECT(x0, y1)]
    )


def _car_from_above(center, length=4.5, width=1.8, yaw=0.0):
    cx, cy = center
    if yaw:
        length, width = width, length
    return _lonlat_box(cx - length / 2, cy - width / 2, cx + length / 2, cy + width / 2)


def _fuse(sightings, frames, aerial=None, **kw):
    return fuse_observations(
        sightings,
        frames,
        camera_height_m=CAMERA_HEIGHT,
        project=PROJECT,
        unproject=UNPROJECT,
        aerial=aerial,
        **kw,
    )


AREA = _lonlat_box(-60.0, -60.0, 60.0, 60.0)


# ==========================================
# The evidence itself
# ==========================================
def test_log_odds_follow_recall_false_alarm_and_persistence():
    static = AerialEvidence([], recall=0.9, false_alarm=0.01)
    assert static.hit_log_odds == pytest.approx(math.log(90.0))
    assert static.miss_log_odds == pytest.approx(math.log(0.1 / 0.99))
    # A detector that rarely finds the class: its silence weighs little.
    weak = AerialEvidence([], recall=0.2, false_alarm=0.01)
    assert -0.3 < weak.miss_log_odds < 0.0
    # Parked cars photographed hours apart: both answers weigh less.
    cars = AerialEvidence([], recall=0.9, false_alarm=0.01, persistence=0.8)
    assert 0.0 < cars.hit_log_odds < static.hit_log_odds
    assert static.miss_log_odds < cars.miss_log_odds < 0.0
    coin = AerialEvidence([], persistence=0.5)
    assert coin.hit_log_odds == pytest.approx(0.0)
    assert coin.miss_log_odds == pytest.approx(0.0)


@pytest.mark.parametrize(
    'kwargs',
    [
        {'recall': 1.0},
        {'recall': 0.0},
        {'false_alarm': 0.0},
        {'recall': 0.3, 'false_alarm': 0.4},
        {'persistence': 0.4},
        {'persistence': 1.1},
    ],
)
def test_settings_are_checked(kwargs):
    with pytest.raises(ValueError):
        AerialEvidence([], **kwargs)


def test_from_assets_reads_collections_files_and_lists(tmp_path):
    car = _car_from_above((0.0, 8.0))
    speck = _car_from_above((10.0, 8.0))
    collection = PhysicalAssetCollection()
    collection.add(PhysicalAsset(id='a', geometry=car, attributes={'confidence': 0.9}))
    collection.add(
        PhysicalAsset(id='b', geometry=speck, attributes={'confidence': 0.2})
    )
    collection.add(
        PhysicalAsset(id='c', geometry=Point(UNPROJECT(5.0, 5.0)), attributes={})
    )
    evidence = AerialEvidence.from_assets(
        collection, coverage=[AREA], min_confidence=0.5, recall=0.8
    )
    assert len(evidence.detections) == 1 and evidence.scores == [0.9]
    assert evidence.recall == 0.8 and evidence.coverage.equals(AREA)
    path = tmp_path / 'cars.geojson'
    features = [
        {
            'type': 'Feature',
            'geometry': json.loads(json.dumps(g.__geo_interface__)),
            'properties': {},
        }
        for g in (car, speck)
    ] + [{'type': 'Feature', 'geometry': None, 'properties': {}}]
    path.write_text(json.dumps({'type': 'FeatureCollection', 'features': features}))
    from_file = AerialEvidence.from_assets(path, occluders=str(path))
    assert len(from_file.detections) == 2 and from_file.scores == [None, None]
    assert from_file.occluders.area == pytest.approx(car.area + speck.area)
    from_list = AerialEvidence.from_assets([car], coverage=AREA, occluders=[])
    assert from_list.coverage is AREA and from_list.occluders is None
    assert AerialEvidence.from_assets(None).detections == []


def test_layers_mark_hits_visible_ground_and_hidden_ground():
    local = LocalAerialEvidence(
        detections=[box(1.0, 1.0, 2.0, 2.0)],
        coverage=box(0.0, 0.0, 3.0, 4.0),
        occluders=box(2.0, 2.0, 4.0, 4.0),
        hit=2.0,
        miss=-1.0,
    )
    log_odds, outline = local.layers(0.0, 0.0, 0.5, 8, 8)
    assert int((outline == 1).sum()) == 4 and outline[2, 2] == 1  # (1.25, 1.25)
    assert log_odds[2, 2] == 2.0
    assert log_odds[0, 0] == -1.0  # looked, saw ground, found nothing
    assert log_odds[5, 5] == 0.0  # under a tree crown
    assert log_odds[0, 7] == 0.0  # outside the coverage
    assert local.detections_in((10.0, 10.0, 12.0, 12.0)) == []
    # Without any outline or coverage nothing is said anywhere:
    empty = LocalAerialEvidence([], None, None, 2.0, 0.0)
    log_odds, outline = empty.layers(0.0, 0.0, 0.5, 4, 4)
    assert not log_odds.any() and not outline.any()


def test_to_local_applies_the_offset_and_drops_silence_without_coverage():
    car = _car_from_above((0.0, 8.0))
    shifted = AerialEvidence([car], offset_m=(1.0, -0.5)).to_local(PROJECT)
    c = shifted.detections[0].centroid
    assert c.x == pytest.approx(1.0, abs=0.01) and c.y == pytest.approx(7.5, abs=0.01)
    assert shifted.coverage is None and shifted.miss == 0.0
    covered = AerialEvidence([car], coverage=AREA).to_local(PROJECT)
    assert covered.miss < 0.0 and covered.coverage.area == pytest.approx(
        120.0 * 120.0, rel=0.01
    )


def test_estimate_offset_recovers_a_shift():
    street = [UNPROJECT(10.0 * i, 5.0 + (i % 2)) for i in range(8)]
    aerial = [_car_from_above((10.0 * i + 1.2, 4.4 + (i % 2))) for i in range(8)]
    aerial.append(_car_from_above((200.0, 200.0)))  # nothing to pair with
    dx, dy, n = estimate_offset(street, aerial)
    assert dx == pytest.approx(-1.2, abs=0.05) and dy == pytest.approx(0.6, abs=0.05)
    assert n == 8
    assert estimate_offset([], aerial) == (0.0, 0.0, 0)
    assert estimate_offset(street, []) == (0.0, 0.0, 0)
    assert estimate_offset(street, [Polygon()]) == (0.0, 0.0, 0)
    far = [_car_from_above((500.0, 500.0))]
    assert estimate_offset(street, far, project=PROJECT) == (0.0, 0.0, 0)


# ==========================================
# Registration to the image, place by place
# ==========================================
def _drifting_survey(n=30, spacing=10.0):
    """Cars along a street whose survey drifts east by a meter over its length."""
    true = [(spacing * i, 6.0) for i in range(n)]
    drift = [(0.5 + i / (n - 1), -0.4) for i in range(n)]
    street = [
        UNPROJECT(x + dx, y + dy) for (x, y), (dx, dy) in zip(true, drift, strict=True)
    ]
    image = [_car_from_above(xy) for xy in true]
    return true, drift, street, image


def test_registration_follows_a_shift_that_changes_along_the_route():
    true, drift, street, image = _drifting_survey()
    overall = estimate_offset(street, image, project=PROJECT)
    assert overall[0] == pytest.approx(1.0, abs=0.1)
    registration = Registration.from_detections(street, image)
    assert len(registration.ties) == len(street)
    first = registration.shift_at(*street[1])
    last = registration.shift_at(*street[-2])
    assert first[0] == pytest.approx(drift[1][0], abs=0.1) and first[2] >= 3
    assert last[0] == pytest.approx(drift[-2][0], abs=0.1)
    assert first[1] == pytest.approx(-0.4, abs=0.05)
    # Moved by its local shift, a car lands on its outline; by the overall
    # one, the cars at the ends stay a few decimeters off.
    moved, east, north, n = registration.to_image(Point(*street[1]))
    x, y = PROJECT(moved.x, moved.y)
    assert math.hypot(x - true[1][0], y - true[1][1]) < 0.1 and n >= 3
    by_overall = PROJECT(*street[1])[0] - overall[0] - true[1][0]
    assert abs(by_overall) > 0.3


def test_a_car_parked_again_does_not_move_itself_or_its_neighbors():
    true, drift, street, image = _drifting_survey()
    # One car left and came back 1.2 m up the street between the captures.
    image[10] = _car_from_above((true[10][0] + 1.2, true[10][1]))
    registration = Registration.from_detections(street, image)
    own = registration.shift_at(*street[10])
    neighbor = registration.shift_at(*street[11])
    assert own[0] == pytest.approx(drift[10][0], abs=0.1)  # not its own tie
    assert neighbor[0] == pytest.approx(drift[11][0], abs=0.1)


def test_registration_falls_back_to_the_overall_shift_and_to_nothing():
    street = [UNPROJECT(100.0 * i, 5.0) for i in range(4)]  # ties 100 m apart
    image = [_car_from_above((100.0 * i - 0.8, 5.3)) for i in range(4)]
    registration = Registration.from_detections(street, image)
    east, north, n = registration.shift_at(*street[0])
    assert (round(east, 1), round(north, 1), n) == (0.8, -0.3, 4)
    none = Registration.from_detections(street, [_car_from_above((900.0, 900.0))])
    assert len(none.ties) == 0 and none.shift_at(*street[0]) == (0.0, 0.0, 0)
    point = Point(*street[0])
    assert none.to_image(point)[0] is point
    assert len(Registration.from_detections([], image).ties) == 0


def test_register_to_image_moves_every_class_by_the_cars_around_it():
    true, drift, street, image = _drifting_survey()
    assets = PhysicalAssetCollection()
    for i, (lon, lat) in enumerate(street):
        assets.add(
            PhysicalAsset(
                id=f'car{i}',
                geometry=Point(lon, lat),
                attributes={'asset_type': 'vehicles'},
            )
        )
    # A hydrant no image shows, placed by the same survey next to car 20,
    # and a driveway with an outline.
    hx, hy = true[20][0] + 3.0 + drift[20][0], 9.0 + drift[20][1]
    assets.add(
        PhysicalAsset(
            id='hydrant',
            geometry=Point(*UNPROJECT(hx, hy)),
            attributes={'asset_type': 'fire hydrants'},
        )
    )
    corners = [(50.0, 2.0), (54.0, 2.0), (54.0, 10.0), (50.0, 10.0)]
    assets.add(
        PhysicalAsset(
            id='driveway',
            geometry=Polygon(
                [UNPROJECT(x + drift[5][0], y + drift[5][1]) for x, y in corners]
            ),
            attributes={'asset_type': 'driveways'},
        )
    )
    registration = register_to_image(assets, image, tie_class='vehicles')
    assert len(registration.ties) == len(street)
    by_id = {a.id: a for a in assets}
    x, y = PROJECT(by_id['hydrant'].geometry.x, by_id['hydrant'].geometry.y)
    assert math.hypot(x - (true[20][0] + 3.0), y - 9.0) < 0.1
    assert by_id['hydrant'].attributes['registration_ties'] >= 3
    assert by_id['hydrant'].attributes['registration_shift_m'][0] == pytest.approx(
        drift[20][0], abs=0.1
    )
    moved = by_id['driveway'].geometry
    cx, cy = PROJECT(moved.centroid.x, moved.centroid.y)
    assert math.hypot(cx - 52.0, cy - 6.0) < 0.1 and len(moved.exterior.coords) == 5
    # Without anything to pair with, nothing moves and nothing is recorded.
    lone = PhysicalAssetCollection()
    lone.add(
        PhysicalAsset(
            id='c', geometry=Point(*street[0]), attributes={'asset_type': 'vehicles'}
        )
    )
    assert len(register_to_image(lone, [_car_from_above((900.0, 900.0))]).ties) == 0
    assert 'registration_ties' not in next(iter(lone)).attributes


# ==========================================
# Fusion with an overhead image
# ==========================================
def test_without_aerial_evidence_nothing_changes():
    sightings, frames = _drive([(3.0, 7.0)])
    plain, counts, _ = _fuse(sightings, frames)
    assert len(plain) == 1 and plain[0].sources is None
    assert 'sources' not in object_attributes(plain[0])
    assert 'aerial_detections' not in counts
    # Overhead evidence that says nothing near the car changes nothing either:
    far = AerialEvidence([_car_from_above((500.0, 500.0))])
    same, counts, _ = _fuse(sightings, frames, far)
    assert len(same) == 1 and counts['aerial_detections'] == 1
    assert (same[0].x, same[0].y) == (plain[0].x, plain[0].y)
    assert same[0].footprint == plain[0].footprint
    assert same[0].sources == 'street' and counts['from_street'] == 1


def test_car_seen_from_both_takes_its_footprint_from_above():
    car = (3.0, 7.0)
    sightings, frames = _drive([car])
    street_only, _, _ = _fuse(sightings, frames)
    aerial = AerialEvidence([_car_from_above(car)], coverage=AREA)
    objects, counts, _ = _fuse(sightings, frames, aerial)
    assert len(objects) == 1 and counts['from_both'] == 1
    obj = objects[0]
    assert obj.sources == 'both' and obj.localization == 'triangulated'
    assert math.hypot(obj.x - car[0], obj.y - car[1]) < 0.5
    assert obj.aerial_offset_m is not None and obj.aerial_offset_m < 0.5
    # The street frames see one side only and overshoot in depth; the
    # overhead outline is the car.
    assert 6.0 < obj.area_m2 < 10.0 < street_only[0].area_m2
    assert 4.0 < obj.length_m < 5.0 and 1.5 < obj.width_m < 2.3
    attributes = object_attributes(obj)
    assert attributes['sources'] == 'both' and 'aerial_offset_m' in attributes


def test_object_only_the_image_shows_is_kept_where_no_frame_looked():
    sightings, frames = _drive([(3.0, 7.0)])
    behind = (0.0, 35.0)  # behind a house, beyond the street frames' range
    aerial = AerialEvidence(
        [_car_from_above((3.0, 7.0)), _car_from_above(behind)], coverage=AREA
    )
    objects, counts, unproject = _fuse(sightings, frames, aerial)
    assert counts['from_both'] == 1 and counts['from_aerial'] == 1
    hidden = next(o for o in objects if o.sources == 'aerial')
    assert hidden.members == [] and hidden.days == [] and hidden.n_images == 0
    assert hidden.localization == 'aerial' and hidden.cov is None
    assert math.hypot(hidden.x - behind[0], hidden.y - behind[1]) < 0.3
    assert Polygon(hidden.footprint).contains(Point(*behind))


def test_street_frames_that_saw_the_spot_empty_overrule_a_moved_car():
    sightings, frames = _drive([(-12.0, 7.0)])
    moved = (6.0, 8.0)  # parked when the image was taken, gone for the survey
    aerial = [_car_from_above((-12.0, 7.0)), _car_from_above(moved)]

    def found(persistence):
        evidence = AerialEvidence(aerial, coverage=AREA, persistence=persistence)
        objects, _, _ = _fuse(sightings, frames, evidence)
        return any(math.hypot(o.x - moved[0], o.y - moved[1]) < 1.0 for o in objects)

    # A static object the image is sure of outweighs the street frames' silence
    # (they look past it); a car that may have moved does not.
    assert found(1.0)
    assert not found(0.6)


def test_overhead_silence_counts_only_where_the_image_could_see():
    car = (3.0, 7.0)
    sightings, frames = _drive([car])
    other = [_car_from_above((500.0, 500.0))]
    seen, _, _ = _fuse(sightings, frames, AerialEvidence(other, coverage=AREA))
    assert seen == []  # the image saw that curb clearly and found no car
    crown = _lonlat_box(0.0, 4.0, 6.0, 10.0)  # a tree over the car
    hidden, _, _ = _fuse(
        sightings, frames, AerialEvidence(other, coverage=AREA, occluders=crown)
    )
    assert len(hidden) == 1 and hidden[0].sources == 'street'


def test_separate_outlines_from_above_split_what_the_street_sees_as_one():
    # The street detector draws one outline over two cars parked side by side
    # (seen end-on, 4 m wide together); from above they are two.
    one_outline = {'at': (0.0, 9.0), 'width': 4.0, 'yaw': math.pi / 2}
    sightings, frames = _drive([one_outline])
    street_only, _, _ = _fuse(sightings, frames)
    assert len(street_only) == 1
    pair = [
        _car_from_above((-1.1, 9.0), yaw=math.pi / 2),
        _car_from_above((1.1, 9.0), yaw=math.pi / 2),
    ]
    objects, _, _ = _fuse(sightings, frames, AerialEvidence(pair, coverage=AREA))
    assert len(objects) == 2
    assert sorted(round(o.x, 1) for o in objects) == pytest.approx([-1.1, 1.1], abs=0.3)
    assert {o.sources for o in objects} <= {'both', 'aerial'}
    # The street bearings aim at the middle of the joint outline, off the car
    # they were given to, so that car is placed from above:
    both = next(o for o in objects if o.sources == 'both')
    assert both.localization == 'aerial' and both.aerial_offset_m > 0.8
    # Without coverage the image cannot say the gap is empty, so the street
    # blob stays whole and the two outlines split it:
    objects, counts, _ = _fuse(sightings, frames, AerialEvidence(pair))
    assert len(objects) == 2 and counts['split'] == 1
    assert sorted(round(o.x, 1) for o in objects) == pytest.approx([-1.1, 1.1], abs=0.3)


def test_a_car_seen_along_one_line_is_placed_from_above():
    # A short pass: every frame looks at the car from nearly the same bearing,
    # so the street frames cannot fix its range; the image can.
    car = (60.0, 9.0)
    sightings, frames = _drive([car], n=4, spacing=1.0, x0=40.0)
    assert _fuse(sightings, frames, min_parallax_deg=30.0)[0] == []
    aerial = AerialEvidence([_car_from_above(car)])
    objects, _, _ = _fuse(sightings, frames, aerial, min_parallax_deg=30.0)
    assert len(objects) == 1
    obj = objects[0]
    assert obj.sources == 'both' and obj.localization == 'aerial'
    assert math.hypot(obj.x - car[0], obj.y - car[1]) < 0.3


def test_a_speck_from_above_does_not_replace_the_street_footprint():
    car = (3.0, 7.0)
    sightings, frames = _drive([car])
    for half in (0.1, 0.3):  # one cell, and a few cells but under a meter long
        speck = _lonlat_box(3.0 - half, 7.0 - half, 3.0 + half, 7.0 + half)
        objects, _, _ = _fuse(sightings, frames, AerialEvidence([speck]))
        assert len(objects) == 1 and objects[0].sources == 'street'


def test_aerial_only_copies_from_two_survey_days_are_one_object():
    day1, frames1 = _drive([(3.0, 7.0)], prefix='a')
    day2, frames2 = _drive([(3.0, 7.0)], prefix='b')
    for obs in day2:
        obs.captured_at = '2026-09-15T10:00:00+00:00'
    for i, frame in enumerate(frames2):
        frames2[i] = CameraFrame(
            frame.image_id, frame.lon, frame.lat, 0.0, True, '2026-09-15T10:00:00'
        )
    aerial = AerialEvidence(
        [_car_from_above((3.0, 7.0)), _car_from_above((0.0, 35.0))], coverage=AREA
    )
    objects, counts, _ = _fuse(day1 + day2, frames1 + frames2, aerial)
    assert counts['objects'] == 2
    assert sorted(o.sources for o in objects) == ['aerial', 'both']
    both = next(o for o in objects if o.sources == 'both')
    assert both.days == ['2026-08-27', '2026-09-15']


def test_single_and_multi_part_geometries_are_read():
    from shapely.geometry import GeometryCollection, MultiPolygon

    a, b = _car_from_above((0.0, 8.0)), _car_from_above((8.0, 8.0))
    pair = MultiPolygon([a, b])
    assert len(AerialEvidence.from_assets(pair).detections) == 1
    mixed = GeometryCollection([a, Point(UNPROJECT(1.0, 1.0)), MultiPolygon([b])])
    evidence = AerialEvidence.from_assets([mixed, Polygon()], coverage=mixed)
    assert len(evidence.detections) == 1
    assert evidence.coverage.area == pytest.approx(a.area + b.area)
    local = evidence.to_local(PROJECT)
    assert local.coverage.area == pytest.approx(2 * 4.5 * 1.8, rel=0.01)
