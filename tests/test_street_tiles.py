"""Tests for tiles of full-resolution street-level frames (``street_tiles``)."""

import math

import numpy as np
import pytest

from rapidtools.core import Observation
from rapidtools.processing.street_fusion import scan_from_observation
from rapidtools.processing.street_tiles import (
    band_rows,
    cut_tile,
    ground_range_m,
    join_tile_masks,
    tile_layout,
)


# ==========================================
# Layout
# ==========================================
def test_a_panorama_is_tiled_around_its_horizon_band():
    tiles = tile_layout(13504, 6752, is_pano=True)
    top, bottom = band_rows(6752, (-26.5, 0.5))
    assert (top, bottom) == (3357, 4370)
    assert len(tiles) == 16 and {t[1] for t in tiles} == {top}
    side = tiles[0][2]
    assert side == bottom - top
    lefts = [t[0] for t in tiles]
    steps = np.diff(lefts + [lefts[0] + 13504])
    assert steps.max() <= side * (1 - 0.125) + 1  # neighbors overlap an eighth
    assert lefts[-1] + side > 13504  # the last one reaches across the seam


def test_a_tall_band_gets_rows_and_a_low_one_smaller_tiles():
    tall = tile_layout(13504, 6752, True, elevation_deg=(-60.0, 10.0))
    tops = sorted({t[1] for t in tall})
    assert len(tops) == 3 and all(t[2] == 1024 for t in tall)
    assert tops[0] == band_rows(6752, (-60.0, 10.0))[0]
    assert tops[-1] + 1024 == band_rows(6752, (-60.0, 10.0))[1]
    low = tile_layout(5760, 2880, True)
    assert low[0][2] == 432 and len(low) == 16
    assert band_rows(1000, (10.0, 95.0)) == (0, 444)  # clipped to the frame


def test_a_perspective_frame_is_tiled_whole():
    tiles = tile_layout(4000, 3000, is_pano=False)
    assert min(t[0] for t in tiles) == 0 and min(t[1] for t in tiles) == 0
    assert max(t[0] + t[2] for t in tiles) == 4000
    assert max(t[1] + t[2] for t in tiles) == 3000
    assert len(tiles) == 5 * 4
    # A frame smaller than a tile is one tile, as large as fits.
    assert tile_layout(800, 600, is_pano=False) == [(0, 0, 600), (200, 0, 600)]
    assert tile_layout(600, 600, is_pano=False) == [(0, 0, 600)]


def test_cut_tile_wraps_around_the_seam():
    frame = np.arange(6 * 20).reshape(6, 20)
    band = frame[2:5]
    tile = cut_tile(band, (18, 2, 3), top=2)
    assert tile.shape == (3, 3)
    assert tile[0].tolist() == [58, 59, 40]


# ==========================================
# Joining the masks of a frame's tiles
# ==========================================
def _mask(side, rows, cols):
    mask = np.zeros((1, side, side), bool)
    mask[0, rows[0] : rows[1], cols[0] : cols[1]] = True
    return mask


def test_an_object_two_tiles_show_comes_back_once():
    tiles = [(0, 100, 200), (160, 100, 200), (320, 100, 200)]
    whole = _mask(200, (60, 120), (170, 190))  # in the overlap of the first two
    again = _mask(200, (60, 120), (10, 30))
    other = _mask(200, (40, 80), (100, 130))[0]  # a plain 2-D mask, third tile
    found = join_tile_masks(
        tiles, [whole, again, other], [[0.6], [0.8], None], 520, 400, False
    )
    assert len(found) == 2
    first = min(found, key=lambda f: min(x for x, _ in f[0]))
    xs = [x * 520 for x, _ in first[0]]
    ys = [y * 400 for _, y in first[0]]
    assert min(xs) == pytest.approx(170, abs=1) and max(xs) == pytest.approx(190, abs=1)
    assert min(ys) == pytest.approx(160, abs=1) and max(ys) == pytest.approx(220, abs=1)
    assert first[1] == 0.8
    assert max(found, key=lambda f: min(x for x, _ in f[0]))[1] is None


def test_an_object_across_the_seam_is_one_outline():
    width, height, side = 1000, 500, 200
    tiles = [(left, 200, side) for left in (0, 170, 340, 510, 680, 850)]
    # Left half in the last tile (which wraps), right half also in the first.
    last = _mask(side, (50, 120), (140, 160))  # frame x 990..1010
    first = _mask(side, (50, 120), (0, 10))  # frame x 0..10
    masks = [first, None, None, None, None, last]
    found = join_tile_masks(
        tiles, masks, [[0.7], None, None, None, None, [0.9]], width, height, True
    )
    assert len(found) == 1 and found[0][1] == 0.9
    xs = sorted(x for x, _ in found[0][0])
    assert xs[0] < 0.02 and xs[-1] > 0.98  # vertices on both sides of the seam
    obs = Observation('i', 'hydrant', found[0][0], 0.0, 0.0, 0.0, is_pano=True)
    scan = scan_from_observation(0, obs)
    assert scan is not None and scan.width == pytest.approx(7.2, abs=0.8)
    # A frame that does not wrap keeps the two halves apart.
    assert len(join_tile_masks(tiles, masks, [None] * 6, width, height, False)) == 2


def test_an_object_cut_by_the_lower_edge_is_left_out():
    tiles = [(0, 100, 200)]
    cut = _mask(200, (150, 200), (40, 60))
    whole = _mask(200, (120, 190), (100, 120))
    found = join_tile_masks(
        tiles, [np.concatenate([cut, whole])], [[0.9, 0.5]], 200, 400, False
    )
    assert len(found) == 1 and found[0][1] == 0.5
    assert join_tile_masks(tiles, [None], [None], 200, 400, False) == []
    assert (
        join_tile_masks(tiles, [np.zeros((1, 200, 200), bool)], [None], 200, 400, False)
        == []
    )


def test_ground_range_of_the_band():
    assert ground_range_m(2.4, (-26.5, 0.5)) == pytest.approx(4.81, abs=0.01)
    assert ground_range_m(2.4, (0.5, -45.0)) == pytest.approx(2.4)
    assert ground_range_m(2.4, (1.0, 20.0)) == math.inf
    assert ground_range_m(2.4, (-90.0, 0.0)) == 0.0
