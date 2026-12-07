"""Tests for the other GIS formats the GUI offers its result files in."""

import csv
import json
import sqlite3
import struct
import xml.etree.ElementTree as ET
import zipfile

import pytest
import shapefile
from shapely import from_wkb, from_wkt
from shapely.geometry import LineString, MultiPolygon, Point, Polygon, mapping

from rapidtools.core import PhysicalAsset, PhysicalAssetCollection
from rapidtools.gui import exports
from rapidtools.gui.exports import (
    EXPORT_FORMATS,
    bundle,
    export_assets,
    write_csv,
    write_geopackage,
    write_kml,
    write_shapefiles,
)

LONG = 'The roof is intact. ' * 30
SQUARE = Polygon([(-118.14, 34.18), (-118.139, 34.18), (-118.139, 34.181)])
TWO = MultiPolygon(
    [
        Polygon([(-118.13, 34.18), (-118.129, 34.18), (-118.129, 34.181)]),
        Polygon([(-118.12, 34.18), (-118.119, 34.18), (-118.119, 34.181)]),
    ]
)


def _features(mixed=True):
    rows = [
        (
            'a1',
            SQUARE,
            {
                'asset_type': 'building',
                'gemini_chs_level': '2',
                'gemini_chs_confidence': 'High',
                'gemini_justification': LONG,
                'views': 4,
                'confidence': 0.71,
                'flagged': True,
                'sequence_ids': ['s1', 's2'],
                'note': 'Ünïcode "quoted", <tag> & more',
            },
        ),
        (
            'a2',
            TWO,
            {'asset_type': 'building', 'gemini_chs_level': 'No Data', 'views': 2},
        ),
    ]
    if mixed:
        rows += [
            ('a3', Point(-118.135, 34.185), {'asset_type': 'vehicle', 'views': 7}),
            (
                'a4',
                LineString([(-118.14, 34.19), (-118.13, 34.19)]),
                {'asset_type': 'road', 'views': None},
            ),
        ]
    return rows


def _geojson(tmp_path, mixed=True, name='assets_inferred.geojson'):
    path = tmp_path / name
    path.write_text(
        json.dumps(
            {
                'type': 'FeatureCollection',
                'features': [
                    {
                        'type': 'Feature',
                        'id': fid,
                        'geometry': mapping(geom),
                        'properties': props,
                    }
                    for fid, geom, props in _features(mixed)
                ],
            }
        )
    )
    return path


def _collection(mixed=True):
    collection = PhysicalAssetCollection()
    for fid, geom, props in _features(mixed):
        collection.add(PhysicalAsset(id=fid, geometry=geom, attributes=dict(props)))
    return collection


def test_formats_are_described_for_the_page():
    assert list(EXPORT_FORMATS) == ['geojson', 'gpkg', 'shp', 'kml', 'csv']
    for spec in EXPORT_FORMATS.values():
        assert spec['label'] and spec['suffix'].startswith('.') and spec['description']


def test_geopackage_keeps_names_long_text_and_types(tmp_path):
    path = write_geopackage(_collection(mixed=False), tmp_path / 'assets.gpkg')
    db = sqlite3.connect(path)
    assert db.execute('PRAGMA application_id').fetchone()[0] == 0x47504B47
    assert db.execute(
        'SELECT table_name, data_type, srs_id FROM gpkg_contents'
    ).fetchall() == [('assets', 'features', 4326)]
    # One part is multi-part, so the layer is declared, and stored, as such.
    assert db.execute(
        'SELECT column_name, geometry_type_name, srs_id FROM gpkg_geometry_columns'
    ).fetchall() == [('geom', 'MULTIPOLYGON', 4326)]
    types = {row[1]: row[2] for row in db.execute('PRAGMA table_info(assets)')}
    assert types['views'] == 'INTEGER' and types['confidence'] == 'REAL'
    assert types['flagged'] == 'BOOLEAN' and types['gemini_justification'] == 'TEXT'
    rows = db.execute(
        'SELECT asset_id, geom, gemini_justification, sequence_ids, note, flagged '
        'FROM assets ORDER BY fid'
    ).fetchall()
    assert [r[0] for r in rows] == ['a1', 'a2']
    assert rows[0][2] == LONG
    assert json.loads(rows[0][3]) == ['s1', 's2'] and 'Ünïcode' in rows[0][4]
    assert rows[0][5] == 1 and rows[1][5] is None
    # The geometry blob: a GeoPackage header with an envelope, then WKB.
    blob = rows[0][1]
    magic, version, flags, srs, minx, maxx, miny, maxy = struct.unpack(
        '<2sBBi4d', blob[:40]
    )
    assert (magic, version, flags, srs) == (b'GP', 0, 3, 4326)
    geom = from_wkb(blob[40:])
    assert geom.geom_type == 'MultiPolygon' and geom.equals(SQUARE)
    assert (minx, miny, maxx, maxy) == SQUARE.bounds
    bounds = db.execute('SELECT min_x, min_y, max_x, max_y FROM gpkg_contents')
    assert bounds.fetchone() == pytest.approx((-118.14, 34.18, -118.119, 34.181))
    db.close()


def test_geopackage_gives_each_kind_of_geometry_a_layer(tmp_path):
    path = write_geopackage(_collection(), tmp_path / 'my assets.gpkg')
    db = sqlite3.connect(path)
    layers = dict(
        db.execute('SELECT table_name, geometry_type_name FROM gpkg_geometry_columns')
    )
    db.close()
    assert layers == {
        'my_assets_polygons': 'MULTIPOLYGON',
        'my_assets_points': 'POINT',
        'my_assets_lines': 'LINESTRING',
    }
    pyogrio = pytest.importorskip('pyogrio')
    frame = pyogrio.read_dataframe(path, layer='my_assets_polygons')
    assert len(frame) == 2 and frame.crs.to_epsg() == 4326
    assert list(frame['views']) == [4, 2]


def test_shapefiles_are_split_by_geometry_with_readable_short_names(tmp_path):
    files = write_shapefiles(_collection(), tmp_path, 'assets')
    names = sorted(p.name for p in files)
    assert names == sorted(
        [
            f'assets_{kind}{ext}'
            for kind in ('points', 'lines', 'polygons')
            for ext in ('.shp', '.shx', '.dbf', '.prj', '.cpg')
        ]
        + ['assets_field_names.txt']
    )
    assert all(p.is_file() for p in files)
    with shapefile.Reader(str(tmp_path / 'assets_polygons.shp')) as reader:
        assert reader.shapeTypeName == 'POLYGON' and len(reader) == 2
        fields = [f[0] for f in reader.fields[1:]]
        record = reader.record(0).as_dict()
    # The shared model prefix goes before the names are cut to 10 characters.
    assert fields[:5] == ['id', 'asset_type', 'chs_level', 'chs_confid', 'justificat']
    assert record['chs_level'] == '2' and record['views'] == 4
    assert len(record['justificat']) == 254
    note = (tmp_path / 'assets_field_names.txt').read_text()
    assert 'chs_confid  gemini_chs_confidence' in note
    assert 'GCS_WGS_1984' in (tmp_path / 'assets_polygons.prj').read_text()
    assert not list(tmp_path.glob('*.rapidtools.json'))

    single = write_shapefiles(_collection(mixed=False), tmp_path / 'one', 'assets')
    assert 'assets.shp' in [p.name for p in single]


def test_short_names_stay_distinct():
    names = exports._short_names(
        ['id', 'views', 'gemini_chs_level', 'gemini_chs_levels', 'a_long_single_name']
    )
    assert names['views'] == 'views' and names['id'] == 'id'
    assert names['gemini_chs_level'] == 'chs_level'
    assert names['gemini_chs_levels'] == 'chs_levels'
    assert names['a_long_single_name'] == 'a_long_sin'
    clash = exports._short_names(['x_abcdefghijkl', 'x_abcdefghijkm', 'abcdefghij'])
    assert len(set(clash.values())) == 3
    assert all(len(v) <= 10 for v in clash.values())


def test_kml_holds_every_asset_with_its_attributes(tmp_path):
    path = write_kml(_collection(), tmp_path / 'assets.kml')
    ns = {'k': 'http://www.opengis.net/kml/2.2'}
    root = ET.parse(path).getroot()
    marks = root.findall('.//k:Placemark', ns)
    assert [m.find('k:name', ns).text for m in marks] == ['a1', 'a2', 'a3', 'a4']
    data = {
        d.get('name'): d.find('k:value', ns).text
        for d in marks[0].findall('.//k:Data', ns)
    }
    assert data['gemini_chs_level'] == '2' and data['note'].startswith('Ünïcode "q')
    assert data['sequence_ids'] == '["s1", "s2"]'
    assert marks[0].find('k:Polygon', ns) is not None
    assert len(marks[1].findall('k:MultiGeometry/k:Polygon', ns)) == 2
    assert marks[2].find('k:Point/k:coordinates', ns).text.startswith('-118.1350000,')
    assert marks[3].find('k:LineString', ns) is not None
    # None is left out rather than written as text:
    assert 'views' not in {d.get('name') for d in marks[3].findall('.//k:Data', ns)}


def test_csv_has_a_point_the_attributes_and_the_outline(tmp_path):
    path = write_csv(_collection(), tmp_path / 'assets.csv')
    assert path.read_bytes().startswith(b'\xef\xbb\xbf')  # Excel reads UTF-8
    with path.open(encoding='utf-8-sig', newline='') as handle:
        rows = list(csv.DictReader(handle))
    assert list(rows[0])[:3] == ['id', 'longitude', 'latitude']
    assert list(rows[0])[-1] == 'geometry_wkt'
    assert [r['id'] for r in rows] == ['a1', 'a2', 'a3', 'a4']
    assert SQUARE.contains(
        Point(float(rows[0]['longitude']), float(rows[0]['latitude']))
    )
    assert rows[0]['views'] == '4' and rows[0]['flagged'] == 'True'
    assert rows[0]['sequence_ids'] == '["s1", "s2"]' and rows[3]['views'] == ''
    assert from_wkt(rows[1]['geometry_wkt']).equals(TWO)


def test_export_assets_converts_once_and_again_after_a_change(tmp_path, monkeypatch):
    source = _geojson(tmp_path)
    out = tmp_path / 'exports'
    assert export_assets(source, 'geojson', out) == [source]
    [gpkg] = export_assets(source, 'gpkg', out)
    assert gpkg == out / 'assets_inferred.gpkg'
    [kml] = export_assets(source, 'kml', out)
    [table] = export_assets(source, 'csv', out, name='table')
    assert (kml.name, table.name) == ('assets_inferred.kml', 'table.csv')
    parts = export_assets(source, 'shp', out)
    assert len(parts) == 16

    calls = []
    real = exports.write_geopackage
    monkeypatch.setattr(
        exports, 'write_geopackage', lambda *a, **k: calls.append(1) or real(*a, **k)
    )
    assert export_assets(source, 'gpkg', out) == [gpkg] and calls == []
    # A newer source, or a lost export, is converted again.
    import os

    later = gpkg.stat().st_mtime + 10
    os.utime(source, (later, later))
    assert export_assets(source, 'gpkg', out) == [gpkg] and calls == [1]
    gpkg.unlink()
    marker = out / '.assets_inferred.gpkg.done'
    os.utime(marker, (later + 10, later + 10))
    assert export_assets(source, 'gpkg', out) == [gpkg] and calls == [1, 1]

    with pytest.raises(ValueError, match='Unknown format'):
        export_assets(source, 'dxf', out)
    empty = tmp_path / 'empty.geojson'
    empty.write_text('{"type": "FeatureCollection", "features": []}')
    with pytest.raises(ValueError, match='holds no assets'):
        export_assets(empty, 'gpkg', out)


def test_bundle_numbers_repeated_names_and_stores_images_as_they_are(tmp_path):
    source = _geojson(tmp_path)
    image = tmp_path / 'basemap.tif'
    image.write_bytes(b'II*\x00' + b'\x01' * 2000)
    archive = bundle(
        [
            (source, 'assets.geojson'),
            (source, 'assets.geojson'),
            (image, 'basemap.tif'),
        ],
        tmp_path / 'deep' / 'all.zip',
    )
    with zipfile.ZipFile(archive) as z:
        assert z.namelist() == ['assets.geojson', 'assets_1.geojson', 'basemap.tif']
        assert z.getinfo('basemap.tif').compress_type == zipfile.ZIP_STORED
        assert z.getinfo('assets.geojson').compress_type == zipfile.ZIP_DEFLATED
        assert z.read('basemap.tif') == image.read_bytes()
