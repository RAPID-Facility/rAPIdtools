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
# 12-07-2026

"""
Result files of the GUI in other GIS formats.

The workflow writes its assets as GeoJSON. :func:`export_assets` rewrites
such a file as a GeoPackage, a shapefile, a KML file or a CSV table, and
:func:`bundle` packs several files into one zip archive. The writers need
nothing beyond what rapidtools already depends on.

Example:
    >>> from rapidtools.gui.exports import export_assets
    >>>
    >>> export_assets('output/assets_inferred.geojson', 'gpkg', 'output/exports')
    [PosixPath('output/exports/assets_inferred.gpkg')]
"""

from __future__ import annotations

import csv
import json
import sqlite3
import struct
import zipfile
from collections import Counter
from collections.abc import Iterable
from pathlib import Path
from typing import Any
from xml.sax.saxutils import escape

from shapely import force_2d, to_wkb
from shapely.geometry.base import BaseGeometry

from rapidtools.core import PhysicalAsset, PhysicalAssetCollection

# The formats a GeoJSON result can be downloaded in, in menu order.
EXPORT_FORMATS: dict[str, dict[str, str]] = {
    'geojson': {
        'label': 'GeoJSON',
        'suffix': '.geojson',
        'description': 'The file as it was written. Opens in any GIS and on the web.',
    },
    'gpkg': {
        'label': 'GeoPackage',
        'suffix': '.gpkg',
        'description': 'One file for QGIS and ArcGIS, with full attribute names and '
        'long text.',
    },
    'shp': {
        'label': 'Shapefile',
        'suffix': '.zip',
        'description': 'Zipped, for older GIS software. Attribute names are cut to 10 '
        'characters and text to 254; a note in the zip lists the full names.',
    },
    'kml': {
        'label': 'KML',
        'suffix': '.kml',
        'description': 'For Google Earth and Google Maps.',
    },
    'csv': {
        'label': 'CSV',
        'suffix': '.csv',
        'description': 'A table for Excel, with the longitude and latitude of each '
        'asset and its outline as text.',
    },
}

# Files that are already compressed are stored in a zip as they are.
_STORED_SUFFIXES = {'.tif', '.tiff', '.jpg', '.jpeg', '.png', '.zip', '.gpkg', '.kmz'}
_WGS84_WKT = (
    'GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,'
    'AUTHORITY["EPSG","7030"]],AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,'
    'AUTHORITY["EPSG","8901"]],UNIT["degree",0.0174532925199433,'
    'AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]]'
)
# Geometry families: a shapefile, and a GeoPackage layer, holds one of them.
_FAMILIES = {
    'Point': 'points',
    'MultiPoint': 'points',
    'LineString': 'lines',
    'MultiLineString': 'lines',
    'LinearRing': 'lines',
    'Polygon': 'polygons',
    'MultiPolygon': 'polygons',
}
_SKIPPED_ATTRIBUTES = ('image_assets',)


def export_assets(
    source: str | Path, fmt: str, folder: str | Path, name: str | None = None
) -> list[Path]:
    """
    Rewrite a GeoJSON file of assets in another format.

    Args:
        source (str | Path): The GeoJSON file, in longitude and latitude.
        fmt (str): An :data:`EXPORT_FORMATS` key. ``'geojson'`` returns the
            source itself.
        folder (str | Path): Where the new files are written.
        name (str | None): File name without extension. Defaults to the name
            of ``source``.

    Returns:
        list[Path]: The files of the export: one for GeoPackage, KML and
        CSV, the parts of every shapefile plus a note on shortened names for
        ``'shp'``. An export that is newer than ``source`` is reused.

    Raises:
        ValueError: If ``fmt`` is unknown or the file holds no assets.

    Example:
        >>> export_assets('output/assets_final.geojson', 'shp', 'output/exports')
        [PosixPath('output/exports/assets_final.shp'), ...]
    """
    source = Path(source)
    if fmt not in EXPORT_FORMATS:
        raise ValueError(
            f'Unknown format {fmt!r}. Choose one of: {", ".join(EXPORT_FORMATS)}.'
        )
    if fmt == 'geojson':
        return [source]
    folder = Path(folder)
    name = name or source.stem
    marker = folder / f'.{name}.{fmt}.done'
    if marker.is_file() and marker.stat().st_mtime >= source.stat().st_mtime:
        listed = [folder / line for line in marker.read_text().splitlines() if line]
        if listed and all(path.is_file() for path in listed):
            return listed
    collection = PhysicalAssetCollection.from_geojson(source)
    if len(collection) == 0:
        raise ValueError(f'{source.name} holds no assets to export.')
    folder.mkdir(parents=True, exist_ok=True)
    if fmt == 'gpkg':
        written = [write_geopackage(collection, folder / f'{name}.gpkg')]
    elif fmt == 'kml':
        written = [write_kml(collection, folder / f'{name}.kml', title=name)]
    elif fmt == 'csv':
        written = [write_csv(collection, folder / f'{name}.csv')]
    else:
        written = write_shapefiles(collection, folder, name)
    marker.write_text('\n'.join(path.name for path in written))
    return written


def bundle(files: Iterable[tuple[Path, str]], target: str | Path) -> Path:
    """
    Pack files into a zip archive.

    Args:
        files (Iterable[tuple[Path, str]]): Each file with the name it gets
            inside the archive. A name used twice gets a number.
        target (str | Path): The archive to write.

    Returns:
        Path: ``target``.

    Example:
        >>> bundle([(Path('out/a.geojson'), 'a.geojson')], 'out/results.zip')
        PosixPath('out/results.zip')
    """
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    used: set[str] = set()
    with zipfile.ZipFile(target, 'w', allowZip64=True) as archive:
        for path, arcname in files:
            base, counter = arcname, 1
            while arcname in used:
                stem, dot, rest = base.partition('.')
                arcname = f'{stem}_{counter}{dot}{rest}'
                counter += 1
            used.add(arcname)
            stored = Path(arcname).suffix.lower() in _STORED_SUFFIXES
            archive.write(
                path,
                arcname,
                compress_type=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED,
            )
    return target


# ---------------------------------------------------------------- shapefile
def write_shapefiles(
    collection: PhysicalAssetCollection, folder: str | Path, name: str
) -> list[Path]:
    """
    Write a collection as one shapefile per kind of geometry.

    A shapefile holds points, lines or polygons, not a mix. A collection of
    one kind becomes ``<name>.shp``; a mixed one becomes ``<name>_points``,
    ``<name>_lines`` and ``<name>_polygons``. Names the format shortened are
    listed in ``<name>_field_names.txt``.

    Args:
        collection (PhysicalAssetCollection): The assets.
        folder (str | Path): Where the files are written.
        name (str): File name without extension.

    Returns:
        list[Path]: Every file written.

    Example:
        >>> [p.name for p in write_shapefiles(collection, 'out', 'assets')]
        ['assets.shp', 'assets.shx', 'assets.dbf', 'assets.prj']
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    groups = _by_family(collection)
    written: list[Path] = []
    notes: list[str] = []
    for family, assets in groups.items():
        stem = name if len(groups) == 1 else f'{name}_{family}'
        short = _short_names(list(_columns(assets)))
        part = PhysicalAssetCollection()
        for asset in assets:
            part.add(
                PhysicalAsset(
                    id=asset.id,
                    geometry=asset.geometry,
                    attributes={
                        short[str(key)]: value
                        for key, value in asset.attributes.items()
                        if str(key) in short
                    },
                )
            )
        shp = folder / f'{stem}.shp'
        part.to_shapefile(shp)
        cpg = shp.with_suffix('.cpg')
        cpg.write_text('UTF-8')
        written += [shp.with_suffix(ext) for ext in ('.shp', '.shx', '.dbf', '.prj')]
        written.append(cpg)
        PhysicalAssetCollection._shapefile_sidecar_path(shp).unlink(missing_ok=True)
        renamed = {full: name_ for full, name_ in short.items() if full != name_}
        if renamed:
            notes.append(f'{stem}.shp')
            notes += [f'  {name_:<10}  {full}' for full, name_ in renamed.items()]
    if notes:
        note = folder / f'{name}_field_names.txt'
        note.write_text(
            'A shapefile allows 10 characters for a field name and 254 for a '
            'text value.\nThese names were shortened (short name, full name):\n\n'
            + '\n'.join(notes)
            + '\n',
            encoding='utf-8',
        )
        written.append(note)
    return written


def _short_names(keys: list[str]) -> dict[str, str]:
    """
    Field names of at most 10 characters for a shapefile.

    A name that fits is kept. Longer names first lose a leading word they
    share with another long name, which is the model prefix of inference
    results, and are then cut; a number keeps the results distinct.

    Example:
        >>> names = _short_names(['views', 'gemini_chs_level', 'gemini_justification'])
        >>> names['gemini_chs_level'], names['gemini_justification']
        ('chs_level', 'justificat')
    """
    long_keys = [key for key in keys if len(key) > 10]
    leading = Counter(key.split('_', 1)[0] for key in long_keys if '_' in key)
    taken = {'id'} | {key.lower() for key in keys if len(key) <= 10}
    names: dict[str, str] = {}
    for key in keys:
        if len(key) <= 10:
            names[key] = key
            continue
        head, _, rest = key.partition('_')
        base = rest if rest and leading[head] > 1 else key
        name, counter = base[:10], 1
        while name.lower() in taken:
            suffix = str(counter)
            name = f'{base[: 10 - len(suffix)]}{suffix}'
            counter += 1
        taken.add(name.lower())
        names[key] = name
    return names


# --------------------------------------------------------------- GeoPackage
def write_geopackage(collection: PhysicalAssetCollection, path: str | Path) -> Path:
    """
    Write a collection as a GeoPackage, the single-file format of QGIS.

    Attribute names and text keep their full length. A collection with one
    kind of geometry becomes one layer named after the file; a mixed one
    becomes a layer for its points, its lines and its polygons.

    Args:
        collection (PhysicalAssetCollection): The assets, in longitude and
            latitude.
        path (str | Path): The ``.gpkg`` file to write. An existing file is
            replaced.

    Returns:
        Path: ``path``.

    Example:
        >>> write_geopackage(collection, 'out/assets.gpkg')
        PosixPath('out/assets.gpkg')
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.unlink(missing_ok=True)
    groups = _by_family(collection)
    db = sqlite3.connect(path)
    try:
        db.executescript(_GPKG_SCHEMA)
        db.execute(
            'INSERT INTO gpkg_spatial_ref_sys VALUES (?, ?, ?, ?, ?, ?)',
            ('WGS 84', 4326, 'EPSG', 4326, _WGS84_WKT, 'longitude and latitude'),
        )
        db.execute(
            'INSERT INTO gpkg_spatial_ref_sys VALUES (?, ?, ?, ?, ?, ?)',
            ('Undefined Cartesian SRS', -1, 'NONE', -1, 'undefined', None),
        )
        db.execute(
            'INSERT INTO gpkg_spatial_ref_sys VALUES (?, ?, ?, ?, ?, ?)',
            ('Undefined geographic SRS', 0, 'NONE', 0, 'undefined', None),
        )
        for family, assets in groups.items():
            layer = path.stem if len(groups) == 1 else f'{path.stem}_{family}'
            _write_gpkg_layer(db, _sql_name(layer), family, assets)
        db.commit()
    finally:
        db.close()
    return path


_GPKG_SCHEMA = """
PRAGMA application_id = 1196444487;
PRAGMA user_version = 10300;
CREATE TABLE gpkg_spatial_ref_sys (
  srs_name TEXT NOT NULL, srs_id INTEGER NOT NULL PRIMARY KEY,
  organization TEXT NOT NULL, organization_coordsys_id INTEGER NOT NULL,
  definition TEXT NOT NULL, description TEXT);
CREATE TABLE gpkg_contents (
  table_name TEXT NOT NULL PRIMARY KEY, data_type TEXT NOT NULL,
  identifier TEXT UNIQUE, description TEXT DEFAULT '',
  last_change DATETIME NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
  min_x DOUBLE, min_y DOUBLE, max_x DOUBLE, max_y DOUBLE, srs_id INTEGER,
  CONSTRAINT fk_gc_r_srs_id FOREIGN KEY (srs_id)
    REFERENCES gpkg_spatial_ref_sys(srs_id));
CREATE TABLE gpkg_geometry_columns (
  table_name TEXT NOT NULL, column_name TEXT NOT NULL,
  geometry_type_name TEXT NOT NULL, srs_id INTEGER NOT NULL,
  z TINYINT NOT NULL, m TINYINT NOT NULL,
  CONSTRAINT pk_geom_cols PRIMARY KEY (table_name, column_name),
  CONSTRAINT uk_gc_table_name UNIQUE (table_name),
  CONSTRAINT fk_gc_tn FOREIGN KEY (table_name) REFERENCES gpkg_contents(table_name),
  CONSTRAINT fk_gc_srs FOREIGN KEY (srs_id) REFERENCES gpkg_spatial_ref_sys(srs_id));
"""
_GPKG_MULTI = {
    'points': ('POINT', 'MULTIPOINT'),
    'lines': ('LINESTRING', 'MULTILINESTRING'),
    'polygons': ('POLYGON', 'MULTIPOLYGON'),
    'other': ('GEOMETRY', 'GEOMETRY'),
}


def _write_gpkg_layer(
    db: sqlite3.Connection, layer: str, family: str, assets: list[PhysicalAsset]
) -> None:
    """Create one feature table of a GeoPackage and fill it."""
    columns = _columns(assets)
    types = {key: _sql_type(values) for key, values in columns.items()}
    names = _unique_names(['asset_id', *columns], reserved={'fid', 'geom'})
    single, multi = _GPKG_MULTI[family]
    any_multi = any(a.geometry.geom_type.startswith('Multi') for a in assets)
    geometry_type = multi if any_multi else single

    declared = ', '.join(
        f'"{names[key]}" {types[key]}' for key in columns if key in names
    )
    db.execute(
        f'CREATE TABLE "{layer}" (fid INTEGER PRIMARY KEY AUTOINCREMENT NOT NULL, '
        f'geom BLOB, "{names["asset_id"]}" TEXT{", " + declared if declared else ""})'
    )
    bounds = [float('inf'), float('inf'), float('-inf'), float('-inf')]
    column_sql = ', '.join(f'"{names[key]}"' for key in ['asset_id', *columns])
    marks = ', '.join('?' for _ in range(len(columns) + 2))
    rows = []
    for asset in assets:
        geom = force_2d(asset.geometry)
        if any_multi and not geom.geom_type.startswith('Multi'):
            geom = _as_multi(geom)
        minx, miny, maxx, maxy = geom.bounds
        bounds = [
            min(bounds[0], minx),
            min(bounds[1], miny),
            max(bounds[2], maxx),
            max(bounds[3], maxy),
        ]
        # GeoPackage binary: magic, version, flags (little endian, with an
        # x/y envelope), reference system, envelope, then standard WKB.
        header = struct.pack('<2sBBi4d', b'GP', 0, 3, 4326, minx, maxx, miny, maxy)
        blob = header + to_wkb(geom, byte_order=1, output_dimension=2)
        values = [_sql_value(asset.attributes.get(key), types[key]) for key in columns]
        rows.append((blob, str(asset.id), *values))
    db.executemany(f'INSERT INTO "{layer}" (geom, {column_sql}) VALUES ({marks})', rows)
    db.execute(
        'INSERT INTO gpkg_contents (table_name, data_type, identifier, min_x, min_y, '
        "max_x, max_y, srs_id) VALUES (?, 'features', ?, ?, ?, ?, ?, 4326)",
        (layer, layer, *bounds),
    )
    db.execute(
        'INSERT INTO gpkg_geometry_columns VALUES (?, ?, ?, 4326, 0, 0)',
        (layer, 'geom', geometry_type),
    )


def _as_multi(geom: BaseGeometry) -> BaseGeometry:
    """Wrap a single geometry as the matching multi-part one."""
    from shapely.geometry import MultiLineString, MultiPoint, MultiPolygon

    wrappers = {
        'Point': MultiPoint,
        'LineString': MultiLineString,
        'LinearRing': MultiLineString,
        'Polygon': MultiPolygon,
    }
    wrapper = wrappers.get(geom.geom_type)
    return wrapper([geom]) if wrapper else geom


def _sql_name(name: str) -> str:
    """A table or column name that is safe inside double quotes."""
    cleaned = ''.join(ch if ch.isalnum() or ch == '_' else '_' for ch in str(name))
    return cleaned or 'layer'


def _unique_names(keys: list[str], reserved: set[str]) -> dict[str, str]:
    """Map attribute keys to distinct SQL column names."""
    taken = {name.lower() for name in reserved}
    names: dict[str, str] = {}
    for key in keys:
        base = _sql_name(key)
        name, counter = base, 1
        while name.lower() in taken:
            name = f'{base}_{counter}'
            counter += 1
        taken.add(name.lower())
        names[key] = name
    return names


def _sql_type(values: list[Any]) -> str:
    """The narrowest SQL type that holds every value of a column."""
    present = [v for v in values if v is not None]
    if present and all(isinstance(v, bool) for v in present):
        return 'BOOLEAN'
    if present and all(isinstance(v, int) and not isinstance(v, bool) for v in present):
        return 'INTEGER'
    if present and all(
        isinstance(v, (int, float)) and not isinstance(v, bool) for v in present
    ):
        return 'REAL'
    return 'TEXT'


def _sql_value(value: Any, sql_type: str) -> Any:
    """Coerce an attribute value to what its column stores."""
    if value is None:
        return None
    if sql_type == 'BOOLEAN':
        return int(bool(value))
    if sql_type in ('INTEGER', 'REAL'):
        return value
    return _text(value)


# ---------------------------------------------------------------------- KML
def write_kml(
    collection: PhysicalAssetCollection, path: str | Path, title: str = ''
) -> Path:
    """
    Write a collection as a KML file for Google Earth.

    Each asset becomes a placemark named by its ID, with its attributes as
    extended data, which Google Earth shows in the balloon.

    Args:
        collection (PhysicalAssetCollection): The assets, in longitude and
            latitude.
        path (str | Path): The ``.kml`` file to write.
        title (str): Name of the document. Defaults to the file name.

    Returns:
        Path: ``path``.

    Example:
        >>> write_kml(collection, 'out/assets.kml')
        PosixPath('out/assets.kml')
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        '<?xml version="1.0" encoding="UTF-8"?>',
        '<kml xmlns="http://www.opengis.net/kml/2.2">',
        '<Document>',
        f'<name>{escape(title or path.stem)}</name>',
        '<Style id="asset"><LineStyle><color>ffffe637</color><width>2</width>'
        '</LineStyle><PolyStyle><color>40ffe637</color></PolyStyle></Style>',
    ]
    for asset in collection:
        geom = asset.geometry
        if geom is None or geom.is_empty:
            continue
        lines.append('<Placemark>')
        lines.append(f'<name>{escape(str(asset.id))}</name>')
        lines.append('<styleUrl>#asset</styleUrl>')
        data = [
            f'<Data name="{escape(str(key), {chr(34): "&quot;"})}">'
            f'<value>{escape(_text(value))}</value></Data>'
            for key, value in asset.attributes.items()
            if key not in _SKIPPED_ATTRIBUTES and value is not None
        ]
        if data:
            lines.append('<ExtendedData>' + ''.join(data) + '</ExtendedData>')
        lines.append(_kml_geometry(force_2d(geom)))
        lines.append('</Placemark>')
    lines += ['</Document>', '</kml>', '']
    path.write_text('\n'.join(lines), encoding='utf-8')
    return path


def _kml_coords(coords: Any) -> str:
    """Coordinates as KML wants them: ``lon,lat`` pairs separated by spaces."""
    return ' '.join(f'{x:.7f},{y:.7f}' for x, y, *_ in coords)


def _kml_geometry(geom: BaseGeometry) -> str:
    """One geometry as a KML element."""
    kind = geom.geom_type
    if kind == 'Point':
        return f'<Point><coordinates>{_kml_coords(geom.coords)}</coordinates></Point>'
    if kind in ('LineString', 'LinearRing'):
        return (
            '<LineString><tessellate>1</tessellate><coordinates>'
            f'{_kml_coords(geom.coords)}</coordinates></LineString>'
        )
    if kind == 'Polygon':
        rings = (
            '<outerBoundaryIs><LinearRing><coordinates>'
            f'{_kml_coords(geom.exterior.coords)}'
            '</coordinates></LinearRing></outerBoundaryIs>'
        )
        for hole in geom.interiors:
            rings += (
                '<innerBoundaryIs><LinearRing><coordinates>'
                f'{_kml_coords(hole.coords)}'
                '</coordinates></LinearRing></innerBoundaryIs>'
            )
        return f'<Polygon><tessellate>1</tessellate>{rings}</Polygon>'
    parts = ''.join(_kml_geometry(part) for part in getattr(geom, 'geoms', []))
    return f'<MultiGeometry>{parts}</MultiGeometry>'


# ---------------------------------------------------------------------- CSV
def write_csv(collection: PhysicalAssetCollection, path: str | Path) -> Path:
    """
    Write a collection as a CSV table that opens in Excel.

    The columns are the asset ID, the longitude and latitude of a point
    inside each asset, every attribute, and the geometry as WKT text.

    Args:
        collection (PhysicalAssetCollection): The assets, in longitude and
            latitude.
        path (str | Path): The ``.csv`` file to write.

    Returns:
        Path: ``path``.

    Example:
        >>> write_csv(collection, 'out/assets.csv')
        PosixPath('out/assets.csv')
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    assets = [a for a in collection if a.geometry is not None]
    columns = _columns(assets)
    fixed = {'id', 'longitude', 'latitude', 'geometry_wkt'}
    names = _unique_names(list(columns), reserved=fixed)
    header = ['id', 'longitude', 'latitude', *names.values(), 'geometry_wkt']
    # The byte order mark makes Excel read the file as UTF-8.
    with path.open('w', encoding='utf-8-sig', newline='') as handle:
        writer = csv.writer(handle)
        writer.writerow(header)
        for asset in assets:
            geom = asset.geometry
            point = None if geom.is_empty else geom.representative_point()
            writer.writerow(
                [
                    asset.id,
                    '' if point is None else f'{point.x:.7f}',
                    '' if point is None else f'{point.y:.7f}',
                    *(_cell(asset.attributes.get(key)) for key in columns),
                    geom.wkt,
                ]
            )
    return path


def _cell(value: Any) -> Any:
    """A CSV cell: numbers stay numbers, the rest becomes text."""
    if value is None:
        return ''
    if isinstance(value, (bool, int, float)):
        return value
    return _text(value)


# ------------------------------------------------------------------ shared
def _by_family(collection: PhysicalAssetCollection) -> dict[str, list[PhysicalAsset]]:
    """Group the assets that have a geometry by points, lines and polygons."""
    groups: dict[str, list[PhysicalAsset]] = {}
    for asset in collection:
        geom = asset.geometry
        if geom is None or geom.is_empty:
            continue
        groups.setdefault(_FAMILIES.get(geom.geom_type, 'other'), []).append(asset)
    if not groups:
        raise ValueError('None of the assets has a geometry to export.')
    return groups


def _columns(assets: list[PhysicalAsset]) -> dict[str, list[Any]]:
    """Every attribute of the assets, in first-seen order, with its values."""
    columns: dict[str, list[Any]] = {}
    for asset in assets:
        for key in asset.attributes:
            if key not in _SKIPPED_ATTRIBUTES:
                columns.setdefault(str(key), [])
    for asset in assets:
        for key, values in columns.items():
            values.append(asset.attributes.get(key))
    return columns


def _text(value: Any) -> str:
    """Text for a value: lists and dictionaries become JSON."""
    if isinstance(value, (dict, list, tuple)):
        return json.dumps(value, default=str, ensure_ascii=False)
    return str(value)
