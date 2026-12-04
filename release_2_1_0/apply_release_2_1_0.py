"""Turn a WINDPROF v2 daily file into its release 2.1.0 form.

The WFIP3 files on the Wind Data Hub are made in two stages: the windprof package writes the daily files, and this
script then updates them. It changes metadata and flags and one data variable:
- the attributes that WDH Data Standards v3.0 asks for;
- merged flags become 3 (missing) where the merged variable holds the fill value;
- the surface_met bit of instrument_availability is set where a surface variable has a value;
- flag 2 (bad) marks Nantucket's lidar z02 in the periods of nant_z02_bad_hours.csv and Block Island's lidar z01 from
  13:30 to 16:40 UTC on 2024-05-22, each with the merged values made from it, and the Nantucket radar's speed and
  direction during its May 2025 relay fault;
- two method attributes that describe the values wrongly are corrected (METHOD_FIXES);
- surface_humidity above 100 % is stored as 100 %. No other data value changes;
- time becomes an unlimited dimension, as WDH Data Standards Sect. 4 requires.

The source file is rewritten with time unlimited, keeping every value, name, type and attribute, and the new file is then
edited in place. verify_release_2_1_0.py checks that every other array is unchanged.

    python apply_release_2_1_0.py SRC.nc OUT_DIR --provenance provenance/nant.20240218.json
"""
import argparse
import csv
import json
import os
import h5py
from datetime import datetime, timezone

import numpy as np
from netCDF4 import Dataset, num2date

PRODUCT_VERSION = '2.1.0'
SCHEMA_VERSION = 'wdh-windprof-1.0'
FILL = -9999
ROR_PNNL = 'https://ror.org/05h992307'
PREPRINT = 'https://doi.org/10.5194/egusphere-2026-5984'
# pyproj 3.7.1 / PROJ 9.5.1: CRS.from_epsg(4326).to_wkt('WKT1_GDAL')
CRS_WKT = ('GEOGCS["WGS 84",DATUM["WGS_1984",SPHEROID["WGS 84",6378137,298.257223563,AUTHORITY["EPSG","7030"]],'
           'AUTHORITY["EPSG","6326"]],PRIMEM["Greenwich",0,AUTHORITY["EPSG","8901"]],'
           'UNIT["degree",0.0174532925199433,AUTHORITY["EPSG","9122"]],AUTHORITY["EPSG","4326"]]')

# The served source and keywords name every instrument type at every site; 2.1.0 names only the
# site's own (the radar is at Nantucket and Block Island only, and Block Island's 10 m wind is a
# propeller-vane, not a sonic).
SERVED_SOURCE = ('Merged 10-minute wind and turbulence profiles from scanning and profiling Doppler lidar VAD '
                 'retrievals, 915 MHz radar wind profiler consensus winds, and sonic anemometer statistics.')
SERVED_KEYWORDS = ('wind profile, atmospheric boundary layer, Doppler lidar, radar wind profiler, sonic anemometer, '
                   'turbulence, offshore wind energy, WFIP3')
NO_RADAR_SOURCE = ('Merged 10-minute wind and turbulence profiles from scanning and profiling Doppler lidar VAD '
                   'retrievals and sonic anemometer statistics.')
NO_RADAR_KEYWORDS = ('wind profile, atmospheric boundary layer, Doppler lidar, sonic anemometer, turbulence, '
                     'offshore wind energy, WFIP3')

# The October 2026 Nantucket files hold a history entry after a bare newline; Sect. 7.1 joins
# entries with ' ;\n '. Only that join changes; every entry's text is kept (HIST_2_0_2).
# The served description of every merged flag claims agreement and physical tests. In
# quality_control.py the merged ws and wd flags get the agreement test only (the sigma_u/|u| test
# never fires: no profile carries std_u), the turbulence flags get neither, and w gets both
# (|w| > 7 m/s), so w keeps the served text.
OLD_MERGED_DESC = 'Quality flags based on inter-instrument agreement and physical validation'
NEW_MERGED_DESC = {'wind_speed': 'Quality flags based on inter-instrument agreement',
                   'wind_direction': 'Quality flags based on inter-instrument agreement'}
NEW_TURB_DESC = 'Quality flags for the merged value'
HIST_2_0_2 = ('.\n2026-10-20T22:58:40Z: ', '. ;\n 2026-10-20T22:58:40Z: ')
# The Nantucket files were created before the exporter wrote the bare status_flag, and their
# qc_turbulent_kinetic_energy_* flags were given it in place, which their history does not say.
NANT_STATUS_FLAG = ('; the qc_turbulent_kinetic_energy_* standard_name had been changed to status_flag '
                    'in place after the file was created')
# The served title is the same at all four sites; 2.1.0 adds the site and campaign, as in the
# standard's example (Sect. 7.2), keeping the served wording.
SERVED_TITLE = 'Multi-Instrument Merged Wind and Turbulence Profiles'
# A bit is set for every instrument with data in the window (discovery_and_export.py), including
# the Nantucket radar in the week it is excluded from the merge, so 'contributing' is not what the
# bits record.
SERVED_IA_LONG_NAME = 'Bitmask of instruments contributing at each time'
IA_LONG_NAME = 'Bitmask of instruments with data at each time'
# radars.py gives each 10-minute window the one consensus record that overlaps it most and never
# averages records, while the radar variables say 'time: mean' over the window.
RADAR_COMMENT = ('Each value is the NOAA PSL consensus record that overlaps the 10-minute window most, '
                 'so adjacent windows can hold the same record.')
# Funding text: the WHOI award is DE-EE0009424 in the OSTI records, and the NOAA program is the
# Atmospheric Science for a Resilient Environment Program.
FUNDING_FIXES = (('NOAA Atmospheric Science for Renewable Energy Program',
                  'NOAA Atmospheric Science for a Resilient Environment Program'),
                 ('DOE contract DE-EE0009424405 to', 'DOE contract DE-EE0009424 to'))

# Per-site facts: variable suffixes, datastreams, and the corrections of windprof/config.py.
NO_CAL = 'The input datastreams carry no calibration coefficients or dates. '
SITES = {
    'nant': {
        'name': 'Nantucket',
        'datastream': 'nant.windprof.z01.c1',
        # variable suffix -> input datastream
        'streams': {
            'lidar_z01': 'nant.lidar.z01.a0',
            'lidar_z02': 'nant.lidar.z02.a0',
            'lidar_z03': 'nant.lidar.z03.00',
            'met_z02': 'nant.met.z02.a0',
            'radar': 'nant.rwp.z01.00',
        },
        'surface_stream': 'nant.met.z05.c1',
        'source': SERVED_SOURCE, 'keywords': SERVED_KEYWORDS,
        # u_std and v_std are east-west and north-south only at these instruments. The scanning
        # lidars' values are in the instrument's azimuth frame (z01 about 83 degrees from true
        # north, z02 about 4), and the merged values mix frames, so they get no standard_name.
        'geographic_std': ('lidar_z03', 'met_z02'),
        # From windprof/config.py (wind_corrections, anemometer_corrections, w_sign_corrections).
        'calibration': NO_CAL + (
            'WINDPROF applies these corrections at this site: wind direction of nant.lidar.z01.a0 -97.14 '
            'degrees (-80.8 homepoint calibration (Newsom 2024) and -16.34 empirical); nant.lidar.z02.a0 -4 degrees (empirical); '
            'nant.met.z02.a0 rotated 28 degrees clockwise; vertical-velocity sign reversed for '
            'nant.lidar.z03.00, nant.rwp.z01.00 and nant.met.z02.a0.'),
    },
    'bloc': {
        'name': 'Block Island',
        'datastream': 'bloc.windprof.z01.c1',
        'streams': {
            'lidar_z01': 'bloc.lidar.z01.a0',
            'lidar_z03': 'bloc.lidar.z03.00',
            'met_z01': 'bloc.met.z01.c1',
            'radar': 'bloc.rwp.z01.00',
        },
        # The 10 m wind and the surface variables come from the same datastream.
        'surface_stream': 'bloc.met.z01.c1',
        'source': ('Merged 10-minute wind and turbulence profiles from scanning and profiling Doppler lidar VAD '
                   'retrievals, 915 MHz radar wind profiler consensus winds, and 10 m propeller-vane anemometer winds.'),
        'keywords': ('wind profile, atmospheric boundary layer, Doppler lidar, radar wind profiler, propeller-vane '
                     'anemometer, turbulence, offshore wind energy, WFIP3'),
        # z01's only correction is the 180-degree convention change, which leaves a standard
        # deviation unchanged, and z03's is 0. They are the only contributors to the merged
        # u_std and v_std here.
        'geographic_std': ('lidar_z01', 'lidar_z03', 'merged'),
        'calibration': NO_CAL + (
            'WINDPROF applies these corrections at this site: wind direction of bloc.lidar.z01.a0 rotated '
            '180 degrees (a change of direction convention); vertical-velocity sign reversed for '
            'bloc.rwp.z01.00.'),
    },
    'caco': {
        'name': 'Cape Cod',
        'datastream': 'caco.windprof.z01.c1',
        'streams': {
            'lidar_z01': 'caco.lidar.z01.00',
            'lidar_z02': 'caco.lidar.z02.a0',
            'met_z01': 'caco.sonic.z01.c1',
            'met_z02': 'caco.sonic.z02.c1',
        },
        'surface_stream': 'caco.met.z01.00',
        'source': NO_RADAR_SOURCE, 'keywords': NO_RADAR_KEYWORDS,
        # None: z01 reports no component standard deviations, z02's are in the instrument's
        # azimuth frame (14.5 degrees from true north), and the sonics' come from EddyPro
        # variances whose frame the files call streamwise.
        'geographic_std': (),
        'calibration': NO_CAL + (
            'WINDPROF applies these corrections at this site: wind direction of caco.lidar.z02.a0 +165.5 '
            'degrees (180 for the direction convention and -14.5 to bring the instrument from magnetic to '
            'true north); vertical-velocity sign reversed for caco.lidar.z01.00.'),
    },
    'rhod': {
        'name': 'Rhode Island',
        'datastream': 'rhod.windprof.z01.c1',
        'streams': {
            'lidar_z01': 'rhod.lidar.z01.a0',
            'lidar_z03': 'rhod.lidar.z03.00',
            'met_z01': 'rhod.sonic.z01.c1',
        },
        'surface_stream': 'rhod.met.z01.a0',
        'source': NO_RADAR_SOURCE, 'keywords': NO_RADAR_KEYWORDS,
        # z01 only (180-degree convention change). z03 reports no component standard deviations,
        # and the sonic's are in EddyPro's frame, so the merged values mix frames by height.
        'geographic_std': ('lidar_z01',),
        'calibration': NO_CAL + (
            'WINDPROF applies these corrections at this site: wind direction of rhod.lidar.z01.a0 rotated '
            '180 degrees (a change of direction convention); rhod.lidar.z03.00 +15 degrees (empirical).'),
    },
}

# variable -> (label in the served files, corrected label). The values do not change.
METHOD_FIXES = {
    # The sonic TI was added later than the label.
    'caco': {v: ('not reported (sonic record used for TKE only)',
                 'TI = sigma_u / U from EddyPro streamwise variance (10-minute records)')
             for v in ('turbulence_intensity_met_z01', 'turbulence_intensity_met_z02')},
    # The STA records are 2-minute statistics; the 10-minute sigma is the mean of their sigmas
    # (lidars.py, process_sta_profiling_lidar), not a 10-minute vendor statistic.
    'bloc': {'turbulence_intensity_lidar_z03': (
        'TI = sqrt(TKE) / WS with TKE = 0.5*(sigma_u^2 + sigma_v^2 + sigma_w^2), from WindCube STA vendor '
        '10-minute component statistics',
        'TI = sqrt(TKE) / WS with TKE = 0.5*(sigma_u^2 + sigma_v^2 + sigma_w^2), where each sigma is the '
        'mean of the WindCube STA 2-minute component standard deviations within the 10-minute window')},
}

# valid_min, valid_max by variable base name. Humidity keeps 100: the 2,219 Rhode Island readings
# above it (at most 101.08 %) are stored as 100 %, so none falls outside the range.
VALID = {
    'wind_speed': (0.0, 120.0), 'wind_direction': (0.0, 360.0), 'vertical_velocity': (-50.0, 50.0),
    'turbulence_intensity': (0.0, 10.0), 'turbulent_kinetic_energy': (0.0, 1000.0),
    'u_std': (0.0, 50.0), 'v_std': (0.0, 50.0), 'w_std': (0.0, 50.0),
    'u_error': (0.0, 50.0), 'v_error': (0.0, 50.0), 'w_error': (0.0, 50.0),
    'wind_speed_error': (0.0, 50.0), 'wind_direction_error': (0.0, 180.0),
    'surface_pressure': (800.0, 1100.0), 'surface_temperature': (-80.0, 60.0),
    'surface_humidity': (0.0, 100.0), 'surface_precipitation': (0.0, 1000.0),
    # m above sea level
    'ground_elevation': (-500.0, 9000.0),
}
ERROR_BASES = ('u_error', 'v_error', 'w_error', 'wind_speed_error', 'wind_direction_error')
STD_NAMES = {'u_std': 'eastward_wind', 'v_std': 'northward_wind'}  # only in a geographic frame
TURBULENCE_BASES = ('turbulence_intensity', 'turbulent_kinetic_energy', 'u_std', 'v_std', 'w_std')
HUMIDITY_COMMENT = ('Relative humidity is limited to 100 %: a reading above 100 %, which a sensor can '
                    'give in saturated air, is stored as 100 %.')
# GCMD Keyword Version 25.3 terms: each vocabulary label names a vocabulary that the values are
# drawn from. Science keywords are appended to the site's own with the ACDD 1.3 prefix form.
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'gcmd_terms', 'gcmd_terms.json')) as _fh:
    GCMD = json.load(_fh)
# The height grid and the vertical interpolation, as merging.py builds them
# (the grid starts at config.get_near_surface_levels(), the anemometer heights of all sites,
# 4, 5 and 10 m; interpolate_profiles_to_grid: max_gap 200 m, linear, wind
# direction through sine and cosine).
HEIGHT_COMMENT = ('Grid: 4, 5 and 10 m (the heights of the WFIP3 near-surface anemometers), then 20 to 80 m '
                  'every 20 m, then every 30 m from 100 m; a file holds only the levels with data that day. '
                  'Each instrument\'s profile is interpolated linearly in height to the grid within each '
                  'stretch of its reported levels whose spacing does not exceed 200 m; wind direction is '
                  'interpolated through its sine and cosine.')
# Flag 2 (bad) marks dated periods when an instrument's data were wrong, not the outcome of a threshold.
# Instrument flags are 0 good, 1 missing, and 2 bad only on the variables that can carry it. The merge
# already leaves the Nantucket radar out of its fault (MALFUNCTION_PERIODS in windprof/config.py).
with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nant_z02_bad_hours.csv')) as _fh:
    Z02_BAD = [(np.datetime64(r['start']), np.datetime64(r['end']) + np.timedelta64(59, 's'))
               for r in csv.DictReader(l for l in _fh if not l.startswith('#'))]
# bloc.lidar.z01.a0 holds three files of another lidar (Halo System ID 235) from 13:38 to 16:39 UTC; the
# last window starts at 16:30.
BLOC_Z01_BAD = [(np.datetime64('2024-05-22T13:30:00'), np.datetime64('2024-05-22T16:30:00'))]
# Per site: the lidar, its bad windows (by start time, both ends included), the comment on its flags, what
# the merged flags' comment says, and the history's words.
BAD_LIDAR = {
    'nant': ('lidar_z02', Z02_BAD,
             "2 (bad): periods between 2024-04-01 and 2024-05-28 when the lidar's winds disagreed strongly with the "
             "site's other instruments.",
             '2 (bad): the value includes lidar z02 in periods between 2024-04-01 and 2024-05-28 when its winds '
             "disagreed strongly with the site's other instruments. ",
             'lidar z02 or the radar'),
    'bloc': ('lidar_z01', BLOC_Z01_BAD,
             "2 (bad): 2024-05-22 13:30 to 16:40 UTC, when another lidar's data were mixed in.",
             "2 (bad): the value includes lidar z01 on 2024-05-22 from 13:30 to 16:40 UTC, when another lidar's data "
             'were mixed into it. ',
             "lidar z01 where another lidar's data were mixed in"),
}
RADAR_BAD = (np.datetime64('2025-05-10T00:00:00'), np.datetime64('2025-05-16T16:00:00'))
RADAR_BAD_VARS = ('wind_speed_radar', 'wind_direction_radar')  # its vertical beam, and so w, kept working
BAD_FLAG_DESC = 'Data availability and quality flag: 0=data present, 1=no data, 2=bad (see comment)'
SERVED_INST_DESC = 'Simple data availability flag: 0=data present, 1=no data'
RADAR_FLAG_COMMENT = ('2 (bad): 2025-05-10 00:00 to 2025-05-16 16:00 UTC, when a beam-steering relay fault left only '
                      'the vertical beam working.')


def bad_flag_comment(key, var):
    """The comment on an instrument flag that can be 2, or None for a flag that cannot."""
    if key in BAD_LIDAR and var.endswith('_' + BAD_LIDAR[key][0]):
        return BAD_LIDAR[key][2]
    return RADAR_FLAG_COMMENT if key == 'nant' and var in RADAR_BAD_VARS else None


# Where u_std and v_std are not simply east and north. Suffix -> sentence; a comment the variable already
# has is kept.
OWN_AXES = "Along the lidar's own axes, which are rotated {} from east and north."
ACROSS = 'Along and across the wind.'
UV_COMMENTS = {
    'nant': {'lidar_z01': OWN_AXES.format('82.9 degrees clockwise'), 'lidar_z02': OWN_AXES.format('4 degrees counterclockwise'),
             'merged': "Above 100 m, includes values along the scanning lidars' own axes, not east and north."},
    'bloc': {},
    'caco': {'lidar_z02': OWN_AXES.format('14.5 degrees counterclockwise'), 'met_z01': ACROSS, 'met_z02': ACROSS,
             'merged': "At 4 and 10 m, along and across the wind; above that, along the scanning lidar's axes."},
    'rhod': {'met_z01': ACROSS, 'merged': 'At 4 m, along and across the wind; above that, along east and north.'},
}

COORD_TYPES = {'time': 'coordinate', 'time_bounds': 'coordinate', 'height': 'coordinate',
               'latitude': 'coordinate', 'longitude': 'coordinate', 'crs': 'referenceInformation'}


def _is_nc_string(h5obj, key):
    info = h5py.check_string_dtype(h5obj.attrs.get_id(key).dtype)
    return info is not None and info.length is None


def rewrite_unlimited(src, dst, record_dim='time'):
    """Write src to dst with record_dim UNLIMITED; names, order, types, attributes and values kept.

    Variables on the record dimension get one chunk spanning their whole shape; no compression.
    """
    h5 = h5py.File(src, 'r')
    with Dataset(src) as a, Dataset(dst, 'w', format=a.data_model) as b:
        a.set_auto_maskandscale(False)
        assert not a.groups, 'groups are not copied'
        for n, d in a.dimensions.items():
            assert not d.isunlimited() and len(d) > 0, n
            b.createDimension(n, None if n == record_dim else len(d))
        for n, v in a.variables.items():
            assert not v.filters().get('zlib') and v.chunking() == 'contiguous', n
            fill = v.getncattr('_FillValue') if '_FillValue' in v.ncattrs() else None
            if record_dim in v.dimensions:
                w = b.createVariable(n, v.dtype, v.dimensions, fill_value=fill,
                                     chunksizes=[len(a.dimensions[x]) for x in v.dimensions])
            else:
                w = b.createVariable(n, v.dtype, v.dimensions, fill_value=fill, contiguous=True)
            w.set_auto_maskandscale(False)
            for k in v.ncattrs():
                if k == '_FillValue':
                    continue
                val = v.getncattr(k)
                (w.setncattr_string if isinstance(val, str) and _is_nc_string(h5[n], k) else w.setncattr)(k, val)
            w[...] = v[...]
        for k in a.ncattrs():
            val = a.getncattr(k)
            (b.setncattr_string if isinstance(val, str) and _is_nc_string(h5['/'], k) else b.setncattr)(k, val)
    h5.close()


def split_name(name, suffixes):
    """Return (base, suffix) for a data variable such as wind_speed_lidar_z01, or (name, None)."""
    for s in suffixes:
        if name.endswith('_' + s):
            return name[:-len(s) - 1], s
    return name, None


def has_value(var):
    x = var[:]
    return bool(np.any(np.isfinite(x) & (x != FILL)))


def ascii_text(text):
    return (text.replace('σᵤ/ū', 'sigma_u/U').replace('°', ' deg').replace('m²/s²', 'm2 s-2'))


def merged_flag_comment(qc, base, bad=''):
    """Keep in the file what the dropped flag_N_description attributes said about the values the
    flag takes.

    quality_control.py tests agreement for wind speed, direction and vertical velocity only, so
    the turbulence flags never take the value 1, whatever their old flag_1_description said; their
    comment describes only the values they take.
    """
    d1 = ascii_text(qc.getncattr('flag_1_description'))
    d3 = ascii_text(qc.getncattr('flag_3_description')).replace('No data: ', '')
    first = '' if base in TURBULENCE_BASES else '1 (indeterminate): ' + d1.split(':', 1)[1].strip() + '. '
    return (first + bad + '3 (missing): ' + d3 + '. Where a single instrument covers a height, 0 means '
            "only that the value passed that instrument's own quality control.")


def apply(src, out_dir, provenance, provenance_name=None):
    """Build the release file in out_dir under a temporary name and rename it only when complete.

    An error at any step removes the partial file and leaves any earlier output untouched.
    provenance_name is the provenance file's name for command_line; by default <site>.<day>.json,
    the name every provenance file in provenance/ has.
    """
    os.makedirs(out_dir, exist_ok=True)
    dst = os.path.join(out_dir, os.path.basename(src))
    part = dst + '.part'
    for path in (dst, part):
        assert os.path.realpath(path) != os.path.realpath(src), 'refusing to edit the source file'
    try:
        result = _apply(src, part, provenance, provenance_name)
    except BaseException:
        if os.path.exists(part):
            os.remove(part)
        raise
    os.replace(part, dst)
    return (dst,) + result[1:]


def _apply(src, dst, provenance, provenance_name=None):
    name = os.path.basename(src)
    key = name.split('.')[0]
    site = SITES[key]
    day = name.split('.')[4]
    assert provenance['date'] == day, 'provenance file is for another day'
    provenance_name = provenance_name or f'{key}.{day}.json'
    rewrite_unlimited(src, dst)
    now = datetime.now(timezone.utc).strftime('%Y-%m-%dT%H:%M:%SZ')
    suffixes = list(site['streams']) + ['merged']

    with Dataset(dst, 'r+') as ds:
        ds.set_auto_mask(False)

        # --- flags ------------------------------------------------------------------------
        n_fill = 0
        for v in ds.variables:
            if v.endswith('_merged') and not v.startswith('qc_') and 'qc_' + v in ds.variables:
                x, q = ds[v][:], ds['qc_' + v][:]
                fix = ((x == FILL) | ~np.isfinite(x)) & (q == 0)
                if fix.any():
                    q[fix] = 3
                    ds['qc_' + v][:] = q
                    n_fill += int(fix.sum())
        n_bad_inst = n_bad_merged = 0
        if key in BAD_LIDAR:
            t = np.array([np.datetime64(x) for x in num2date(ds['time'][:], ds['time'].units, only_use_cftime_datetimes=False)])
            def mark(v, when):
                x, q = ds[v][:], ds['qc_' + v][:]
                bad = when[:, None] & np.isfinite(x) & (x != FILL)
                if bad.any():
                    q[bad] = 2
                    ds['qc_' + v][:] = q
                return bad
            lidar, periods = BAD_LIDAR[key][:2]
            when = np.any([(t >= a) & (t <= b) for a, b in periods], axis=0)
            if when.any():
                for v in [v for v in ds.variables if v.endswith('_' + lidar) and not v.startswith('qc_')]:
                    bad = mark(v, when)
                    n_bad_inst += int(bad.sum())
                    m = v.replace('_' + lidar, '_merged')
                    if m in ds.variables and bad.any():
                        x, q = ds[m][:], ds['qc_' + m][:]
                        hit = bad & np.isfinite(x) & (x != FILL)
                        q[hit] = 2
                        ds['qc_' + m][:] = q
                        n_bad_merged += int(hit.sum())
            if key == 'nant':
                radar = (t >= RADAR_BAD[0]) & (t <= RADAR_BAD[1])
                if radar.any():
                    n_bad_inst += sum(int(mark(v, radar).sum()) for v in RADAR_BAD_VARS)
        ia = ds['instrument_availability']
        bit = int(ia.flag_masks[ia.flag_meanings.split().index('surface_met_available')])
        surface = [v for v in ds.variables if v.startswith('surface_')]
        present = np.zeros(len(ds.dimensions['time']), bool)
        for v in surface:
            x = ds[v][:]
            present |= np.isfinite(x) & (x != FILL)
        a = ia[:]
        n_bit = int((present & ((a & bit) == 0)).sum())
        ia[:] = np.where(present, a | bit, a)

        # --- humidity: the only data values that change -------------------------------------
        h = ds['surface_humidity'][:]
        over = np.isfinite(h) & (h != FILL) & (h > 100.0)
        n_cap = int(over.sum())
        if n_cap:
            h[over] = 100.0
            ds['surface_humidity'][:] = h
        hv = ds['surface_humidity']
        hv.setncattr('comment', (hv.comment + ' ' if 'comment' in hv.ncattrs() else '') + HUMIDITY_COMMENT)

        # --- which inputs have data in this file ------------------------------------------
        used = [stream for s, stream in site['streams'].items()
                if any(has_value(ds[v]) for v in ds.variables
                       if not v.startswith('qc_') and v.endswith('_' + s))]
        if present.any() and site['surface_stream'] not in used:
            used.append(site['surface_stream'])
        missing = [s for s in used if s not in provenance['streams']]
        assert not missing, f'no provenance for {missing}'

        # --- variable attributes ---------------------------------------------------------
        for v, kind in COORD_TYPES.items():
            ds[v].setncattr('coverage_content_type', kind)
        for v in ds.variables:
            var = ds[v]
            if v.startswith('qc_'):
                var.setncattr('units', '1')  # as in the standard's QC examples (Sect. 8.1)
                if v.endswith('_merged'):
                    base = split_name(v[3:], suffixes)[0]
                    assert var.description == OLD_MERGED_DESC, f'{v}.description is not the text this release replaces'
                    if base in TURBULENCE_BASES:
                        var.setncattr('description', NEW_TURB_DESC)
                    elif base in NEW_MERGED_DESC:
                        var.setncattr('description', NEW_MERGED_DESC[base])
                    var.setncattr('comment', merged_flag_comment(var, base, BAD_LIDAR[key][3] if key in BAD_LIDAR else ''))
                    for k in [k for k in var.ncattrs() if k.startswith('flag_') and k.endswith('_description')]:
                        var.delncattr(k)
                    var.setncattr('flag_meanings', 'good indeterminate bad missing')
                    var.setncattr('flag_assessments', 'good indeterminate bad missing')
                elif bad_flag_comment(key, v[3:]):
                    assert var.description == SERVED_INST_DESC, f'{v}.description is not the text this release replaces'
                    var.setncattr('flag_values', np.array([0, 1, 2], dtype=var.dtype))
                    var.setncattr('flag_meanings', 'good missing bad')
                    var.setncattr('flag_assessments', 'good missing bad')
                    var.setncattr('description', BAD_FLAG_DESC)
                    var.setncattr('comment', bad_flag_comment(key, v[3:]))
                else:
                    var.setncattr('flag_meanings', 'good missing')
                    var.setncattr('flag_assessments', 'good missing')
                continue
            base, suffix = split_name(v, suffixes)
            if 'cell_methods' in var.ncattrs():
                var.setncattr('cell_methods', var.cell_methods.replace(' (interval: 10 minutes)', ''))
            elif base in ERROR_BASES:
                var.setncattr('cell_methods', 'time: mean')
            if base in VALID:
                lo, hi = VALID[base]
                var.setncattr('valid_min', var.dtype.type(lo))
                var.setncattr('valid_max', var.dtype.type(hi))
            if base in STD_NAMES and suffix in site['geographic_std']:
                var.setncattr('standard_name', STD_NAMES[base])
            if base == 'w_std':  # the vertical component does not depend on the azimuth frame
                var.setncattr('standard_name', 'upward_air_velocity')
            if base in STD_NAMES and suffix in UV_COMMENTS[key]:
                var.setncattr('comment', (var.comment + ' ' if 'comment' in var.ncattrs() else '') + UV_COMMENTS[key][suffix])
            if suffix == 'radar':
                assert 'comment' not in var.ncattrs(), f'{v} already has a comment'
                var.setncattr('comment', RADAR_COMMENT)

        ds['instrument_availability'].setncattr('units', '1')
        assert ds['instrument_availability'].long_name == SERVED_IA_LONG_NAME, \
            'instrument_availability long_name is not the text this release replaces'
        ds['instrument_availability'].setncattr('long_name', IA_LONG_NAME)
        # Sect. 4 asks for 'standard'; it gives the same dates as proleptic_gregorian after 1582.
        assert ds['time'].calendar == 'proleptic_gregorian', 'time:calendar is not the value this release replaces'
        ds['time'].setncattr('calendar', 'standard')
        ds['crs'].setncattr('crs_wkt', CRS_WKT)
        assert 'comment' not in ds['height'].ncattrs(), 'height already has a comment'
        ds['height'].setncattr('comment', HEIGHT_COMMENT)

        n_method = 0
        for v, (served, corrected) in METHOD_FIXES.get(key, {}).items():
            assert ds[v].method == served, f'{v}.method is not the label this release replaces'
            ds[v].setncattr('method', corrected)
            n_method += 1

        # --- global attributes -----------------------------------------------------------
        streams = provenance['streams']
        ds.setncattr('Conventions', 'CF-1.10, ACDD-1.3, WDH-3.0')
        ds.setncattr('id', site['datastream'])
        ds.setncattr('datastream', site['datastream'])
        ds.setncattr('data_level', site['datastream'].split('.')[-1])
        ds.setncattr('field_campaign_short_name', 'WFIP3')
        ds.setncattr('field_campaign_long_name', 'Wind Forecast Improvement Project 3')
        ds.setncattr('product_version', PRODUCT_VERSION)
        # Sect. 7.4. The process that made this file is this script; the pipeline run that made the served file is the history's first entry.
        # Paths, including the output folder, are left out, as in the standard's example.
        ds.setncattr('process_version', f'WINDPROF v{PRODUCT_VERSION}')
        ds.setncattr('command_line', f'apply_release_2_1_0.py {name} --provenance {provenance_name}')
        ds.setncattr('schema_version', SCHEMA_VERSION)
        ds.setncattr('license', 'https://creativecommons.org/publicdomain/zero/1.0/')
        ds.setncattr('creator_id', 'https://orcid.org/0009-0001-9645-9275')
        ds.setncattr('institution_id', ROR_PNNL)
        ds.setncattr('publisher_id', ROR_PNNL)
        ds.setncattr('keywords_vocabulary', GCMD['keywords_vocabulary'])
        assert ds.platform == site['name'], 'platform is not the text this release replaces'
        ds.setncattr('platform', GCMD['platform'])
        ds.setncattr('platform_vocabulary', GCMD['platform_vocabulary'])
        ds.setncattr('instrument_vocabulary', GCMD['instrument_vocabulary'])
        ds.setncattr('references', 'Rosenbusch, P., et al. (2021), https://doi.org/10.1063/5.0048810 ; '
                                   f'Lipari, S., et al. (2026), EGUsphere [preprint], {PREPRINT}')
        ds.setncattr('source_code', f'https://github.com/5erena/WINDPROF/releases/tag/v{PRODUCT_VERSION}')
        # The GCMD instruments of the inputs with data in this file, in input order, once each;
        # the datastream names are in input_datastreams.
        ds.setncattr('instrument', ', '.join(dict.fromkeys(t for s in used for t in GCMD['instruments'][s])))
        # One line per version: some days mix versions of an input.
        ds.setncattr('input_datastreams', ' ;\n '.join(
            f"{s} : {v or 'unversioned'} : {streams[s].get('date', day)}" for s in used
            for v in (streams[s]['version'] if isinstance(streams[s]['version'], list) else [streams[s]['version']])))
        ds.setncattr('serial_number', '; '.join(f"{s}: {streams[s]['serial'] or 'unknown'}" for s in used))
        ds.setncattr('instrument_calibration', site['calibration'])
        assert ds.source == SERVED_SOURCE, 'source is not the text this release replaces'
        assert ds.keywords == SERVED_KEYWORDS, 'keywords is not the text this release replaces'
        ds.setncattr('source', site['source'])
        ds.setncattr('keywords', ', '.join([site['keywords']] + GCMD['science'][key]))
        # The standard spells it acknowledgement (Sect. 7.3); the served files have
        # acknowledgment. Rename it, keeping the text.
        ds.renameAttribute('acknowledgment', 'acknowledgement')
        ack = ds.acknowledgement
        for old, new in FUNDING_FIXES:
            assert ack.count(old) == 1, f'acknowledgement does not hold {old!r} once'
            ack = ack.replace(old, new)
        ds.setncattr('acknowledgement', ack)
        assert ds.title == SERVED_TITLE, 'title is not the text this release replaces'
        ds.setncattr('title', f"{SERVED_TITLE}, {site['name']}, WFIP3")
        ds.setncattr('sampling_interval', '600 s')  # one record every 10 minutes (Sect. 7.4)
        ds.setncattr('averaging_interval', '600 s')
        ds.setncattr('date_modified', now)
        if key == 'nant':
            tke_qc = [v for v in ds.variables if v.startswith('qc_turbulent_kinetic_energy')]
            assert tke_qc and all(ds[v].standard_name == 'status_flag' for v in tke_qc), \
                'the Nantucket TKE flags do not carry the status_flag the history clause describes'
            assert ds.date_created < '2026-08-18', 'the file postdates the exporter change'
        kept = ds.history.replace(*HIST_2_0_2)
        n_sep = int(kept != ds.history)
        history = kept + ' ;\n ' + (
            f'{now}: release {PRODUCT_VERSION}: metadata brought to WDH Data Standards v3.0; merged flags '
            f'set to 3 where the merged variable holds the fill value ({n_fill} cells); '
            f'surface_met bit of instrument_availability set where a surface variable has a value '
            f'({n_bit} windows)'
            + (f'; flags set to 2 (bad) for {BAD_LIDAR[key][4]} ({n_bad_inst} instrument values and '
               f'{n_bad_merged} merged values)' if n_bad_inst else '')
            + (f'; method attribute corrected on {n_method} variable(s)' if n_method else '')
            + ('; source and keywords name only this site\'s instruments' if site['source'] != SERVED_SOURCE else '')
            + ('; the join before the 2026-10-20 entry changed to the Sect. 7.1 separator' if n_sep else '')
            + (NANT_STATUS_FLAG if key == 'nant' else '')
            + '; time made an unlimited dimension (values unchanged)'
            + (f'; surface_humidity above 100 % stored as 100 % ({n_cap} values). No other data value changed.'
               if n_cap else '. No data value changed.'))
        assert '\n' not in history.replace(' ;\n ', ''), 'a history entry is not joined by " ;\\n "'
        ds.setncattr('history', history)
    return dst, n_fill, n_bit, n_method, n_cap, used


def main():
    p = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    p.add_argument('src')
    p.add_argument('out_dir')
    p.add_argument('--provenance', required=True)
    a = p.parse_args()
    dst, n_fill, n_bit, n_method, n_cap, used = apply(a.src, a.out_dir, json.load(open(a.provenance)),
                                                      os.path.basename(a.provenance))
    print('wrote', dst)
    print('merged flags changed 0 -> 3:', n_fill)
    print('humidity values above 100 % stored as 100 %:', n_cap)
    print('windows with the surface_met bit newly set:', n_bit)
    print('method attributes corrected:', n_method)
    print('inputs with data:', ', '.join(used))


if __name__ == '__main__':
    main()
