"""Check a release 2.1.0 file against the file it was made from.

    python verify_release_2_1_0.py SERVED.nc NEW.nc [--demo DEMO.nc] [--served-attrs]

1. Same dimensions and variables, with time unlimited in NEW; product_version 2.1.0, the release 2.1.0
   history entry last, and every _FillValue unchanged. Every array is identical except the flags,
   instrument_availability and surface_humidity, and those differ only where predicted from
   the served file: merged flags 0 -> 3 on fill, the surface_met bit, humidity above 100 % stored as 100 %,
   and flag 2 for Nantucket's lidar z02 in nant_z02_bad_hours.csv, Block Island's lidar z01 in the 19 windows
   from 13:30 to 16:30 on 2024-05-22, the merged values that have a value from that lidar then, and the
   Nantucket radar's speed and direction from 2025-05-10 00:00 to 05-16 16:00. Every code a flag holds must
   be declared in its flag_values. Merged flags declare 0 good, 1 indeterminate, 2 bad, 3 missing; instrument
   flags 0 good, 1 missing, and 2 bad where one of these instruments' flags can be 2. The counts of bad values in
   the release 2.1.0 history entry must equal the 2s in the file.
2. With --demo: list every attribute that differs between NEW and another file, DEMO.
3. With --served-attrs: list every attribute that differs between NEW and SERVED.
Exit status 1 if a check in part 1 fails.
"""
import argparse
import os
import re
import sys
from datetime import datetime, timedelta

import numpy as np
from netCDF4 import Dataset

FILL = -9999


def same(x, y):
    if x.dtype.kind == 'f':
        return np.array_equal(x, y, equal_nan=True)
    return np.array_equal(x, y)


def attrs(obj):
    return {k: obj.getncattr(k) for k in obj.ncattrs()}


def differs(x, y):
    if isinstance(x, np.ndarray) or isinstance(y, np.ndarray):
        return not np.array_equal(np.asarray(x), np.asarray(y))
    return x != y or type(x).__name__ != type(y).__name__


def bad_windows(a, site):
    """The lidar that has bad windows at this site, those windows, and the radar's, without the release tool's code."""
    assert a['time'].units.startswith('seconds since 1970-01-01'), a['time'].units
    t = [datetime(1970, 1, 1) + timedelta(seconds=float(x)) for x in a['time'][:]]
    none = np.zeros(len(t), bool)
    if site == 'bloc':
        bad = [datetime(2024, 5, 22, 13, 30) + timedelta(minutes=10 * k) for k in range(19)]
        return '_lidar_z01', np.array([w in bad for w in t]), none
    if site == 'nant':
        here = os.path.dirname(os.path.abspath(__file__))
        spans = [l.strip().split(',') for l in open(os.path.join(here, 'nant_z02_bad_hours.csv')) if l[:2] == '20']
        spans = [(datetime.fromisoformat(x), datetime.fromisoformat(y) + timedelta(minutes=1)) for x, y in spans]
        return ('_lidar_z02', np.array([any(x <= w < y for x, y in spans) for w in t]),
                np.array([datetime(2025, 5, 10) <= w <= datetime(2025, 5, 16, 16) for w in t]))
    return None, none, none


def part1(a, b):
    ok = True
    site = {'Nantucket': 'nant', 'Block Island': 'bloc', 'Cape Cod': 'caco', 'Rhode Island': 'rhod'}[a.platform]
    if getattr(b, 'datastream', None) != f'{site}.windprof.z01.c1':
        print('FAIL datastream is not', f'{site}.windprof.z01.c1'); ok = False
    lidar, when, radar = bad_windows(a, site)
    val = lambda v: np.isfinite(a[v][:]) & (a[v][:] != FILL)
    if {k: len(v) for k, v in a.dimensions.items()} != {k: len(v) for k, v in b.dimensions.items()}:
        print('FAIL dimensions differ'); ok = False
    if not b.dimensions['time'].isunlimited():
        print('FAIL time is not an unlimited dimension'); ok = False
    if list(a.variables) != list(b.variables):
        print('FAIL variable lists differ'); ok = False
    # attributes that mark a complete 2.1.0 file (an interrupted build would lack them)
    if getattr(b, 'product_version', None) != '2.1.0':
        print('FAIL product_version is not 2.1.0'); ok = False
    last = str(getattr(b, 'history', '')).split(' ;\n ')[-1]
    if ': release 2.1.0: ' not in last:
        print('FAIL the last history entry is not the release 2.1.0 entry'); ok = False
    for v in a.variables:
        if v in b.variables and (('_FillValue' in a[v].ncattrs()) != ('_FillValue' in b[v].ncattrs()) or (
                '_FillValue' in a[v].ncattrs() and not same(np.asarray(a[v]._FillValue), np.asarray(b[v]._FillValue)))):
            print('FAIL _FillValue changed on', v); ok = False
    changed = []
    for v in a.variables:
        if a[v].dtype != b[v].dtype or a[v].dimensions != b[v].dimensions:
            print('FAIL type or dimensions of', v); ok = False
        if not same(a[v][:], b[v][:]):
            changed.append(v)
    n_data = sum(1 for v in a.variables if not v.startswith('qc_') and v != 'instrument_availability')
    print(f'variables: {len(a.variables)}; data and coordinate variables: {n_data}; arrays that differ: {changed}')

    # predicted flag changes
    expected = set()
    for v in a.variables:
        if v.endswith('_merged') and not v.startswith('qc_') and 'qc_' + v in a.variables:
            x, q, q2 = a[v][:], a['qc_' + v][:], b['qc_' + v][:]
            fix = ((x == FILL) | ~np.isfinite(x)) & (q == 0)
            want = np.where(fix, 3, q)
            n2 = 0
            if lidar and when.any() and v.replace('_merged', lidar) in a.variables:
                two = when[:, None] & val(v.replace('_merged', lidar)) & val(v)
                want, n2 = np.where(two, 2, want), int(two.sum())
            if (want != q).any():
                expected.add('qc_' + v)
            if not np.array_equal(q2, want):
                print('FAIL', 'qc_' + v, 'is not the served flag with fill-at-0 set to 3 and the bad lidar values set to 2')
                ok = False
            if int((q2 == 2).sum()) != n2:
                print('FAIL', 'qc_' + v, 'holds a 2 that is not predicted')
                ok = False
            print(f'  qc_{v}: predicted 0 -> 3 changes {int(fix.sum())}, '
                  f'predicted 2s {n2}, found changes {int((q != q2).sum())}; values now {sorted(set(np.unique(q2).tolist()))}')
    n_inst, can_be_bad = 0, set()
    for v in [x for x in a.variables if x.startswith('qc_') and not x.endswith('_merged')]:
        want = a[v][:].copy()
        is_lidar = bool(lidar) and v.endswith(lidar)
        is_radar = site == 'nant' and v in ('qc_wind_speed_radar', 'qc_wind_direction_radar')
        if is_lidar:
            want[when[:, None] & val(v[3:])] = 2
        if is_radar:
            want[radar[:, None] & val(v[3:])] = 2
        if is_lidar or is_radar:
            can_be_bad.add(v)
        if not np.array_equal(want, a[v][:]):
            expected.add(v); n_inst += int((want != a[v][:]).sum())
        if not np.array_equal(want, b[v][:]):
            print('FAIL', v, 'is not the served flag with only the predicted 2s'); ok = False
    print(f'  instrument flags: predicted 2s {n_inst}')
    for v in [x for x in b.variables if x.startswith('qc_')]:
        words = ('good indeterminate bad missing' if v.endswith('_merged') else 'good missing bad' if v in can_be_bad else 'good missing')
        codes = np.atleast_1d(b[v].flag_values)
        if codes.tolist() != list(range(len(words.split()))) or codes.dtype != b[v].dtype or b[v].flag_meanings != words or b[v].flag_assessments != words:
            print('FAIL', v, 'does not declare the codes', list(range(len(words.split()))), 'as', words); ok = False
        if not set(np.unique(b[v][:]).tolist()) <= set(codes.tolist()):
            print('FAIL', v, 'holds an undeclared code'); ok = False
    twos = {m: sum(int((b[v][:] == 2).sum()) for v in b.variables if v.startswith('qc_') and v.endswith('_merged') == m) for m in (False, True)}
    said = re.search(r'\((\d+) instrument values and (\d+) merged values\)', last)
    if (tuple(map(int, said.groups())) if said else (0, 0)) != (twos[False], twos[True]):
        print('FAIL the history entry does not give the number of values flagged 2'); ok = False
    ia, ia2 = a['instrument_availability'], b['instrument_availability']
    bit = int(ia.flag_masks[ia.flag_meanings.split().index('surface_met_available')])
    present = np.zeros(len(a.dimensions['time']), bool)
    for v in a.variables:
        if v.startswith('surface_'):
            x = a[v][:]
            present |= np.isfinite(x) & (x != FILL)
    want = np.where(present, ia[:] | bit, ia[:])
    if (want != ia[:]).any():
        expected.add('instrument_availability')
    if not np.array_equal(ia2[:], want):
        print('FAIL instrument_availability is not the served value with the surface_met bit set'); ok = False
    print(f'  instrument_availability: windows with a surface value {int(present.sum())} of {len(present)}; '
          f'bit {bit} newly set in {int((ia2[:] != ia[:]).sum())}; values before {sorted(set(ia[:].tolist()))}, '
          f'after {sorted(set(ia2[:].tolist()))}')
    h, h2 = a['surface_humidity'][:], b['surface_humidity'][:]
    over = np.isfinite(h) & (h != FILL) & (h > 100.0)
    if over.any():
        expected.add('surface_humidity')
    if not same(h2, np.where(over, 100.0, h)):
        print('FAIL surface_humidity is not the served value with readings above 100 % stored as 100 %'); ok = False
    top = lambda x: (lambda y: float(y.max()) if y.size else 'no value')(x[np.isfinite(x) & (x != FILL)])
    print(f'  surface_humidity: served values above 100 % {int(over.sum())}, values that differ '
          f'{int((h != h2).sum() - (np.isnan(h) & np.isnan(h2)).sum())}; served maximum {top(h)}, '
          f'new maximum {top(h2)}')
    if set(changed) != expected:
        print('FAIL arrays that differ', sorted(changed), 'are not the predicted set', sorted(expected)); ok = False
    print('PART 1', ('PASS: every data value is identical' + (' except humidity above 100 %' if over.any() else '')
                     + ', and the flags changed only as predicted') if ok else 'FAIL')
    return ok


def part2(b, d, ref='DEMO', title='the demonstration file'):
    print(f'\n== attributes: NEW against {title}')
    ga, gd = attrs(b), attrs(d)
    for k in sorted(set(ga) | set(gd)):
        if k not in gd:
            print(f'  global only in NEW : {k} = {str(ga[k])[:150]!r}')
        elif k not in ga:
            print(f'  global only in {ref}: {k} = {str(gd[k])[:150]!r}')
        elif differs(ga[k], gd[k]):
            print(f'  global differs     : {k}\n      NEW : {str(ga[k])[:260]!r}\n      {ref}: {str(gd[k])[:260]!r}')
    groups = {}
    for v in b.variables:
        va, vd = attrs(b[v]), attrs(d[v])
        for k in sorted(set(va) | set(vd)):
            if k not in vd:
                groups.setdefault(('only in NEW', k, str(va[k])[:70]), []).append(v)
            elif k not in va:
                groups.setdefault((f'only in {ref}', k, str(vd[k])[:70]), []).append(v)
            elif differs(va[k], vd[k]):
                groups.setdefault(('differs', k, f'{str(va[k])[:60]} | {ref} {str(vd[k])[:60]}'), []).append(v)
    for (what, k, val), vs in sorted(groups.items()):
        print(f'  variable attr {what}: {k} = {val!r}\n      on {len(vs)}: {", ".join(vs[:6])}{" ..." if len(vs) > 6 else ""}')


def main():
    p = argparse.ArgumentParser()
    p.add_argument('served'); p.add_argument('new'); p.add_argument('--demo')
    p.add_argument('--served-attrs', action='store_true')
    args = p.parse_args()
    a, b = Dataset(args.served), Dataset(args.new)
    for x in (a, b):
        x.set_auto_mask(False)
    ok = part1(a, b)
    if args.demo:
        d = Dataset(args.demo)
        d.set_auto_mask(False)
        part2(b, d)
    if args.served_attrs:
        part2(b, a, ref='SERVED', title='the served file')
    sys.exit(0 if ok else 1)


if __name__ == '__main__':
    main()
