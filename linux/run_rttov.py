#!/usr/bin/env python3
"""Run RTTOV v14 on rttov_in.nc and write rttov_out.nc. This is the only file that needs RTTOV.

    python linux/run_rttov.py rttov_in.nc rttov_out.nc \\
        --coef $RTTOV/rtcoef_rttov14/rttov13pred54L/rtcoef_noaa_20_viirs_o3co2.dat \\
        --wrapper $RTTOV/wrapper

Needs numpy, scipy, xarray, netCDF4 and pyproj, plus RTTOV's Python wrapper (pyrttov).
Uses pyrttov names from the v14 wrapper guide (NWPSAF-MO-UD-057 v1.1). The output is checked
before it is written; if the terms do not rebuild RTTOV's own radiance, nothing is saved.
"""
import argparse
import re
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import xarray as xr

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from viirs_sst import rt_interface as rt                      # noqa: E402
from viirs_sst.planck import BandPlanck                       # noqa: E402
from viirs_sst.retrieval import invert                        # noqa: E402
from viirs_sst.sensors import CHANNELS, get_sensor            # noqa: E402

EMIS_MODEL = {"isem": 1, "iremis": 2}       # opts%surface%ir_sea_emis_model


def _numbers(line):
    try:
        return [float(x.replace("D", "E").replace("d", "e")) for x in line.split("!")[0].split()]
    except ValueError:
        return []


def read_planck(coef, channels):
    """Central wavenumber and band correction per channel from an ASCII coefficient file."""
    section, rows, constants = None, {}, []
    with open(coef, errors="replace") as f:
        for line in f:
            word = line.strip()
            if re.fullmatch(r"[A-Z][A-Z0-9_]+", word):
                if section == "FILTER_FUNCTIONS" and rows:
                    break
                section = word
                continue
            n = _numbers(line)
            if section == "FILTER_FUNCTIONS" and len(n) >= 5:
                rows[int(n[0])] = n[2:5]
            elif section == "FUNDAMENTAL_CONSTANTS":
                constants += n
    if not all(CHANNELS[c] in rows for c in channels):
        sys.exit(f"could not read channels {[CHANNELS[c] for c in channels]} from FILTER_FUNCTIONS in {coef}")
    c1 = next((x for x in constants if 1.190e-5 < x < 1.192e-5), None)
    c2 = next((x for x in constants if 1.438 < x < 1.4395), None)
    extra = {k: v for k, v in (("c1", c1), ("c2", c2)) if v}
    return [BandPlanck(*rows[CHANNELS[c]], **extra) for c in channels]


def make_profiles(pyrttov, ds, date):
    n, nlev = ds.sizes["profile"], ds.sizes["half_level"]
    f8 = lambda k: ds[k].values.astype("f8")
    p = pyrttov.Profiles(n, nlev, 1)
    p.GasUnits = 1                                                        # kg/kg over moist air
    p.PHalf, p.P, p.T, p.Q, p.O3, p.CO2 = (f8(k) for k in ("p_half", "p", "t", "q", "o3", "co2"))
    zero = np.zeros(n)
    # Night-time sun angle; solar radiation is switched off for these channels anyway.
    p.Angles = np.stack([f8("satzen"), zero, zero + 100.0, zero], 1)
    p.SurfGeom = np.stack([f8("lat"), f8("lon"), zero], 1)
    p.DateTimes = np.tile(np.array(date, "i4"), (n, 1))
    p.SurfType = np.tile(np.array([[1, 1]], "i4"), (n, 1, 1))             # sea, ocean water
    p.Skin = np.stack([f8("tskin"), zero + 35.0] + [zero] * 7, 1)[:, None, :]
    p.NearSurface = np.stack([f8("t2m"), f8("q2m"), f8("u10"), f8("v10"), zero + 1e5], 1)[:, None, :]
    return p


def run_batch(pyrttov, r, ds, date, order):
    """Forward run for the inversion terms, the same with humidity and temperature perturbed, and at each humidity node."""
    def forward(d):
        r.Profiles = make_profiles(pyrttov, d, date)
        r.runDirect()
        out = {"tau": r.EmisTermsTauSfc[:, :, 0], "l_up": r.EmisTermsRadUp[:, :, 0],
               "l_dn": r.EmisTermsRadDown[:, :, 0], "emis": r.SurfEmis[:, 0, :],
               "rad_clear": r.RadClear, "bt_clear": r.BtClear}
        return {k: np.array(v, "f8")[:, order] for k, v in out.items()}      # copies, before the next run

    base = forward(ds)
    return (rt.humidity_grid(ds, base, forward)
            | rt.add_sensitivities(base, {n: (h, forward(d)) for n, h, d in rt.perturbed(ds)}))


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    a.add_argument("infile")
    a.add_argument("outfile")
    a.add_argument("--coef", required=True, help="ASCII rtcoef file for the satellite")
    a.add_argument("--wrapper", help="folder containing the pyrttov package, if not on PYTHONPATH")
    a.add_argument("--emis", choices=list(EMIS_MODEL), default="iremis")
    a.add_argument("--channels", nargs="+", choices=list(CHANNELS), default=list(CHANNELS))
    a.add_argument("--threads", type=int, default=1, help="needs RTTOV compiled with OpenMP if above 1")
    a.add_argument("--batch", type=int, default=5000)
    a.add_argument("--limit", type=int, help="run only the first N profiles, as a quick test; nothing is written")
    a = a.parse_args(argv)
    if a.wrapper:
        sys.path.insert(0, a.wrapper)
    import pyrttov

    ds = xr.open_dataset(a.infile).load()
    bad = rt.check_input(ds)
    if bad:
        sys.exit("rttov_in rejected: " + "; ".join(bad))
    sensor = get_sensor(ds.attrs["sensor"])
    if sensor.rttov not in Path(a.coef).name and "noaa_xx" not in Path(a.coef).name:
        sys.exit(f"{Path(a.coef).name} does not look like a {sensor.name} file (expected '{sensor.rttov}')")
    if a.limit:
        ds = ds.isel(profile=slice(0, a.limit))
    planck = read_planck(a.coef, a.channels)
    i5 = planck[a.channels.index("I5")].wavenumber if "I5" in a.channels else None
    if i5 and abs(i5 - sensor.i5_wavenumber) > 2:
        sys.exit(f"channel {CHANNELS['I5']} is at {i5:.1f} cm-1, expected {sensor.i5_wavenumber:.1f} for I5")

    r = pyrttov.Rttov()
    r.FileCoef = str(a.coef)
    o = r.Options
    o.O3Data = o.CO2Data = True
    o.EnableInterp = True
    o.Solar = o.Lambertian = o.UseTskinEff = False
    o.IrSeaEmisModel = EMIS_MODEL[a.emis]
    o.StoreRad = o.StoreEmisRefl = o.StoreEmisTerms = True
    o.Nthreads, o.NprofsPerCall = a.threads, 50 if a.threads > 1 else 1
    numbers = sorted(CHANNELS[c] for c in a.channels)
    r.loadInst(tuple(numbers))
    order = [numbers.index(CHANNELS[c]) for c in a.channels]

    when = datetime.fromisoformat(ds.attrs["overpass"])
    date = [when.year, when.month, when.day, when.hour, when.minute, 0]
    n, parts, t0 = ds.sizes["profile"], [], time.time()
    for k in range(0, n, a.batch):
        part = ds.isel(profile=slice(k, k + a.batch))
        parts.append(run_batch(pyrttov, r, part, date, order))
        print(f"\r{min(k + a.batch, n):,} of {n:,} profiles", end="", flush=True)
    seconds = time.time() - t0
    print()
    terms = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    out = rt.make_output(ds, terms, planck, a.channels, {
        "rt_model": "RTTOV v14", "rttov_coefficients": Path(a.coef).name, "ir_sea_emis_model": a.emis,
        "created": datetime.now(timezone.utc).isoformat(timespec="seconds")})

    ok = report(out, ds, seconds)
    if a.limit:
        print("test run only (--limit): no file written")
    elif ok:
        print("wrote", rt.write(out, a.outfile))
    return 0 if ok else 1


def report(out, ds, seconds):
    """Print the Phase 3 checks from PLAN.md and return True if the output is safe to use."""
    print(f"time: {seconds:.1f} s, {seconds / out.sizes['profile'] * 1e6 / 60:.0f} min per million profiles")
    ok = True

    def line(passed, text):
        nonlocal ok
        ok &= bool(passed)
        print(("PASS  " if passed else "FAIL  ") + text)

    for c in out.channel.values:
        d, pl = out.sel(channel=c), rt.band_planck(out, c)
        e = np.abs(pl.temperature(d.rad_clear.values) - d.bt_clear.values).max()
        line(e < 0.002, f"{c}: band correction reproduces RTTOV's BT, worst {e:.4f} K")
        terms = {k: d[k].values for k in ("tau", "l_up", "l_dn", "emis")}
        e = np.abs(invert(d.bt_clear.values, terms, pl) - d.tskin.values).max()
        line(e < 0.01, f"{c}: inverting simulated BT returns the input skin temperature, worst {e:.4f} K")
        path = ds.pwat.values / np.cos(np.radians(ds.satzen.values))
        rho = np.corrcoef(path, -np.log(np.clip(d.tau.values, 1e-9, None)))[0, 1] if len(path) > 2 else 1.0
        line(rho > 0.7, f"{c}: opacity rises with slant water vapour, correlation {rho:.2f}")
        print(f"      {c}: transmittance {float(d.tau.min()):.2f}..{float(d.tau.max()):.2f}, "
              f"emissivity {float(d.emis.min()):.3f}..{float(d.emis.max()):.3f}")
    problems = rt.check_output(out, ds)
    line(not problems, "output file checks, including closure within 0.01 K" + "".join(f"\n      {p}" for p in problems))
    return ok


if __name__ == "__main__":
    sys.exit(main())
