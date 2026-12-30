#!/usr/bin/env python3
"""Build the GSMaP tables from the JAXA Earth API instead of the JAXA FTP.

Use this while hokusai.eorc.jaxa.jp is suspended. It serves the same product
(GSMaP standard v6 daily gauge, 0.1 deg): it matched the cached FTP values
exactly on 41 of 41 sampled days (checked 2026-12-30).

It downloads each missing day into the usual data/raw_cache/ files, then runs
build_dataset.py for GSMaP from that cache. Other arguments are passed on to
build_dataset.py:

    python scripts/gsmap_earth_api.py --only-current                       # South India
    python scripts/gsmap_earth_api.py --only-current --shp X.shp --out data/out/western_india

IMD does not use the FTP, so refresh it with build_dataset.py --sources imd.

Days the API has not published (404) are left out of the tables. Any other
download failure stops the run before anything is written.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import date

import numpy as np
import rasterio

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))

import build_dataset as bd  # noqa: E402
from rainfall import blocks as blk, gsmap, metrics  # noqa: E402

BASE = ("/vsicurl/https://s3.ap-northeast-1.wasabisys.com/je-pds/cog/v1/"
        "JAXA.EORC_GSMaP_standard.Gauge.00Z-23Z.v6_daily")
# level-1 tiles are full resolution (0.1 deg) and 90 deg of longitude wide
TILES = ((0, "E000.00", "E090.00"), (90, "E090.00", "E180.00"))


def read_window(d: date, bbox) -> dict:
    """mm/day over ``bbox`` (north of the equator, 0..180E), on the FTP grid."""
    rs, cs = gsmap.window_slices(bbox)
    lats, lons = gsmap.lats()[rs], gsmap.lons()[cs]
    if lats.min() < 0 or lons.min() < 0 or lons.max() > 180:
        raise ValueError(f"bbox {bbox} is outside the tiles this script reads")
    data = np.full((len(lats), len(lons)), np.nan)
    for west, a, b in TILES:
        cols = np.where((lons > west) & (lons < west + 90))[0]
        if not cols.size:
            continue
        url = f"{BASE}/{d:%Y-%m}/{d:%d}/1/{a}-{b}/{a}-N00.00-{b}-N90.00-PRECIP.tiff"
        with rasterio.open(url) as src:
            assert abs(src.res[0] - gsmap.RES) < 1e-9, src.res
            row, col = src.index(lons[cols[0]], lats[0])
            v = src.read(1, window=((row, row + len(lats)), (col, col + cols.size))).astype("float64")
        data[:, cols] = np.where(v < gsmap.MISSING_BELOW, np.nan, v) * gsmap.MM_PER_HR_TO_MM_PER_DAY
    return {"data": data, "lats": lats, "lons": lons}


def prefetch(days, bbox, workers: int = 12) -> None:
    """Cache every day in ``days`` that is missing and published."""
    todo = [d for d in days if not os.path.exists(gsmap._cache_path(bd.CACHE, d, bbox))]
    print(f"Earth API: {len(todo)} of {len(days)} days to fetch", flush=True)

    def work(d):
        path = gsmap._cache_path(bd.CACHE, d, bbox)
        for attempt in range(4):
            try:
                win = read_window(d, bbox)
                np.savez_compressed(path + ".tmp.npz", **win)
                os.replace(path + ".tmp.npz", path)
                return None
            except rasterio.errors.RasterioIOError as e:
                if "404" in str(e):
                    return None
                error = e
                time.sleep(5 * (attempt + 1))
        return f"{d}: {error}"

    os.makedirs(bd.CACHE, exist_ok=True)
    with ThreadPoolExecutor(workers) as ex:
        failed = [m for m in ex.map(work, todo) if m]
    if failed:
        raise SystemExit(f"{len(failed)} day(s) failed to download, nothing written. "
                         f"Re-run to resume. First: {failed[0]}")


class _NoFTP:
    def __init__(self, *args, **kwargs): pass
    def login(self, *args): pass
    def quit(self): pass


def _cached_window(d, bbox, cache_dir, ftp=None) -> dict:
    path = gsmap._cache_path(cache_dir, d, bbox)
    if not os.path.exists(path):
        raise FileNotFoundError("not published on the Earth API")
    z = np.load(path)
    return {"data": z["data"], "lats": z["lats"], "lons": z["lons"]}


def main():
    # only the arguments that decide what to download; build_dataset parses the rest
    ap = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    ap.add_argument("--shp", default=bd.DEFAULT_SHP)
    ap.add_argument("--block-col", default=blk.BLOCK_COL)
    ap.add_argument("--district-col", default=blk.DISTRICT_COL)
    ap.add_argument("--state-col", default=blk.STATE_COL)
    ap.add_argument("--years", type=int, nargs="+", default=list(range(2016, 2026)))
    ap.add_argument("--current-year", type=int, default=date.today().year)
    ap.add_argument("--no-current", action="store_true")
    ap.add_argument("--only-current", action="store_true")
    args, _ = ap.parse_known_args()

    years = [] if args.only_current else list(args.years)
    if not args.no_current:
        years.append(args.current_year)
    days = [d for y in years for d in metrics.season_dates(y, 5, 12) if d <= date.today()]
    if not days:
        raise SystemExit("No May-Dec days to build yet; pass --current-year for last season.")
    blocks = blk.load_blocks(args.shp, args.block_col, args.district_col, args.state_col)
    prefetch(days, blk.season_bbox(blocks))

    bd.ftplib.FTP = _NoFTP
    gsmap.fetch_window = _cached_window
    sys.argv += ["--sources", "gsmap", "--workers", "1"]
    bd.main()


if __name__ == "__main__":
    main()
