"""Download and process every VIIRS scene of a region in a date range. Can be stopped and run again.

    python scripts/process_region.py config/region_gulf.yml --start 2026-06-24 --end 2026-07-01 [--sensors n20] [--list]
Both dates are included (UTC). Newest scenes come first. One scene downloads while others are computed.
"""
import argparse
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import timedelta
from viirs_sst import region
from viirs_sst.case import utc


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("config")
    p.add_argument("--start", required=True)
    p.add_argument("--end", required=True)
    p.add_argument("--sensors", nargs="+", help="default: those in the config")
    p.add_argument("--jobs", type=int, default=1, help="scenes computed at once; each needs up to 5 GB of memory (default 1)")
    p.add_argument("--list", action="store_true", help="show the scenes and stop")
    a = p.parse_args()
    r = region.Region.load(a.config)
    scenes = r.find(utc(a.start), utc(a.end) + timedelta(days=1), a.sensors)
    todo = [c for c in scenes if not c.done]
    print(f"{len(scenes)} scenes, {len(todo)} to do", flush=True)
    if a.list:
        print("\n".join(f"{c.name}{'  done' if c.done else ''}" for c in scenes))
        return 0
    failed, t0, jobs = [], time.time(), {}

    def report(wait=False):
        for c, f in list(jobs.items()):
            if wait or f.done():
                try:
                    print(f"[{(time.time() - t0) / 60:5.1f} min] {f.result()}", flush=True)
                except Exception as e:
                    failed.append(c)
                    print(f"[{(time.time() - t0) / 60:5.1f} min] {c}: FAILED: {type(e).__name__}: {e}", flush=True)
                del jobs[c]

    with ProcessPoolExecutor(a.jobs) as pool:
        for c in todo:
            for attempt in (1, 2, 3):
                try:
                    note = region.download(c)
                    break
                except Exception as e:                # the network, or a file the archive lacks
                    note = f"{c.name}: download FAILED: {type(e).__name__}: {e}"
                    time.sleep(10 * attempt)
            else:
                failed.append(c.name)
            if note:
                print(note, flush=True)
            else:
                jobs[c.name] = pool.submit(region.process, c)
            report()
        report(wait=True)
    print(f"finished in {(time.time() - t0) / 60:.0f} min; {len(failed)} failed: {' '.join(failed)}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
