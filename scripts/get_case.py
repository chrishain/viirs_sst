"""Choose the overpass and download VIIRS and the two bracketing HRRR hours, and GFS if asked."""
from concurrent.futures import ProcessPoolExecutor
from viirs_sst import cli, io_gfs, io_hrrr

if __name__ == "__main__":
    case = cli.load(cli.case_parser(__doc__).parse_args())
    o = case.fetch_viirs()
    print(f"{case.sensor.name} via {o.source}: {o.start:%Y-%m-%d %H:%M:%S}, covers {o.coverage:.0%} of the box")
    when = case.scene().time
    todo = [t for t in case.hrrr_times(when) if not case.hrrr_path(t).exists()]
    with ProcessPoolExecutor(2) as ex:
        jobs = [ex.submit(io_hrrr.download, t, case.hrrr_path(t), case.hrrr_box()) for t in todo]
        for j in jobs:
            j.result()
    if case.cfg["atmosphere"] == "gfs":
        for t in case.hrrr_times(when):
            if not case.gfs_path(t).exists():
                io_gfs.download(t, case.gfs_path(t), case.hrrr_bounds())
    print(f"box time {when:%H:%M:%S}, HRRR " + ", ".join(case.hrrr_path(t).name for t in case.hrrr_times(when)))
