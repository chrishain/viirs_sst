import sys
from pathlib import Path
import pytest
from viirs_sst.case import Case

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "tests"))

CASES = [("case_gulfstream_20261222", "n20", "earthaccess"), ("case_gulfstream_20261222", "n21", "earthaccess"),
         ("case_gulfstream_20261222", "n20", "aws"), ("case_gulfstream_20260314", "snpp", "earthaccess")]


@pytest.fixture(scope="session", params=CASES, ids=lambda c: f"{c[1]}-{c[2]}")
def case(request):
    name, sensor, source = request.param
    c = Case.load(ROOT / f"config/{name}.yml", sensor, source, ROOT / "data")
    if not (c.dir / "rttov_in.nc").exists():
        pytest.skip("case data not downloaded")
    return c


@pytest.fixture(scope="session")
def scene(case):
    return case.scene()
