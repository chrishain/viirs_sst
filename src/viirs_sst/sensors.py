"""Everything that depends on which satellite carries VIIRS."""
from dataclasses import dataclass


@dataclass(frozen=True)
class Sensor:
    key: str
    name: str
    nasa: dict          # role -> (short name, version) at NASA LAADS
    aws: str | None     # NOAA open-data bucket, or None
    rttov: str          # tag in RTTOV coefficient file names
    i5_wavenumber: float     # cm-1, NWP SAF spectral response pages
    i5_nedt_210k: float      # K at 210 K, NOAA-21 VIIRS SDR validated-maturity table


def _nasa(prefix, version, mask, mask_version):
    return {"img": (f"{prefix}02IMG", version), "geo": (f"{prefix}03IMG", version),
            "cloud": (mask, mask_version),
            "mod": (f"{prefix}02MOD", version), "modgeo": (f"{prefix}03MOD", version)}


SENSORS = {s.key: s for s in (
    Sensor("snpp", "Suomi NPP", _nasa("VNP", "2", "CLDMSK_L2_VIIRS_SNPP", "2"), None,
           "jpss_0", 876.171, 0.40),
    Sensor("n20", "NOAA-20", _nasa("VJ1", "2.1", "CLDMSK_L2_VIIRS_NOAA20", "2"),
           "https://noaa-nesdis-n20-pds.s3.amazonaws.com/", "noaa_20", 878.241, 0.42),
    Sensor("n21", "NOAA-21", _nasa("VJ2", "2.1", "CLDMSK_L2_VIIRS_NOAA21", "1"),
           "https://noaa-nesdis-n21-pds.s3.amazonaws.com/", "noaa_21", 877.640, 0.35),
)}

# RTTOV channel numbers in the 22-channel VIIRS files, the same for all three satellites.
CHANNELS = {"I5": 21, "M15": 20, "M16": 22}


def get_sensor(key):
    try:
        return SENSORS[str(key).lower()]
    except KeyError:
        raise ValueError(f"unknown sensor {key!r}; choose from {', '.join(SENSORS)}") from None
