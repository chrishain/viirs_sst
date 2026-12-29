"""Shared command-line options."""
import argparse
from .case import Case
from .sensors import SENSORS
from .sources import FIND


def case_parser(text):
    p = argparse.ArgumentParser(description=text)
    p.add_argument("config")
    p.add_argument("--sensor", choices=list(SENSORS), help="override the sensor in the config")
    p.add_argument("--source", choices=list(FIND), help="override the VIIRS archive in the config")
    return p


def load(args):
    return Case.load(args.config, args.sensor, args.source)
