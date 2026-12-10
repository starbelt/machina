"""
Build data/fire_timing.csv: when, along the relative orbit, the fires start.

You do not need to run this. It reads a table of the thesis repository that is not published;
the CSV it writes is committed, and everything else in this example reads that CSV.

A relative orbit lasts one sidereal day, so it drifts about 4 minutes per day against the clock.
Each fire of the 2025 season replay is placed on that sidereal cycle, counted from EPOCH_ISO,
and weighted by the value the replay credits it at full reception. The output is the share of the
season's value whose fires start in each of the cycle's scans.

    python examples/flyby_fleet/make_fire_timing.py <run>/per_track.csv
"""

import argparse
import csv
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from flyby_fleet.inputs import DATA, load_params
from flyby_fleet.reception import EPOCH_ISO, scans_per_orbit
from machina.astro.time import seconds_from_iso

# per_track.csv counts t0 in seconds from here.
REPLAY_ZERO_ISO = "2025-01-01T00:00:00Z"


def fire_weights(rows, p) -> np.ndarray:
    """Share of the replayed value whose fires start in each scan of the sidereal cycle."""
    scans = scans_per_orbit(p)
    offset = seconds_from_iso(REPLAY_ZERO_ISO) - seconds_from_iso(EPOCH_ISO)
    weights = np.zeros(scans)
    for row in rows:
        if int(float(row["headline"])) != 1:    # the fires the season score is taken over
            continue
        cycles = (float(row["t0"]) + offset) / p.T_sid
        weights[int(math.floor((cycles % 1.0) * scans))] += float(row["G"])
    return weights / weights.sum()


def main():
    parser = argparse.ArgumentParser(description=__doc__.strip().splitlines()[0])
    parser.add_argument("tracks", type=Path, help="per_track.csv of a season replay run")
    parser.add_argument("--out", type=Path, default=DATA / "fire_timing.csv")
    args = parser.parse_args()
    with open(args.tracks, newline="") as handle:
        weights = fire_weights(csv.DictReader(handle), load_params())
    with open(args.out, "w", newline="") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        writer.writerow(("scan", "weight"))
        writer.writerows((scan, repr(float(weight))) for scan, weight in enumerate(weights))
    print(f"{args.out}: {weights.size} scans, largest share {weights.max():.4f}")


if __name__ == "__main__":
    main()
