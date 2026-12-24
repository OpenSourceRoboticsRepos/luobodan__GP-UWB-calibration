"""Extra checks, not part of the pass criterion (needs a finished run_demo.py).

usage: python extra_checks.py <OUT_DIR of run_demo.py>

draw3D_arround_MCD.py searches z only within 5 cm of the height listed in the
script, and that list equals the published anchor positions within 3 cm. Here
the same fitted models are searched without that prior, coarse to fine as in
the paper, and compared with two simple baselines on the raw ranges:
the tag position with the shortest range, and robust least squares.
"""
import glob
import itertools
import os
import sys

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import fast_gp
from run_demo import CODE, TRUTH


def best_ten(model, axes):
    points = np.array(list(itertools.product(*axes)))
    value = np.concatenate([model.predict(points[k:k + 512])
                            for k in range(0, len(points), 512)])
    return points[np.argsort(value)[-10:]].mean(axis=0)


def search(model):
    """Maximum of the GP mean over the whole site, no prior on the anchor."""
    plane = np.linspace(-400, 500, 181)
    centre = best_ten(model, (plane, plane, np.linspace(-20, 30, 11)))
    for half, half_z, count in ((15, 8, 31), (3, 2, 25)):
        axes = [np.linspace(c - h, c + h, count)
                for c, h in zip(centre, (half, half, half_z))]
        centre = best_ten(model, axes)
    return centre


def solve(points, ranges):
    """Range least squares with a robust loss, several starting heights."""
    start = points[np.argmin(ranges)]
    fits = [least_squares(
        lambda a: np.linalg.norm(points - a, axis=1) - ranges,
        start + [0, 0, dz], loss="soft_l1") for dz in (-5, 1, 5)]
    return min(fits, key=lambda f: f.cost).x


def main():
    fast_gp.install()
    files = sorted(glob.glob(os.path.join(CODE, "MCDUWB/train/*.csv")))
    data = pd.concat([pd.read_csv(f) for f in files])
    print("error in m, 3D (XY)")
    print("anchor   GP, no prior     shortest range   least squares")
    table = []
    for i in range(10):
        model = joblib.load(os.path.join(
            sys.argv[1], "pipeline_model3D_sqrtinv_%d.pkl" % i))
        points, ranges = [], []
        for tag in (0, 1):
            dist = data["dis_%d_%d" % (tag, i)].to_numpy()
            used = (dist > 0) & (dist < 100)
            points.append(data[["pt%d%s" % (tag, c) for c in "xyz"]]
                          .to_numpy()[used])
            ranges.append(dist[used])
        points, ranges = np.concatenate(points), np.concatenate(ranges)
        found = (search(model), points[np.argmin(ranges)],
                 solve(points, ranges))
        row = []
        for estimate in found:
            diff = estimate - TRUTH[i]
            row += [np.linalg.norm(diff), np.linalg.norm(diff[:2])]
        table.append(row)
        print("A%d    " % i + "   ".join(
            "%7.2f (%6.2f)" % (row[k], row[k + 1]) for k in (0, 2, 4)),
            " GP at", found[0].round(2), flush=True)
    mean = np.mean(table[1:], axis=0)
    print("A1-A9 " + "   ".join(
        "%7.2f (%6.2f)" % (mean[k], mean[k + 1]) for k in (0, 2, 4)))


if __name__ == "__main__":
    main()
