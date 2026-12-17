#!/usr/bin/env python3

# the nine S2 condition runs predate the per-pair dump instrumentation, so their numbers
# can only come from the run logs. this reads the evaluation lines out of a log and reports
# the mean over the scoring window, which is what the paper tables quote
#
# evaluation lines sometimes sit after a carriage return left by the progress bar, so the
# file is split on both separators before anything is matched

import argparse
import glob
import os
import re

import numpy as np

WINDOW = {"S1": (16, 34), "S2": (22, 40)}

LINE = re.compile(
    r":epoch:(\d+)\s.*?\[Test\]\s+f1:([0-9.]+)\s+acc:([0-9.]+)\s+kap:([0-9.]+)")


def readLog(path):
    raw = open(path, "rb").read().decode("utf-8", "replace")
    pieces = [p for part in raw.split("\n") for p in part.split("\r")]
    found = {}
    for piece in pieces:
        match = LINE.search(piece)
        if match is None:
            continue
        epoch = int(match.group(1))
        found[epoch] = (float(match.group(2)), float(match.group(3)), float(match.group(4)))
    return found


def windowMean(found, split):
    low = WINDOW[split][0]
    high = WINDOW[split][1]
    epochs = sorted(e for e in found if low <= e <= high)
    if len(epochs) == 0:
        return None
    rows = np.array([found[e] for e in epochs])
    return epochs, rows.mean(axis = 0), rows.std(axis = 0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description = "window means from EmerGNN run logs")
    parser.add_argument("logs", nargs = "+", help = "log files or globs")
    parser.add_argument("--split", required = True, choices = ["S1", "S2"])
    args = parser.parse_args()

    paths = []
    for item in args.logs:
        paths.extend(sorted(glob.glob(item)) if any(c in item for c in "*?[") else [item])

    expected = (WINDOW[args.split][1] - WINDOW[args.split][0]) // 2 + 1
    print("%-30s %5s %9s %9s %9s" % ("log", "evals", "macroF1", "accuracy", "kappa"))
    for path in paths:
        found = readLog(path)
        result = windowMean(found, args.split)
        if result is None:
            print("%-30s %5s  no evaluation inside the window" % (os.path.basename(path), "-"))
            continue
        flag = "" if len(result[0]) == expected else "  INCOMPLETE WINDOW"
        print("%-30s %5d %9.4f %9.4f %9.4f%s"
              % (os.path.basename(path), len(result[0]),
                 result[1][0], result[1][1], result[1][2], flag))
