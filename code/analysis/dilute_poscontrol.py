#!/usr/bin/env python3

# dilutions of the positive control, to find the point where injection stops moving the output
#
# the positive control carries 0.2587 standalone on S2 and shifts EmerGNN by a lot, the real CYP
# feature carries 0.0066 and shifts nothing. somewhere between those two the effect disappears
# into seed noise, and knowing roughly where turns "below what this design can detect" from an
# assertion into a number
#
# diluting by replacing a fraction of drugs' profiles with other drugs' profiles keeps the scale
# and the per-dimension distribution exactly, because it is a permutation of whole profiles among
# the chosen subset, so the only thing that changes is how much the feature knows about the drug
# it is attached to. at fraction 0 this is the control and at fraction 1 it is the shuffled control

import argparse
import os

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

NDRUG = 1710


def readPairs(path):
    table = np.loadtxt(path, dtype = int)
    return table[:, 0], table[:, 1], table[:, 2]


def loadMatrix(path):
    data = np.load(path, allow_pickle = True)
    return np.nan_to_num(data["probs"].astype("float64")), [str(c) for c in data["columns"]]


def rolesOf(columns):
    groups = []
    for name in sorted({c.split("|")[0] for c in columns}):
        if (name + "|inhibitor") in columns and (name + "|substrate") in columns:
            groups.append(name)
    inhibitor = [columns.index(g + "|inhibitor") for g in groups]
    substrate = [columns.index(g + "|substrate") for g in groups]
    return groups, inhibitor, substrate


def pairFeature(probs, inhibitor, substrate, head, tail):
    forward = probs[head][:, inhibitor] * probs[tail][:, substrate]
    reverse = probs[tail][:, inhibitor] * probs[head][:, substrate]
    return np.hstack([forward, reverse])


# the archived feature-only protocol, kept exactly so the scores compare to the 0.2587 and 0.0066
# already in the record. the fixed-denominator value is reported alongside because that is what
# the report uses everywhere dumps exist
def standalone(probs, columns, train, test):
    groups, inhibitor, substrate = rolesOf(columns)
    model = LogisticRegression(max_iter = 2000, random_state = 1234, class_weight = "balanced")
    model.fit(pairFeature(probs, inhibitor, substrate, train[0], train[1]), train[2])
    predicted = model.predict(pairFeature(probs, inhibitor, substrate, test[0], test[1]))
    present = np.unique(test[2])
    moving = f1_score(test[2], predicted, average = "macro", zero_division = 0)
    fixed = f1_score(test[2], predicted, average = "macro", zero_division = 0, labels = present)
    return moving, fixed


# replace a fraction of drugs' whole profiles with each other's
def dilute(probs, fraction, seed):
    rng = np.random.default_rng(seed)
    out = probs.copy()
    count = int(round(fraction * NDRUG))
    if count < 2:
        return out
    chosen = rng.choice(NDRUG, count, replace = False)
    out[chosen] = probs[chosen[rng.permutation(count)]]
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default = "..")
    parser.add_argument("--out", default = "cyp_out_excl")
    parser.add_argument("--source", default = "poscontrol_direct_k5.npz")
    parser.add_argument("--targets", default = "0.10,0.03")
    parser.add_argument("--seed", type = int, default = 7)
    parser.add_argument("--steps", type = int, default = 9)
    args = parser.parse_args()

    outDir = os.path.join(os.path.expanduser(args.project), args.out)
    dataDir = os.path.join(outDir, "ddiben_cache")
    train = readPairs(os.path.join(dataDir, "S1_train_ddi.txt"))
    test = readPairs(os.path.join(dataDir, "S2_test_ddi.txt"))
    probs, columns = loadMatrix(os.path.join(outDir, args.source))

    print("reference points on S2 under this protocol")
    for fraction in (0.0, 1.0):
        score = standalone(dilute(probs, fraction, args.seed), columns, train, test)
        print("  fraction %.2f  moving %.4f  fixed %.4f" % (fraction, score[0], score[1]), flush = True)

    for target in [float(t) for t in args.targets.split(",")]:
        low, high = 0.0, 1.0
        best = None
        print("\nbisecting for a standalone macro-F1 near %.3f" % target, flush = True)
        for step in range(args.steps):
            mid = 0.5 * (low + high)
            score = standalone(dilute(probs, mid, args.seed), columns, train, test)
            print("  fraction %.4f  moving %.4f  fixed %.4f" % (mid, score[0], score[1]), flush = True)
            if best is None or abs(score[0] - target) < abs(best[1] - target):
                best = (mid, score[0], score[1])
            # more dilution means less information, so the score falls as the fraction rises
            if score[0] > target:
                low = mid
            else:
                high = mid
        fraction = best[0]
        matrix = dilute(probs, fraction, args.seed).astype("float32")
        name = "poscontrol_dilute_%03d.npz" % int(round(1000 * best[1]))
        path = os.path.join(outDir, name)
        np.savez_compressed(path,
                            probs = matrix,
                            columns = np.array(columns),
                            pairable_enzymes = np.array(sorted({c.split("|")[0] for c in columns})),
                            node_ids = np.arange(NDRUG),
                            dilution_fraction = np.array(fraction),
                            standalone_moving = np.array(best[1]),
                            standalone_fixed = np.array(best[2]),
                            note = np.array("DILUTED POSITIVE CONTROL derived from a feature fitted to "
                                            "the labels of all pairs including test. Never report as "
                                            "performance."))
        print("  chose fraction %.4f at moving %.4f, fixed %.4f -> %s"
              % (fraction, best[1], best[2], name), flush = True)


if __name__ == "__main__":
    main()
