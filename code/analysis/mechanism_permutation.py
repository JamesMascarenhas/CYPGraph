#!/usr/bin/env python3

# redoes every reported mechanism separation statistic at 10,000 permutations instead of 500
# the old count left the z values unstable to the first decimal and pinned every p at the
# resolution floor of 1/501, and two of the archived scripts score only one drug ordering
# so they never reproduced the reported numbers in the first place

import argparse
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import rankdata

CYPGENES = {"CYP1A2": 1544, "CYP2C19": 1557, "CYP2C9": 1559,
            "CYP2D6": 1565, "CYP2E1": 1571, "CYP3A4": 1576}
NDRUG = 1710


def readPairs(path):
    table = np.loadtxt(path, dtype = int)
    return table[:, 0], table[:, 1], table[:, 2]


# the two per-drug vectors the injected block is built from, inhibitor and substrate
def loadFeature(path):
    data = np.load(path, allow_pickle = True)
    probs = np.nan_to_num(data["probs"].astype("float64"))
    names = [str(c) for c in data["columns"]]
    enzymes = []
    for name in sorted({c.split("|")[0] for c in names}):
        if (name + "|inhibitor") in names and (name + "|substrate") in names:
            enzymes.append(name)
    inhibitor = probs[:, [names.index(e + "|inhibitor") for e in enzymes]]
    substrate = probs[:, [names.index(e + "|substrate") for e in enzymes]]
    return inhibitor, substrate, enzymes


# both orderings, because the model sees both and the one-ordering version in the archived
# scripts gives 0.782 on S2 where the report says 0.770
def pairScore(inhibitor, substrate, head, tail):
    forward = inhibitor[head] * substrate[tail]
    reverse = inhibitor[tail] * substrate[head]
    return np.maximum(forward.max(axis = 1), reverse.max(axis = 1))


# rank-biserial A, identical to mannwhitneyu's U/(n1*n2) with average ranks for ties
def fastAuc(scores, maskA, maskB):
    a = scores[maskA]
    b = scores[maskB]
    nA = len(a)
    nB = len(b)
    if nA == 0 or nB == 0:
        return float("nan")
    ranks = rankdata(np.concatenate([a, b]))
    return (ranks[:nA].sum() - nA * (nA + 1) / 2.0) / (nA * nB)


# one value per drug per group, so a drug carrying hundreds of pairs cannot drive the result
def drugLevelAuc(scores, head, tail, maskA, maskB):
    valueA = drugMeans(scores, head, tail, maskA)
    valueB = drugMeans(scores, head, tail, maskB)
    pooled = np.concatenate([valueA, valueB])
    flags = np.concatenate([np.ones(len(valueA), bool), np.zeros(len(valueB), bool)])
    return fastAuc(pooled, flags, ~flags)


def drugMeans(scores, head, tail, mask):
    total = np.zeros(NDRUG)
    count = np.zeros(NDRUG)
    for side in (head, tail):
        np.add.at(total, side[mask], scores[mask])
        np.add.at(count, side[mask], 1.0)
    seen = count > 0
    return total[seen] / count[seen]


# drugs with at least one edge to one of the six CYP genes, which is what the graph already knows
def cypLinkedDrugs(kgPath, entityPath):
    entity = json.load(open(entityPath))
    wanted = set()
    for name in CYPGENES:
        wanted.add(entity["Gene::%d" % CYPGENES[name]])
    frame = pd.read_csv(kgPath, sep = r"\s+", header = None, usecols = [0, 1],
                        names = ["head", "tail"], dtype = np.int64)
    linked = np.zeros(NDRUG, bool)
    for pair in (("head", "tail"), ("tail", "head")):
        drugSide = frame[pair[0]].to_numpy()
        geneSide = frame[pair[1]].to_numpy()
        keep = (drugSide < NDRUG) & np.isin(geneSide, list(wanted))
        linked[drugSide[keep]] = True
    return linked


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default = "..")
    parser.add_argument("--out", default = "cyp_out_excl")
    parser.add_argument("--perm", type = int, default = 10000)
    parser.add_argument("--seed", type = int, default = 1234)
    args = parser.parse_args()

    outDir = os.path.join(os.path.expanduser(args.project), args.out)
    dataDir = os.path.join(outDir, "ddiben_cache")
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from mechanism_classes import group_of, GROUPS

    inhibitor, substrate, enzymes = loadFeature(os.path.join(outDir, "cyp_probs.npz"))
    print("enzymes carrying both roles: %s, so the injected block is %d dimensions"
          % (",".join(enzymes), 2 * len(enzymes)))
    linked = cypLinkedDrugs(os.path.join(dataDir, "KG.txt"),
                            os.path.join(dataDir, "entity_drug.json"))
    print("drugs with at least one CYP gene edge: %d of %d" % (linked.sum(), NDRUG))

    rng = np.random.default_rng(args.seed)
    for split in ("S2", "S1"):
        head, tail, relation = readPairs(os.path.join(dataDir, "%s_test_ddi.txt" % split))
        groups = np.array([group_of(r) for r in relation])

        contrasts = []
        for other in ("INDUCTION", "OTHER_PK", "PD", "NONSPECIFIC"):
            if (groups == other).sum() > 0:
                contrasts.append(("INHIBITION vs " + other,
                                  groups == "INHIBITION", groups == other))

        # the redundancy stratification, only computable on S1 where induction is not degenerate
        if split == "S1":
            nLinked = linked[head].astype(int) + linked[tail].astype(int)
            for count in (0, 1, 2):
                stratum = nLinked == count
                label = {0: "no CYP edge either drug", 1: "edge on one drug",
                         2: "edges on both drugs"}[count]
                contrasts.append(("  stratum, " + label,
                                  (groups == "INHIBITION") & stratum,
                                  (groups == "INDUCTION") & stratum))

        scoresReal = pairScore(inhibitor, substrate, head, tail)
        realA = []
        realDrug = []
        for item in contrasts:
            realA.append(fastAuc(scoresReal, item[1], item[2]))
            realDrug.append(drugLevelAuc(scoresReal, head, tail, item[1], item[2]))

        nulls = np.empty((args.perm, len(contrasts)))
        for i in range(args.perm):
            order = rng.permutation(NDRUG)
            scores = pairScore(inhibitor[order], substrate[order], head, tail)
            for j in range(len(contrasts)):
                nulls[i, j] = fastAuc(scores, contrasts[j][1], contrasts[j][2])

        print("\n%s test, %d pairs, %d permutations of the drug profiles"
              % (split, len(head), args.perm))
        print("%-34s %11s %7s %7s %9s %7s %9s %9s"
              % ("contrast", "n", "A", "drug A", "null mean", "null sd", "z", "perm p"))
        for j in range(len(contrasts)):
            column = nulls[:, j]
            mu = np.nanmean(column)
            sd = np.nanstd(column)
            z = (realA[j] - mu) / sd if sd > 0 else float("nan")
            extreme = np.sum(np.abs(column - mu) >= abs(realA[j] - mu))
            p = (extreme + 1) / (args.perm + 1)
            counts = "%d/%d" % (contrasts[j][1].sum(), contrasts[j][2].sum())
            print("%-34s %11s %7.3f %7.3f %9.3f %7.3f %9.1f %9.5f"
                  % (contrasts[j][0], counts, realA[j], realDrug[j], mu, sd, z, p))
        print("the smallest attainable p at %d permutations is %.5f"
              % (args.perm, 1.0 / (args.perm + 1)))


if __name__ == "__main__":
    main()
