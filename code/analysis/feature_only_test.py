#!/usr/bin/env python3

# does the ten-dimensional pair feature carry anything about interaction type on its own,
# with no emergnn and no gpu. if it carries nothing then injecting it cannot help, and if it
# carries signal where the pharmacology predicts then that is evidence before a gpu hour is
# spent
#
# three tests, the full 86-way prediction and then inhibition against induction and against
# pd. inhibition against induction is the sharpest of them, since both groups are metabolic
# and use the same enzymes, so anything generic about metabolism or molecular size cannot
# separate them
#
# every test runs against a shuffled-profile control, which holds the feature count, the
# marginals and the classifier fixed and destroys only the drug-to-enzyme correspondence, so
# whatever survives the shuffle came from the shape of the distribution and not the
# pharmacology

import argparse
import json
import os
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mechanism_classes import groupOf, GROUPS

SEED = 1234
# both paths come from the command line, so the script runs on a machine other than
# the one it was written on. see --help
NPZ = ""
DATA = ""


def loadProbs(path, shuffle = False, seed = SEED):
    data = np.load(path, allow_pickle = True)
    probs = np.nan_to_num(data["probs"].astype("float64"))
    columns = [str(c) for c in data["columns"]]
    if shuffle:
        probs = probs[np.random.default_rng(seed).permutation(probs.shape[0])]
    enzymes = []
    for name in sorted({c.split("|")[0] for c in columns}):
        if f"{name}|inhibitor" in columns and f"{name}|substrate" in columns:
            enzymes.append(name)
    inhibitor = [columns.index(f"{e}|inhibitor") for e in enzymes]
    substrate = [columns.index(f"{e}|substrate") for e in enzymes]
    return probs, np.array(inhibitor), np.array(substrate), enzymes


def pairFeature(probs, inhibitor, substrate, head, tail):
    forward = probs[head][:, inhibitor] * probs[tail][:, substrate]
    reverse = probs[tail][:, inhibitor] * probs[head][:, substrate]
    return np.hstack([forward, reverse])


def readSplit(split, part):
    heads = []
    tails = []
    relations = []
    with open(f"{DATA}/{split}/{part}_ddi.txt") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) >= 3:
                heads.append(int(fields[0]))
                tails.append(int(fields[1]))
                relations.append(int(fields[2]))
    return np.array(heads), np.array(tails), np.array(relations)


def multiclass(trainX, trainY, testX, testY, label):
    model = LogisticRegression(max_iter = 2000, random_state = SEED,
                               class_weight = "balanced")
    model.fit(trainX, trainY)
    pred = model.predict(testX)
    f1 = f1_score(testY, pred, average = "macro", zero_division = 0)
    acc = (pred == testY).mean()
    print(f"  {label:<22s} macro-F1={f1:.4f}  acc={acc:.4f}")
    return f1, acc, pred


def binary(trainX, trainY, testX, testY, label):
    if len(np.unique(trainY)) < 2 or len(np.unique(testY)) < 2:
        print(f"  {label:<22s} skipped, one class only")
        return float("nan")
    model = RandomForestClassifier(n_estimators = 400, n_jobs = -1, random_state = SEED,
                                   min_samples_leaf = 5, class_weight = "balanced")
    model.fit(trainX, trainY)
    scores = model.predict_proba(testX)[:, 1]
    auc = roc_auc_score(testY, scores)
    print(f"  {label:<22s} ROC-AUC={auc:.4f}   "
          f"(train {len(trainY)}, test {len(testY)}, test pos {int(testY.sum())})")
    return auc


def run(split):
    print("=" * 74)
    print(f"{split}")
    print("=" * 74)
    trainHead, trainTail, trainRelation = readSplit(split, "train")
    testHead, testTail, testRelation = readSplit(split, "test")

    trainGroup = np.array([groupOf(r) for r in trainRelation])
    testGroup = np.array([groupOf(r) for r in testRelation])
    print("test pairs by mechanism group:")
    for group in GROUPS:
        nTrain = int((trainGroup == group).sum())
        nTest = int((testGroup == group).sum())
        print(f"  {group:<12s} train {nTrain:>7d}   test {nTest:>5d}")
    print()

    for tag in ("real", "shuffled"):
        probs, inhibitor, substrate, enzymes = loadProbs(NPZ, shuffle = tag == "shuffled")
        trainX = pairFeature(probs, inhibitor, substrate, trainHead, trainTail)
        testX = pairFeature(probs, inhibitor, substrate, testHead, testTail)

        print(f"[{tag}] features over {','.join(enzymes)} -> {trainX.shape[1]} dims")
        multiclass(trainX, trainRelation, testX, testRelation, "all 86 types")

        # inhibition is always the positive class, so only the comparison group varies
        for other in ("INDUCTION", "PD"):
            trainMask = np.isin(trainGroup, ["INHIBITION", other])
            testMask = np.isin(testGroup, ["INHIBITION", other])
            binary(trainX[trainMask], (trainGroup[trainMask] == "INHIBITION").astype(int),
                   testX[testMask], (testGroup[testMask] == "INHIBITION").astype(int),
                   f"INHIBITION vs {other}")
        print()


if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    parser = argparse.ArgumentParser(
        description = "feature-only test of the CYP pair feature, no EmerGNN and no GPU")
    parser.add_argument("--cyp",
                        default = os.path.normpath(
                            os.path.join(here, "..", "..", "features", "cyp_probs.npz")),
                        help = "the injected feature matrix, default is the copy in this package")
    parser.add_argument("--data", required = True,
                        help = "path to DDI-Bench/DDI_Ben/EmerGNN/DrugBank/data from a DDI-Ben "
                               "clone, which holds the split folders this test reads")
    args = parser.parse_args()
    if not os.path.isfile(args.cyp):
        raise SystemExit("feature matrix not found: %s" % args.cyp)
    if not os.path.isdir(args.data):
        raise SystemExit("split directory not found: %s\n"
                         "clone DDI-Ben and point --data at its DrugBank/data folder" % args.data)
    NPZ = args.cyp
    DATA = args.data
    for split in ("S2_finger_55", "S1_finger_55"):
        run(split)
