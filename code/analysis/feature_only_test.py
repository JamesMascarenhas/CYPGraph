#!/usr/bin/env python3
"""
Feature-only test of the CYP pair feature. No EmerGNN, no GPU.

Question: does the 10-dimensional directional CYP pair feature carry
information about interaction type for drug pairs whose drugs the model has
never seen? If it carries none, injecting it into EmerGNN cannot help and the
project needs rethinking. If it carries signal, and the signal sits where the
pharmacology predicts, that is preliminary evidence for both RQs before a
single GPU hour is spent.

Three tests, each against a shuffled-profile control:

  1. Full multiclass prediction, macro-F1 on the held-out split.
  2. INHIBITION vs INDUCTION. The sharpest test available. Both groups are
     metabolic and both involve the same enzymes, so a feature that encodes
     inhibition specifically should separate them, while anything generic
     about metabolism or molecular size should not.
  3. INHIBITION vs PD. Looser, but larger.

The shuffled control permutes CYP profiles across drugs. Feature count,
marginal distributions and the classifier are identical; only the
drug-to-enzyme correspondence is destroyed. Any accuracy that survives
shuffling came from the shape of the feature distribution, not from the
pharmacology.
"""

import argparse
import json
import os
import sys
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, roc_auc_score

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mechanism_classes import group_of, GROUPS

SEED = 1234
# both paths come from the command line, so the script runs on a machine other than
# the one it was written on. see --help
NPZ = ""
DATA = ""


def load_probs(path, shuffle=False, seed=SEED):
    d = np.load(path, allow_pickle=True)
    P = np.nan_to_num(d["probs"].astype("float64"))
    cols = [str(c) for c in d["columns"]]
    if shuffle:
        P = P[np.random.default_rng(seed).permutation(P.shape[0])]
    enz = [e for e in sorted({c.split("|")[0] for c in cols})
           if f"{e}|inhibitor" in cols and f"{e}|substrate" in cols]
    inh = [cols.index(f"{e}|inhibitor") for e in enz]
    sub = [cols.index(f"{e}|substrate") for e in enz]
    return P, np.array(inh), np.array(sub), enz


def pair_feature(P, inh, sub, h, t):
    fwd = P[h][:, inh] * P[t][:, sub]
    rev = P[t][:, inh] * P[h][:, sub]
    return np.hstack([fwd, rev])


def read_split(split, part):
    H, T, R = [], [], []
    with open(f"{DATA}/{split}/{part}_ddi.txt") as fh:
        for line in fh:
            a = line.split()
            if len(a) >= 3:
                H.append(int(a[0])); T.append(int(a[1])); R.append(int(a[2]))
    return np.array(H), np.array(T), np.array(R)


def multiclass(Xtr, ytr, Xte, yte, label):
    clf = LogisticRegression(max_iter=2000, random_state=SEED,
                             class_weight="balanced")
    clf.fit(Xtr, ytr)
    pred = clf.predict(Xte)
    f1 = f1_score(yte, pred, average="macro", zero_division=0)
    acc = (pred == yte).mean()
    print(f"  {label:<22s} macro-F1={f1:.4f}  acc={acc:.4f}")
    return f1, acc, pred


def binary(Xtr, ytr, Xte, yte, label):
    if len(np.unique(ytr)) < 2 or len(np.unique(yte)) < 2:
        print(f"  {label:<22s} skipped, one class only")
        return float("nan")
    clf = RandomForestClassifier(n_estimators=400, n_jobs=-1, random_state=SEED,
                                 min_samples_leaf=5, class_weight="balanced")
    clf.fit(Xtr, ytr)
    p = clf.predict_proba(Xte)[:, 1]
    auc = roc_auc_score(yte, p)
    print(f"  {label:<22s} ROC-AUC={auc:.4f}   "
          f"(train {len(ytr)}, test {len(yte)}, test pos {int(yte.sum())})")
    return auc


def run(split):
    print("=" * 74)
    print(f"{split}")
    print("=" * 74)
    htr, ttr, rtr = read_split(split, "train")
    hte, tte, rte = read_split(split, "test")

    gtr = np.array([group_of(r) for r in rtr])
    gte = np.array([group_of(r) for r in rte])
    print("test pairs by mechanism group:")
    for g in GROUPS:
        print(f"  {g:<12s} train {int((gtr==g).sum()):>7d}   test {int((gte==g).sum()):>5d}")
    print()

    for tag, shuf in (("real", False), ("shuffled", True)):
        P, inh, sub, enz = load_probs(NPZ, shuffle=shuf)
        Xtr = pair_feature(P, inh, sub, htr, ttr)
        Xte = pair_feature(P, inh, sub, hte, tte)

        print(f"[{tag}] features over {','.join(enz)} -> {Xtr.shape[1]} dims")
        multiclass(Xtr, rtr, Xte, rte, "all 86 types")

        for a, b in (("INHIBITION", "INDUCTION"), ("INHIBITION", "PD")):
            mtr = np.isin(gtr, [a, b]); mte = np.isin(gte, [a, b])
            binary(Xtr[mtr], (gtr[mtr] == a).astype(int),
                   Xte[mte], (gte[mte] == a).astype(int), f"{a} vs {b}")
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
    for s in ("S2_finger_55", "S1_finger_55"):
        run(s)
