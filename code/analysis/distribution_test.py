#!/usr/bin/env python3
"""
Assumption-free version of the mechanism test. No classifier, no fitting.

For each drug pair, the strongest inhibitor-substrate match across the five
enzymes is

    s(a,b) = max_E  P(a inhibits E) * P(b is a substrate of E)

If the feature encodes what it is supposed to encode, s should be larger for
pairs labelled with a CYP-inhibition interaction type than for pairs labelled
with a CYP-induction type or a purely pharmacodynamic type. That comparison
needs no model, so it cannot be an artefact of a classifier's inductive bias.

Reported for every mechanism group: median s, the rank-biserial effect size
against the INHIBITION group, and a Mann-Whitney U p-value. Then the same
thing with CYP profiles permuted across drugs, which should erase it.
"""

import os
import sys
import numpy as np
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mechanism_classes import group_of, GROUPS

SEED = 1234
NPZ = "/mnt/user-data/uploads/Project/cyp_out_excl/cyp_probs.npz"
DATA = "/home/claude/DDI-Bench/DDI_Ben/EmerGNN/DrugBank/data"


def load(shuffle=False):
    d = np.load(NPZ, allow_pickle=True)
    P = np.nan_to_num(d["probs"].astype("float64"))
    cols = [str(c) for c in d["columns"]]
    if shuffle:
        P = P[np.random.default_rng(SEED).permutation(P.shape[0])]
    enz = [e for e in sorted({c.split("|")[0] for c in cols})
           if f"{e}|inhibitor" in cols and f"{e}|substrate" in cols]
    inh = np.array([cols.index(f"{e}|inhibitor") for e in enz])
    sub = np.array([cols.index(f"{e}|substrate") for e in enz])
    return P, inh, sub, enz


def read(split, part):
    H, T, R = [], [], []
    with open(f"{DATA}/{split}/{part}_ddi.txt") as fh:
        for line in fh:
            a = line.split()
            if len(a) >= 3:
                H.append(int(a[0])); T.append(int(a[1])); R.append(int(a[2]))
    return np.array(H), np.array(T), np.array(R)


def score(P, inh, sub, h, t):
    """max over enzymes of P(h inhibits E) * P(t substrate of E)."""
    return (P[h][:, inh] * P[t][:, sub]).max(axis=1)


def rank_biserial(x, y):
    """Effect size from U: 0.5 = no difference, 1.0 = complete separation."""
    u = mannwhitneyu(x, y, alternative="two-sided").statistic
    return u / (len(x) * len(y))


def report(split, part):
    h, t, r = read(split, part)
    g = np.array([group_of(v) for v in r])
    print(f"\n{split} / {part}: {len(r)} pairs")
    print("-" * 74)
    for tag, shuf in (("real", False), ("shuffled", True)):
        P, inh, sub, enz = load(shuffle=shuf)
        s = score(P, inh, sub, h, t)
        base = s[g == "INHIBITION"]
        print(f"[{tag}]")
        print(f"  {'group':<12s} {'n':>7s} {'median s':>10s} {'mean s':>9s} "
              f"{'A vs INH':>9s} {'p':>12s}")
        for grp in GROUPS:
            x = s[g == grp]
            if len(x) == 0:
                continue
            if grp == "INHIBITION":
                print(f"  {grp:<12s} {len(x):>7d} {np.median(x):>10.4f} "
                      f"{x.mean():>9.4f} {'-':>9s} {'-':>12s}")
            else:
                a = rank_biserial(base, x)
                p = mannwhitneyu(base, x, alternative="two-sided").pvalue
                print(f"  {grp:<12s} {len(x):>7d} {np.median(x):>10.4f} "
                      f"{x.mean():>9.4f} {a:>9.3f} {p:>12.3g}")
        print()


if __name__ == "__main__":
    for split in ("S2_finger_55", "S1_finger_55"):
        print("=" * 74)
        print(split)
        print("=" * 74)
        report(split, "train")
        report(split, "test")
