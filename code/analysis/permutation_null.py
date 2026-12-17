#!/usr/bin/env python3
"""
Permutation null for the mechanism separation.

distribution_test.py used a single shuffle, which is one draw from the null
and cannot say how unusual the real effect is. This builds the null properly:
permute the CYP profiles across drugs N times, recompute the separation each
time, and locate the real value in that distribution.

The statistic is the rank-biserial A for

    s(a,b) = max_E P(a inhibits E) * P(b is a substrate of E)

between pairs labelled with a CYP-inhibition interaction type and pairs
labelled with a CYP-induction type. A = 0.5 is no separation. Both groups are
metabolic and involve the same enzymes, so a feature that merely tracked
molecular size or general metabolic liability would score A = 0.5 here.

Reports the real A, the null mean and standard deviation, how many standard
deviations out the real value sits, and a two-sided permutation p-value.
"""

import os
import sys
import numpy as np
from scipy.stats import mannwhitneyu

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from mechanism_classes import group_of, GROUPS

N_PERM = 500
NPZ = "/mnt/user-data/uploads/Project/cyp_out_excl/cyp_probs.npz"
DATA = "/home/claude/DDI-Bench/DDI_Ben/EmerGNN/DrugBank/data"


def load():
    d = np.load(NPZ, allow_pickle=True)
    P = np.nan_to_num(d["probs"].astype("float64"))
    cols = [str(c) for c in d["columns"]]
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


def A_stat(s, mask_a, mask_b):
    x, y = s[mask_a], s[mask_b]
    if len(x) == 0 or len(y) == 0:
        return float("nan")
    return mannwhitneyu(x, y, alternative="two-sided").statistic / (len(x) * len(y))


def run(split, part, contrasts):
    P, inh, sub, enz = load()
    h, t, r = read(split, part)
    g = np.array([group_of(v) for v in r])
    masks = {grp: (g == grp) for grp in GROUPS}

    Ph_inh_all = P[:, inh]
    Pt_sub_all = P[:, sub]

    def score(perm=None):
        if perm is None:
            a, b = Ph_inh_all[h], Pt_sub_all[t]
        else:
            a, b = Ph_inh_all[perm[h]], Pt_sub_all[perm[t]]
        return (a * b).max(axis=1)

    s_real = score()
    rng = np.random.default_rng(1234)
    n_drug = P.shape[0]

    print(f"\n{split} / {part}  ({len(r)} pairs, {N_PERM} permutations)")
    print("-" * 78)
    print(f"  {'contrast':<26s} {'n':>11s} {'A real':>8s} {'null mean':>10s} "
          f"{'null sd':>8s} {'z':>7s} {'perm p':>9s}")

    null_cache = None
    for ga, gb in contrasts:
        if masks[ga].sum() == 0 or masks[gb].sum() == 0:
            continue
        real = A_stat(s_real, masks[ga], masks[gb])

        if null_cache is None:
            null_cache = {}
        key = (ga, gb)
        nulls = np.empty(N_PERM)
        for i in range(N_PERM):
            perm = rng.permutation(n_drug)
            nulls[i] = A_stat(score(perm), masks[ga], masks[gb])
        mu, sd = np.nanmean(nulls), np.nanstd(nulls)
        z = (real - mu) / sd if sd > 0 else float("nan")
        # two-sided permutation p: how often the null is at least as extreme
        p = (np.sum(np.abs(nulls - mu) >= abs(real - mu)) + 1) / (N_PERM + 1)
        nn = f"{int(masks[ga].sum())}/{int(masks[gb].sum())}"
        print(f"  {ga[:12] + ' vs ' + gb[:11]:<26s} {nn:>11s} {real:>8.3f} "
              f"{mu:>10.3f} {sd:>8.3f} {z:>7.1f} {p:>9.4f}")


if __name__ == "__main__":
    contrasts = [("INHIBITION", "INDUCTION"),
                 ("INHIBITION", "PD"),
                 ("INHIBITION", "OTHER_PK"),
                 ("INHIBITION", "NONSPECIFIC")]
    for split in ("S2_finger_55", "S1_finger_55"):
        print("=" * 78)
        print(split)
        print("=" * 78)
        run(split, "test", contrasts)
