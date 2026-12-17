#!/usr/bin/env python3
"""
Positive control for the pair-level injection point, and the honest version of
the "how much can ten product dimensions carry" question.

The injected block in EmerGNN is [u_a * v_b, u_b * v_a] over five groups, where
u and v are two per-drug vectors (inhibitor and substrate probabilities in the
real feature). This script fits u and v directly to the interaction labels by
gradient descent, using the labels of every pair in both splits, train,
validation and test. That leakage is deliberate. The result is a feature with
the same geometry as the real one (pair_dim = 10, ten distinct dimensions) that
is known to be highly informative, so:

  if EmerGNN's score moves when it is injected, the injection point works and
  the null for the real feature is about what the CYP feature knows;
  if it does not move, the injection point itself is inert.

It also settles the ceiling question. Factorizing the drug-by-type frequency
matrix (rank_bound.py) is not an upper bound, because it optimizes a different
objective. Fitting the product feature to the labels directly gives a standalone
macro-F1 more than ten times higher at the same ten dimensions.

NEVER report a number from this feature as performance. It has seen the test
labels.

The saved matrix is rescaled so the block has the same average per-dimension
spread over the training pairs as the real feature, since the unstandardized
injection path is sensitive to scale and the control should arrive at the scale
the real feature arrived at. Rescaling does not change the information.

  python3 fit_poscontrol.py --project .. --out cyp_out_excl
"""

import argparse
import os
import time

import numpy as np
import scipy.sparse as sp
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score

N_DRUG = 1710
N_TYPE = 86


def readPairs(path):
    table = np.loadtxt(path, dtype = int)
    return table[:, 0], table[:, 1], table[:, 2]


def pairFeature(u, v, head, tail):
    # same construction as _cyp_pair_feature in the patch
    return np.hstack([u[head] * v[tail], u[tail] * v[head]])


def columnsOf(path):
    data = np.load(path, allow_pickle = True)
    probs = np.nan_to_num(data["probs"].astype("float64"))
    names = [str(c) for c in data["columns"]]
    groups = [g for g in sorted({c.split("|")[0] for c in names})
              if (g + "|inhibitor") in names and (g + "|substrate") in names]
    u = probs[:, [names.index(g + "|inhibitor") for g in groups]]
    v = probs[:, [names.index(g + "|substrate") for g in groups]]
    return u, v


def standalone(u, v, train, tests, label):
    # the feature-only protocol of feature_only_test.py: balanced multinomial
    # logistic regression fitted on the training pairs, macro-F1 on each test split
    model = LogisticRegression(max_iter = 2000, random_state = 1234, class_weight = "balanced")
    model.fit(pairFeature(u, v, train[0], train[1]), train[2])
    parts = []
    for name in tests:
        head, tail, rel = tests[name]
        pred = model.predict(pairFeature(u, v, head, tail))
        parts.append(f"{name} {f1_score(rel, pred, average = 'macro', zero_division = 0):.4f}")
    print(f"  {label:<44s} " + "   ".join(parts), flush = True)


def fit(head, tail, rel, rank, steps, seed):
    # full-batch Adam on class-balanced cross-entropy, written out in numpy so
    # it needs no torch. Parameters are u, v (drugs x rank) and a linear head.
    nPair = len(head)
    rng = np.random.default_rng(seed)
    u = rng.uniform(0.2, 1.0, (N_DRUG, rank)).astype(np.float32)
    v = rng.uniform(0.2, 1.0, (N_DRUG, rank)).astype(np.float32)
    w = rng.normal(0, 0.1, (2 * rank, N_TYPE)).astype(np.float32)
    b = np.zeros(N_TYPE, np.float32)

    count = np.bincount(rel, minlength = N_TYPE).astype(np.float64)
    weight = nPair / (np.count_nonzero(count) * count[rel])
    weight = (weight / weight.sum()).astype(np.float32)

    rows = np.arange(nPair)
    ones = np.ones(nPair, np.float32)
    byHead = sp.csr_matrix((ones, (head, rows)), shape = (N_DRUG, nPair))
    byTail = sp.csr_matrix((ones, (tail, rows)), shape = (N_DRUG, nPair))

    params = [u, v, w, b]
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    rate = 0.03
    start = time.time()
    for step in range(1, steps + 1):
        uh, ut, vh, vt = u[head], u[tail], v[head], v[tail]
        feature = np.hstack([uh * vt, ut * vh])
        logit = feature @ w + b
        logit -= logit.max(1, keepdims = True)
        prob = np.exp(logit)
        prob /= prob.sum(1, keepdims = True)
        if step % 250 == 0 or step == steps:
            loss = float(-(weight * np.log(prob[rows, rel] + 1e-12)).sum())
            print(f"  step {step:>5d}  balanced loss {loss:.4f}  {time.time() - start:.0f}s", flush = True)
        grad = prob
        grad[rows, rel] -= 1
        grad *= weight[:, None]
        gFeature = grad @ w.T
        gFwd, gRev = gFeature[:, :rank], gFeature[:, rank:]
        grads = [byHead @ (gFwd * vt) + byTail @ (gRev * vh),
                 byTail @ (gFwd * uh) + byHead @ (gRev * ut),
                 feature.T @ grad,
                 grad.sum(0)]
        for i in range(4):
            first[i] = 0.9 * first[i] + 0.1 * grads[i]
            second[i] = 0.999 * second[i] + 0.001 * grads[i] * grads[i]
            params[i] -= rate * (first[i] / (1 - 0.9 ** step)) / (np.sqrt(second[i] / (1 - 0.999 ** step)) + 1e-8)
    return u.astype(np.float64), v.astype(np.float64)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default = "..")
    parser.add_argument("--out", default = "cyp_out_excl")
    parser.add_argument("--rank", type = int, default = 5)
    parser.add_argument("--steps", type = int, default = 1500)
    parser.add_argument("--seed", type = int, default = 0)
    args = parser.parse_args()

    outDir = os.path.join(os.path.expanduser(args.project), args.out)
    dataDir = os.path.join(outDir, "ddiben_cache")
    train = readPairs(os.path.join(dataDir, "S1_train_ddi.txt"))
    tests = {s: readPairs(os.path.join(dataDir, f"{s}_test_ddi.txt")) for s in ("S1", "S2")}
    valids = [readPairs(os.path.join(dataDir, f"{s}_valid_ddi.txt")) for s in ("S1", "S2")]
    everything = [train] + valids + [tests["S1"], tests["S2"]]
    head = np.concatenate([p[0] for p in everything])
    tail = np.concatenate([p[1] for p in everything])
    rel = np.concatenate([p[2] for p in everything])
    print(f"fitting rank {args.rank} ({2 * args.rank} dims) on {len(head)} pairs, all splits, leakage intended")

    u, v = fit(head, tail, rel, args.rank, args.steps, args.seed)

    realU, realV = columnsOf(os.path.join(outDir, "cyp_probs.npz"))
    realSpread = pairFeature(realU, realV, train[0], train[1]).std(0).mean()
    spread = pairFeature(u, v, train[0], train[1])[:, :args.rank].std(0)
    scale = np.sqrt(realSpread / spread)
    uScaled, vScaled = u * scale, v * scale

    print("\nstandalone macro-F1, feature alone, no EmerGNN:")
    standalone(realU, realV, train, tests, "real CYP feature")
    standalone(u, v, train, tests, "fitted control, as fitted")
    standalone(uScaled, vScaled, train, tests, "fitted control, at real-feature scale (saved)")
    order = np.random.default_rng(1234).permutation(N_DRUG)
    standalone(uScaled[order], vScaled[order], train, tests, "saved control, shuffled across drugs")

    names = []
    matrix = np.zeros((N_DRUG, 2 * args.rank), np.float32)
    for k in range(args.rank):
        names += [f"GRP{k}|inhibitor", f"GRP{k}|substrate"]
        matrix[:, 2 * k] = uScaled[:, k]
        matrix[:, 2 * k + 1] = vScaled[:, k]
    outPath = os.path.join(outDir, f"poscontrol_direct_k{args.rank}.npz")
    np.savez_compressed(outPath,
                        probs = matrix,
                        columns = np.array(names),
                        pairable_enzymes = np.array([f"GRP{k}" for k in range(args.rank)]),
                        node_ids = np.arange(N_DRUG),
                        note = np.array("POSITIVE CONTROL fitted to the labels of all pairs including "
                                        "validation and test. Never report as performance."))
    print("\nwrote", outPath)


if __name__ == "__main__":
    main()
