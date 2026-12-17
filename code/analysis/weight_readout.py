#!/usr/bin/env python3

# how much the ten injected dimensions actually move the output, in logit units
#
# the first version of this compared the mean absolute weight on the cyp columns against the
# graph columns and it was useless, because the shuffled control, whose columns carry nothing
# by construction, still scored 1.21 times the graph columns. a weight is large when its input
# is small, and with weight decay at 1e-8 there is nothing pushing a useless column to zero
#
# so this multiplies the weight by the input the model actually saw and reports the spread of
# the resulting contribution across the test pairs. that is a real quantity in logit units and
# it is comparable between two conditions on the same split

import argparse
import os

import numpy as np
import torch


def readPairs(path):
    table = np.loadtxt(path, dtype = int)
    return table[:, 0], table[:, 1]


def loadFeature(path, shuffle, shuffleSeed):
    data = np.load(path, allow_pickle = True)
    probs = np.nan_to_num(data["probs"].astype("float64"))
    names = [str(c) for c in data["columns"]]
    # the patch permutes whole drug profiles before anything else, so the control has to be
    # rebuilt the same way or its contribution is computed from features the run never saw
    if shuffle:
        order = np.random.default_rng(shuffleSeed).permutation(probs.shape[0])
        probs = probs[order]
    enzymes = []
    for name in sorted({c.split("|")[0] for c in names}):
        if (name + "|inhibitor") in names and (name + "|substrate") in names:
            enzymes.append(name)
    inhibitor = probs[:, [names.index(e + "|inhibitor") for e in enzymes]]
    substrate = probs[:, [names.index(e + "|substrate") for e in enzymes]]
    return inhibitor, substrate


def pairBlock(inhibitor, substrate, head, tail):
    forward = inhibitor[head] * substrate[tail]
    reverse = inhibitor[tail] * substrate[head]
    return np.hstack([forward, reverse])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required = True)
    parser.add_argument("--cyp", required = True, help = "the npz the run was given")
    parser.add_argument("--test", required = True, help = "the split's test_ddi.txt")
    parser.add_argument("--shuffle", action = "store_true", help = "the run used --cyp_shuffle")
    parser.add_argument("--shuffleSeed", type = int, default = 1234)
    parser.add_argument("--label", default = "")
    args = parser.parse_args()

    state = torch.load(args.checkpoint, map_location = "cpu")
    key = "Wr.weight" if "Wr.weight" in state else "Wr.0.weight"
    weight = state[key].float().numpy()
    nDim = state["Went.weight"].shape[0]
    pairDim = weight.shape[1] - 2 * nDim
    if pairDim <= 0:
        raise SystemExit("this checkpoint has no injected block, head is %s" % (weight.shape,))
    graphPart = weight[:, :2 * nDim]
    cypPart = weight[:, 2 * nDim:]

    head, tail = readPairs(args.test)
    inhibitor, substrate = loadFeature(args.cyp, args.shuffle, args.shuffleSeed)
    block = pairBlock(inhibitor, substrate, head, tail)
    if block.shape[1] != pairDim:
        raise SystemExit("the npz gives %d dimensions but the head expects %d"
                         % (block.shape[1], pairDim))

    contribution = block @ cypPart.T
    spread = contribution.std(axis = 0)
    name = args.label if args.label else os.path.basename(args.checkpoint)

    print("%s" % name)
    print("  head %s, n_dim %d, pair_dim %d, %s"
          % (tuple(weight.shape), nDim, pairDim,
             "logit layer" if key == "Wr.weight" else "first layer of the MLP head, not logits"))
    print("  mean absolute weight, graph %.5f, cyp %.5f, ratio %.2f"
          % (np.abs(graphPart).mean(), np.abs(cypPart).mean(),
             np.abs(cypPart).mean() / np.abs(graphPart).mean()))
    print("  injected block, mean %.4f, mean L2 norm %.4f"
          % (block.mean(), np.linalg.norm(block, axis = 1).mean()))
    print("  contribution across test pairs, spread per output averaged: %.4f" % spread.mean())
    print("  largest single output spread: %.4f" % spread.max())
    print("  contribution range over pairs, averaged per output: %.4f"
          % (contribution.max(axis = 0) - contribution.min(axis = 0)).mean())


if __name__ == "__main__":
    main()
