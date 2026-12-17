#!/usr/bin/env python3

# version 2. the v1 script scored the modal prediction across the window, which acts as an
# ensemble and is not what any single evaluation produces, and it used sklearn's moving
# denominator inside strata so two conditions were scored over different class sets. it also
# used a split-half floor, which measures wobble inside one run and is far too generous for
# comparing two runs
#
# this version scores every evaluation separately and averages, pins the denominator per
# stratum, implements the stratified direction test the decision rule names, and takes its
# floor from runs in the same information state rather than from halves of one run
#
# it reports per run rather than per contrast, so any pair can be formed afterwards and the
# regression table can be checked row by row

import argparse
import glob
import os
import re
import sys

import numpy as np
from sklearn.metrics import f1_score, cohen_kappa_score

WINDOW = {"S1": (16, 34), "S2": (22, 40)}


def readDump(path):
    table = np.loadtxt(path, dtype = int, delimiter = ",", skiprows = 1)
    return table


# every dump a run wrote inside the scoring window, keyed by epoch
def loadWindow(directory, split):
    low = WINDOW[split][0]
    high = WINDOW[split][1]
    found = {}
    for path in sorted(glob.glob(os.path.join(directory, "*_e*.csv"))):
        match = re.search(r"_e(\d+)\.csv$", path)
        if match is None:
            continue
        epoch = int(match.group(1))
        if low <= epoch <= high:
            found[epoch] = path
    if len(found) == 0:
        raise SystemExit("no dumps inside the window %d-%d in %s" % (low, high, directory))
    return found


# the ablation dumps are passes of one checkpoint rather than epochs, so they need their own
# loader, and their tags order as orig first then the permutations
def loadAblation(directory):
    found = {}
    for path in sorted(glob.glob(os.path.join(directory, "*_abl*.csv"))):
        match = re.search(r"_(abl[A-Za-z0-9]+)\.csv$", path)
        if match is None:
            continue
        found[match.group(1)] = path
    if "ablOrig" not in found:
        raise SystemExit("no ablOrig dump in %s" % directory)
    return found


# predictions stacked as passes by pairs, with the pair order checked against a reference so
# two runs can never be compared on differently ordered rows
def stackPredictions(paths, reference):
    keys = sorted(paths)
    predictions = []
    head = None
    tail = None
    label = None
    for key in keys:
        table = readDump(paths[key])
        if head is None:
            head = table[:, 0]
            tail = table[:, 1]
            label = table[:, 2]
        else:
            if not np.array_equal(head, table[:, 0]):
                raise SystemExit("pair order moved between passes in one run")
            if not np.array_equal(label, table[:, 2]):
                raise SystemExit("labels moved between passes in one run")
        predictions.append(table[:, 3])
    if reference is not None:
        if not np.array_equal(head, reference[0]):
            raise SystemExit("two runs dump different pairs")
        if not np.array_equal(label, reference[2]):
            raise SystemExit("two runs dump different labels")
    return head, tail, label, np.vstack(predictions), keys


def modalPrediction(predictions):
    out = np.empty(predictions.shape[1], dtype = int)
    index = 0
    while index < predictions.shape[1]:
        column = predictions[:, index]
        values, counts = np.unique(column, return_counts = True)
        out[index] = values[counts.argmax()]
        index += 1
    return out


# the primary metric. every evaluation is scored on its own over a class set pinned to the
# truth in this stratum, then averaged, because that is what one evaluation actually produces
def perEvalFixedF1(predictions, label, mask):
    truth = label[mask]
    present = np.unique(truth)
    scores = []
    row = 0
    while row < predictions.shape[0]:
        scores.append(f1_score(truth, predictions[row][mask], average = "macro",
                               zero_division = 0, labels = present))
        row += 1
    return float(np.mean(scores)), float(np.std(scores)), len(present)


def perEvalMovingF1(predictions, label, mask):
    truth = label[mask]
    scores = []
    row = 0
    while row < predictions.shape[0]:
        scores.append(f1_score(truth, predictions[row][mask], average = "macro", zero_division = 0))
        row += 1
    return float(np.mean(scores))


def perEvalSimple(predictions, label, mask):
    truth = label[mask]
    accuracies = []
    kappas = []
    recalls = []
    present = np.unique(truth)
    row = 0
    while row < predictions.shape[0]:
        prediction = predictions[row][mask]
        accuracies.append(float((prediction == truth).mean()))
        kappas.append(float(cohen_kappa_score(truth, prediction)))
        perClass = []
        for klass in present:
            inClass = truth == klass
            perClass.append(float((prediction[inClass] == klass).mean()))
        recalls.append(float(np.mean(perClass)))
        row += 1
    out = {}
    out["accuracy"] = float(np.mean(accuracies))
    out["kappa"] = float(np.mean(kappas))
    out["macroRecall"] = float(np.mean(recalls))
    return out


# per pair, how many passes predicted an inhibition type and how many predicted an induction
# type. holding these counts lets the bootstrap reweight drugs without rescoring anything
def directionCounts(predictions, groupOfLabel, inhibitionIds, inductionIds):
    inInhibition = np.isin(predictions, inhibitionIds)
    inInduction = np.isin(predictions, inductionIds)
    out = {}
    out["cInh"] = inInhibition.sum(axis = 0).astype(float)
    out["cInd"] = inInduction.sum(axis = 0).astype(float)
    return out


# balanced inhibition against induction accuracy of the predictions, pooled over passes.
# for truly inhibition pairs it is the share of directional predictions that said inhibition,
# for truly induction pairs the share that said induction, and the two are averaged so the
# very different group sizes do not decide the number
def balancedDirection(counts, truthInhibition, truthInduction, weight):
    inhNum = float(np.dot(weight[truthInhibition], counts["cInh"][truthInhibition]))
    inhDen = inhNum + float(np.dot(weight[truthInhibition], counts["cInd"][truthInhibition]))
    indNum = float(np.dot(weight[truthInduction], counts["cInd"][truthInduction]))
    indDen = indNum + float(np.dot(weight[truthInduction], counts["cInh"][truthInduction]))
    if inhDen == 0 or indDen == 0:
        return float("nan")
    return 0.5 * (inhNum / inhDen + indNum / indDen)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run", action = "append", default = [],
                        help = "NAME=DIR, repeatable, a run's window dump directory")
    parser.add_argument("--ablation", default = "",
                        help = "a single checkpoint's ablation dump directory, used instead of --run")
    parser.add_argument("--split", required = True, choices = ["S1", "S2"])
    parser.add_argument("--contrast", action = "append", default = [],
                        help = "A:B, repeatable, the contrasts to form")
    parser.add_argument("--linked", default = "cyp_linked.npz")
    parser.add_argument("--bootstrap", type = int, default = 2000)
    parser.add_argument("--bootstrapSeed", type = int, default = 7)
    args = parser.parse_args()

    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from mechanism_classes import group_of, GROUPS

    inhibitionIds = np.array([r for r in range(86) if group_of(r) == "INHIBITION"])
    inductionIds = np.array([r for r in range(86) if group_of(r) == "INDUCTION"])

    # gather the runs, either several window directories or the passes of one ablation
    sources = {}
    if args.ablation:
        paths = loadAblation(args.ablation)
        for tag in sorted(paths):
            sources[tag] = {tag: paths[tag]}
        print("ablation mode on %s" % args.ablation)
    else:
        if len(args.run) == 0:
            raise SystemExit("give at least one --run NAME=DIR, or --ablation DIR")
        for item in args.run:
            if "=" not in item:
                raise SystemExit("--run wants NAME=DIR, got %s" % item)
            name = item.split("=", 1)[0]
            directory = item.split("=", 1)[1]
            sources[name] = loadWindow(directory, args.split)

    # every run has to be scored on the same passes or the averages are not comparable
    if not args.ablation and len(sources) > 1:
        shared = None
        for name in sources:
            keys = set(sources[name])
            shared = keys if shared is None else (shared & keys)
        if len(shared) == 0:
            raise SystemExit("the runs share no window epoch")
        for name in sources:
            sources[name] = {e: sources[name][e] for e in sorted(shared)}
        print("scoring on shared window epochs %s" % sorted(shared))
        expected = (WINDOW[args.split][1] - WINDOW[args.split][0]) // 2 + 1
        if len(shared) < expected:
            print("WARNING incomplete window, %d of %d evaluations, this is not the stated protocol"
                  % (len(shared), expected))

    names = sorted(sources)
    stacked = {}
    reference = None
    for name in names:
        parts = stackPredictions(sources[name], reference)
        if reference is None:
            reference = (parts[0], parts[1], parts[2])
        stacked[name] = parts[3]
    head = reference[0]
    tail = reference[1]
    label = reference[2]
    print("%d test pairs, %d classes present, %d passes per run"
          % (len(label), len(np.unique(label)), stacked[names[0]].shape[0]))

    allMask = np.ones(len(label), bool)
    truthInhibition = np.isin(label, inhibitionIds)
    truthInduction = np.isin(label, inductionIds)

    edges = None
    if os.path.exists(args.linked):
        linked = np.load(args.linked)["linked"]
        edges = linked[head].astype(int) + linked[tail].astype(int)
    else:
        print("no %s, the stratified direction test cannot run" % args.linked)

    print("\nper run, primary metric is per-evaluation fixed-denominator macro-F1 over the window")
    print("%-16s %10s %8s %10s %10s %9s %9s %9s"
          % ("run", "fixedF1", "sdEval", "movingF1", "macroRec", "accuracy", "kappa", "nClass"))
    for name in names:
        fixed = perEvalFixedF1(stacked[name], label, allMask)
        moving = perEvalMovingF1(stacked[name], label, allMask)
        simple = perEvalSimple(stacked[name], label, allMask)
        print("%-16s %10.4f %8.4f %10.4f %10.4f %9.4f %9.4f %9d"
              % (name, fixed[0], fixed[1], moving, simple["macroRecall"],
                 simple["accuracy"], simple["kappa"], fixed[2]))
    print("movingF1 is sklearn's default and is shown only to reproduce the logged value")

    if edges is not None:
        print("\nbalanced inhibition against induction accuracy, pooled over passes, by graph stratum")
        print("%-16s %12s %12s %12s %12s"
              % ("run", "noEdge", "oneEdge", "bothEdge", "noMinusBoth"))
        ones = np.ones(len(label))
        strataMask = {}
        strataMask["noEdge"] = edges == 0
        strataMask["oneEdge"] = edges == 1
        strataMask["bothEdge"] = edges == 2
        directionByRun = {}
        for name in names:
            counts = directionCounts(stacked[name], label, inhibitionIds, inductionIds)
            directionByRun[name] = counts
            values = {}
            for key in ("noEdge", "oneEdge", "bothEdge"):
                mask = strataMask[key]
                values[key] = balancedDirection(counts, truthInhibition & mask,
                                                truthInduction & mask, ones)
            print("%-16s %12.4f %12.4f %12.4f %12.4f"
                  % (name, values["noEdge"], values["oneEdge"], values["bothEdge"],
                     values["noEdge"] - values["bothEdge"]))
        print("counts per stratum, inhibition against induction pairs")
        for key in ("noEdge", "oneEdge", "bothEdge"):
            mask = strataMask[key]
            print("  %-10s %d / %d" % (key, int((truthInhibition & mask).sum()),
                                       int((truthInduction & mask).sum())))

        # the modal variant exists only to diagnose which definition an earlier table used,
        # the rule names the pooled one above
        print("\nsame quantity from modal predictions, for checking against older tables")
        print("%-16s %12s %12s %12s" % ("run", "noEdge", "oneEdge", "bothEdge"))
        for name in names:
            modal = modalPrediction(stacked[name])[None, :]
            counts = directionCounts(modal, label, inhibitionIds, inductionIds)
            row = []
            for key in ("noEdge", "oneEdge", "bothEdge"):
                mask = strataMask[key]
                row.append(balancedDirection(counts, truthInhibition & mask,
                                             truthInduction & mask, ones))
            print("%-16s %12.4f %12.4f %12.4f" % (name, row[0], row[1], row[2]))

    for item in args.contrast:
        if ":" not in item:
            raise SystemExit("--contrast wants A:B, got %s" % item)
        nameA = item.split(":", 1)[0]
        nameB = item.split(":", 1)[1]
        if nameA not in stacked or nameB not in stacked:
            raise SystemExit("unknown run in contrast %s" % item)
        print("\ncontrast %s minus %s" % (nameA, nameB))
        fixedA = perEvalFixedF1(stacked[nameA], label, allMask)
        fixedB = perEvalFixedF1(stacked[nameB], label, allMask)
        simpleA = perEvalSimple(stacked[nameA], label, allMask)
        simpleB = perEvalSimple(stacked[nameB], label, allMask)
        print("  fixed macro-F1 %+.4f    accuracy %+.4f    macro-recall %+.4f"
              % (fixedA[0] - fixedB[0], simpleA["accuracy"] - simpleB["accuracy"],
                 simpleA["macroRecall"] - simpleB["macroRecall"]))

        print("  fixed macro-F1 by mechanism stratum, denominator pinned per stratum")
        for group in GROUPS:
            mask = np.array([group_of(r) == group for r in label])
            if mask.sum() == 0:
                continue
            a = perEvalFixedF1(stacked[nameA], label, mask)
            b = perEvalFixedF1(stacked[nameB], label, mask)
            print("    %-14s n %6d   %+.4f" % (group, int(mask.sum()), a[0] - b[0]))

        if edges is not None:
            ones = np.ones(len(label))
            countsA = directionCounts(stacked[nameA], label, inhibitionIds, inductionIds)
            countsB = directionCounts(stacked[nameB], label, inhibitionIds, inductionIds)

            def gValue(weight):
                noA = balancedDirection(countsA, truthInhibition & (edges == 0),
                                        truthInduction & (edges == 0), weight)
                noB = balancedDirection(countsB, truthInhibition & (edges == 0),
                                        truthInduction & (edges == 0), weight)
                bothA = balancedDirection(countsA, truthInhibition & (edges == 2),
                                          truthInduction & (edges == 2), weight)
                bothB = balancedDirection(countsB, truthInhibition & (edges == 2),
                                          truthInduction & (edges == 2), weight)
                return (noA - noB) - (bothA - bothB)

            observed = gValue(ones)
            print("  G, the stratified direction test: %+.4f" % observed)

            # cluster bootstrap over drugs, because the pairs are not independent and a drug
            # appears in many of them. it covers sampling noise only and says nothing about
            # the run-to-run variation that the floor is for
            nEnt = int(max(head.max(), tail.max())) + 1
            rng = np.random.default_rng(args.bootstrapSeed)
            drawn = []
            drugs = np.unique(np.concatenate([head, tail]))
            trial = 0
            while trial < args.bootstrap:
                sample = rng.choice(drugs, size = len(drugs), replace = True)
                multiplicity = np.bincount(sample, minlength = nEnt).astype(float)
                weight = multiplicity[head] * multiplicity[tail]
                value = gValue(weight)
                if value == value:
                    drawn.append(value)
                trial += 1
            if len(drawn) > 20:
                low = float(np.percentile(drawn, 2.5))
                high = float(np.percentile(drawn, 97.5))
                print("    bootstrap 95%% interval over drugs: [%+.4f, %+.4f], %d draws"
                      % (low, high, len(drawn)))
                print("    this covers sampling noise only, not run-to-run variation")


if __name__ == "__main__":
    main()
