#!/usr/bin/env python3

# the feature can only help where it adds something emergnn's graph does not already carry,
# so this asks how much of the cyp information is in the graph already
#
# three things to establish. first is that the six cyp genes are really in the hetionet graph
# and that compounds connect to them, checked by entrez id and cross-checked by connectivity
# rank, since if the ids are right then cyp3a4 should sit in the extreme upper tail because it
# metabolises roughly half of all drugs. second is how many held-out test drugs already have
# an edge to a cyp gene, which are the drugs the injected feature is partly redundant for.
# third is the degree of held-out drugs against training drugs, which is the concrete version
# of the sparse subgraph claim the project rests on

import argparse
import collections
import json
import os
import sys
import numpy as np

# set from the command line so the script runs off the machine it was written on
DATA = ""
CYP = {"CYP1A2": 1544, "CYP2C19": 1557, "CYP2C9": 1559,
       "CYP2D6": 1565, "CYP2E1": 1571, "CYP3A4": 1576}
NDRUG = 1710


def main():
    entities = json.load(open(f"{DATA}/entity_drug.json"))
    relations = json.load(open(f"{DATA}/relation2id.json"))

    cypIds = {}
    for name in CYP:
        cypIds[name] = entities[f"Gene::{CYP[name]}"]
    cypSet = set(cypIds.values())

    geneIds = set()
    for key in entities:
        if key.startswith("Gene::"):
            geneIds.add(entities[key])

    degree = np.zeros(entities and max(entities.values()) + 1, dtype = np.int64)
    drugDegree = np.zeros(NDRUG, dtype = np.int64)
    geneCompoundDegree = collections.Counter()
    cypEdges = collections.defaultdict(lambda: collections.Counter())
    drugCyp = collections.defaultdict(set)

    with open(f"{DATA}/KG.txt") as handle:
        for line in handle:
            fields = line.split()
            if len(fields) < 3:
                continue
            head = int(fields[0])
            tail = int(fields[1])
            relation = int(fields[2])
            degree[head] += 1
            degree[tail] += 1
            if head < NDRUG:
                drugDegree[head] += 1
            if tail < NDRUG:
                drugDegree[tail] += 1
            # the compound--gene edges, taken in both orderings since either end may be the drug
            for ordering in ((head, tail), (tail, head)):
                compound = ordering[0]
                gene = ordering[1]
                if compound < NDRUG and gene in geneIds:
                    geneCompoundDegree[gene] += 1
                    if gene in cypSet:
                        cypEdges[gene][relation] += 1
                        drugCyp[compound].add(gene)

    print("=" * 74)
    print("1. CYP gene nodes and their compound connectivity")
    print("=" * 74)
    ranked = []
    for entry in geneCompoundDegree.most_common():
        ranked.append(entry[0])
    print(f"{len(geneIds)} gene nodes, {len(ranked)} with at least one compound edge")
    print(f"\n{'gene':<9}{'node id':>9}{'cmpd edges':>12}{'rank':>8}{'  relations'}")
    for name in sorted(cypIds):
        nodeId = cypIds[name]
        edges = geneCompoundDegree.get(nodeId, 0)
        rank = ranked.index(nodeId) + 1 if nodeId in ranked else -1
        parts = []
        for entry in cypEdges[nodeId].most_common():
            parts.append(f"{relations.get(str(entry[0]), entry[0])}:{entry[1]}")
        print(f"{name:<9}{nodeId:>9}{edges:>12}{rank:>8}  {', '.join(parts)}")

    def drugsOf(split, part):
        found = set()
        with open(f"{DATA}/{split}/{part}_ddi.txt") as handle:
            for line in handle:
                fields = line.split()
                if len(fields) >= 2:
                    found.add(int(fields[0]))
                    found.add(int(fields[1]))
        return found

    print()
    print("=" * 74)
    print("2. Do held-out drugs already have CYP edges?")
    print("=" * 74)
    for split in ("S1_finger_55", "S2_finger_55"):
        train = drugsOf(split, "train")
        test = drugsOf(split, "test")
        unseen = sorted(test - train)
        withCyp = [d for d in unseen if drugCyp.get(d)]
        nEdges = sum(len(drugCyp.get(d, ())) for d in unseen)
        print(f"\n{split}: {len(unseen)} unseen test drugs")
        print(f"  with at least one CYP gene edge: {len(withCyp)} "
              f"({len(withCyp)/len(unseen):.1%})")
        print(f"  total drug--CYP gene links among them: {nEdges}")
        trainWith = [d for d in sorted(train) if drugCyp.get(d)]
        print(f"  training drugs with a CYP edge: {len(trainWith)}/{len(train)} "
              f"({len(trainWith)/len(train):.1%})")

    print()
    print("=" * 74)
    print("3. Knowledge-graph degree, held-out vs training drugs")
    print("=" * 74)
    for split in ("S1_finger_55", "S2_finger_55"):
        train = drugsOf(split, "train")
        test = drugsOf(split, "test")
        unseen = sorted(test - train)
        trainDegree = drugDegree[sorted(train)]
        unseenDegree = drugDegree[unseen]
        print(f"\n{split}")
        print(f"  {'set':<22s}{'n':>6}{'median':>9}{'mean':>9}{'zero-degree':>13}")
        for row in (("training drugs", trainDegree), ("unseen test drugs", unseenDegree)):
            label = row[0]
            values = row[1]
            print(f"  {label:<22s}{len(values):>6}{np.median(values):>9.1f}"
                  f"{values.mean():>9.1f}{int((values == 0).sum()):>13}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description = "is the CYP information already in EmerGNN's knowledge graph")
    parser.add_argument("--data", required = True,
                        help = "path to DDI-Bench/DDI_Ben/EmerGNN/DrugBank/data from a "
                               "DDI-Ben clone, which holds KG.txt and the split folders")
    args = parser.parse_args()
    if not os.path.isdir(args.data):
        raise SystemExit("split directory not found: %s" % args.data)
    DATA = args.data
    main()
