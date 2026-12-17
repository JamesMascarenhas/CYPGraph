#!/usr/bin/env python3
"""
Is the CYP information already in EmerGNN's knowledge graph?

The feature can only help if it adds something the graph does not already
carry. Three things to establish:

  1. The six CYP genes are in the Hetionet graph, and compounds connect to
     them. Confirmed by Entrez id, and cross-checked by connectivity rank:
     if the ids are right, CYP3A4 should sit in the extreme upper tail of
     compound connectivity because it metabolises roughly half of all drugs.
  2. How many held-out test drugs have any edge to a CYP gene. Those are the
     drugs for which the graph already knows something, and for which the
     injected feature is partly redundant.
  3. Overall degree of held-out drugs against training drugs, which is the
     concrete version of the "sparse subgraph" claim the project rests on.
"""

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
N_DRUG = 1710


def main():
    ed = json.load(open(f"{DATA}/entity_drug.json"))
    rel = json.load(open(f"{DATA}/relation2id.json"))
    cyp_ids = {name: ed[f"Gene::{g}"] for name, g in CYP.items()}
    cyp_set = set(cyp_ids.values())
    gene_ids = {v for k, v in ed.items() if k.startswith("Gene::")}

    deg = np.zeros(ed and max(ed.values()) + 1, dtype=np.int64)
    drug_deg = np.zeros(N_DRUG, dtype=np.int64)
    gene_compound_deg = collections.Counter()
    cyp_edges = collections.defaultdict(lambda: collections.Counter())
    drug_cyp = collections.defaultdict(set)

    with open(f"{DATA}/KG.txt") as fh:
        for line in fh:
            a = line.split()
            if len(a) < 3:
                continue
            h, t, r = int(a[0]), int(a[1]), int(a[2])
            deg[h] += 1
            deg[t] += 1
            if h < N_DRUG:
                drug_deg[h] += 1
            if t < N_DRUG:
                drug_deg[t] += 1
            # compound--gene edges
            for c, g in ((h, t), (t, h)):
                if c < N_DRUG and g in gene_ids:
                    gene_compound_deg[g] += 1
                    if g in cyp_set:
                        cyp_edges[g][r] += 1
                        drug_cyp[c].add(g)

    print("=" * 74)
    print("1. CYP gene nodes and their compound connectivity")
    print("=" * 74)
    ranked = [g for g, _ in gene_compound_deg.most_common()]
    print(f"{len(gene_ids)} gene nodes, {len(ranked)} with at least one compound edge")
    print(f"\n{'gene':<9}{'node id':>9}{'cmpd edges':>12}{'rank':>8}{'  relations'}")
    for name, nid in sorted(cyp_ids.items()):
        n = gene_compound_deg.get(nid, 0)
        rk = ranked.index(nid) + 1 if nid in ranked else -1
        rels = ", ".join(f"{rel.get(str(r), r)}:{c}"
                         for r, c in cyp_edges[nid].most_common())
        print(f"{name:<9}{nid:>9}{n:>12}{rk:>8}  {rels}")

    def drugs_of(split, part):
        s = set()
        with open(f"{DATA}/{split}/{part}_ddi.txt") as fh:
            for line in fh:
                a = line.split()
                if len(a) >= 2:
                    s.add(int(a[0])); s.add(int(a[1]))
        return s

    print()
    print("=" * 74)
    print("2. Do held-out drugs already have CYP edges?")
    print("=" * 74)
    for split in ("S1_finger_55", "S2_finger_55"):
        tr = drugs_of(split, "train")
        te = drugs_of(split, "test")
        unseen = sorted(te - tr)
        with_cyp = [d for d in unseen if drug_cyp.get(d)]
        n_edges = sum(len(drug_cyp.get(d, ())) for d in unseen)
        print(f"\n{split}: {len(unseen)} unseen test drugs")
        print(f"  with at least one CYP gene edge: {len(with_cyp)} "
              f"({len(with_cyp)/len(unseen):.1%})")
        print(f"  total drug--CYP gene links among them: {n_edges}")
        tr_with = [d for d in sorted(tr) if drug_cyp.get(d)]
        print(f"  training drugs with a CYP edge: {len(tr_with)}/{len(tr)} "
              f"({len(tr_with)/len(tr):.1%})")

    print()
    print("=" * 74)
    print("3. Knowledge-graph degree, held-out vs training drugs")
    print("=" * 74)
    for split in ("S1_finger_55", "S2_finger_55"):
        tr = drugs_of(split, "train")
        te = drugs_of(split, "test")
        unseen = sorted(te - tr)
        dt = drug_deg[sorted(tr)]
        du = drug_deg[unseen]
        print(f"\n{split}")
        print(f"  {'set':<22s}{'n':>6}{'median':>9}{'mean':>9}{'zero-degree':>13}")
        for lbl, arr in (("training drugs", dt), ("unseen test drugs", du)):
            print(f"  {lbl:<22s}{len(arr):>6}{np.median(arr):>9.1f}"
                  f"{arr.mean():>9.1f}{int((arr==0).sum()):>13}")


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
