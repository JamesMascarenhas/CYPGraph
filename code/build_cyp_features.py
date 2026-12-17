#!/usr/bin/env python3
"""
Stage A of the CYP feature pipeline.

Trains one binary classifier per (enzyme, role) and scores all 1,710 DrugBank
drugs used by EmerGNN, producing a feature matrix aligned to EmerGNN node ids.

Two label sources, because no single source carries both roles:
  substrates  Ni et al. 2025, Scientific Data 12:1427 (Figshare download,
              6 enzymes: 1A2, 2C9, 2C19, 2D6, 2E1, 3A4). Substrate / non-substrate
              only. Inhibitors and inducers are labelled NON-substrate there.
  inhibitors  Veith et al. 2009, via Therapeutics Data Commons
              (5 enzymes: 1A2, 2C9, 2C19, 2D6, 3A4). Fetched automatically.

Outputs (in --out):
  cyp_probs.npz          probabilities aligned to node id 0..1709
  cyp_model_report.csv   held-out metrics per model
  cyp_overlap_report.csv compound overlap with the DDI test splits
  cyp_dataset_stats.csv  per-source counts for the Dataset section

Usage:
  python build_cyp_features.py --inspect \
      --substrates ~/Desktop/Interaction_Dataset --inhibitors tdc

  python build_cyp_features.py \
      --substrates ~/Desktop/Interaction_Dataset --inhibitors tdc --out ./cyp_out

CPU only. Expect 10 to 30 minutes for the full run.
"""

import argparse
import json
import os
import sys
import urllib.request
from collections import defaultdict

import numpy as np
import pandas as pd

from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit.Chem.Scaffolds import MurckoScaffold

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

RDLogger.DisableLog("rdApp.*")

FP_RADIUS = 2          # ECFP4
FP_BITS = 2048
N_TREES = 500
SEED = 1234
MIN_CLASS = 25         # skip a model with fewer than this in either class

RAW = "https://raw.githubusercontent.com/LARS-research/DDI-Bench/main"
DDIBEN_FILES = {
    "node2id.json": f"{RAW}/DDI_Ben/EmerGNN/DrugBank/data/node2id.json",
    "id2smiles.json": f"{RAW}/DDI_Ben/DDI_Ben/data/initial/drugbank/id2smiles.json",
    "S1_test_ddi.txt": f"{RAW}/DDI_Ben/EmerGNN/DrugBank/data/S1_finger_55/test_ddi.txt",
    "S1_train_ddi.txt": f"{RAW}/DDI_Ben/EmerGNN/DrugBank/data/S1_finger_55/train_ddi.txt",
    "S2_test_ddi.txt": f"{RAW}/DDI_Ben/EmerGNN/DrugBank/data/S2_finger_55/test_ddi.txt",
    "S2_train_ddi.txt": f"{RAW}/DDI_Ben/EmerGNN/DrugBank/data/S2_finger_55/train_ddi.txt",
}

# Verified against the PyTDC registry.
TDC_INHIBITION = {
    "CYP1A2": "CYP1A2_Veith",
    "CYP2C9": "CYP2C9_Veith",
    "CYP2C19": "CYP2C19_Veith",
    "CYP2D6": "CYP2D6_Veith",
    "CYP3A4": "CYP3A4_Veith",
}

# Longest first so 2C19 is not shadowed.
ENZYME_PATTERNS = ["2C19", "1A2", "2B6", "2C8", "2C9", "2D6", "2E1", "3A4", "2A6", "2J2"]

SMILES_HINTS = ["smiles", "canonical_smiles", "drug", "structure", "smile"]
LABEL_HINTS = ["y", "label", "labels", "activity", "active", "outcome", "class", "target"]
POSITIVE_WORDS = {"active", "inhibitor", "substrate", "yes", "true", "positive", "1"}
NEGATIVE_WORDS = {"inactive", "non-inhibitor", "noninhibitor", "non-substrate",
                  "nonsubstrate", "no", "false", "negative", "0"}

_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=FP_RADIUS, fpSize=FP_BITS)


# ---------------------------------------------------------------- discovery

def find_tables(root):
    """Tabular files under root, skipping precomputed-fingerprint folders."""
    out = []
    for dirpath, _, filenames in os.walk(root):
        low_dir = dirpath.lower()
        if "fingerprint" in low_dir:          # Ni ships PubChem FPs; we use ECFP
            continue
        for fn in filenames:
            if fn.startswith("."):
                continue
            low = fn.lower()
            if "fingerprint" in low or low.endswith("_pf.xlsx") or low.endswith("_pf.csv"):
                continue
            if os.path.splitext(fn)[1].lower() in (".csv", ".tsv", ".txt", ".xlsx", ".xls"):
                out.append(os.path.join(dirpath, fn))
    return sorted(out)


def enzyme_of(text):
    t = str(text).upper().replace("_", "").replace("-", "")
    for pat in ENZYME_PATTERNS:
        if pat in t:
            return "CYP" + pat
    return None


def read_table(path):
    ext = os.path.splitext(path)[1].lower()
    try:
        if ext in (".xlsx", ".xls"):
            return pd.read_excel(path)
        return pd.read_csv(path, sep="\t" if ext == ".tsv" else None, engine="python")
    except Exception as exc:
        print(f"  [skip] {path}: {exc}")
        return None


def pick_column(cols, hints):
    low = {c: str(c).strip().lower() for c in cols}
    for h in hints:                                 # exact first
        for c, lc in low.items():
            if lc == h:
                return c
    for h in hints:                                 # then substring
        for c, lc in low.items():
            if h in lc:
                return c
    return None


def coerce_labels(series):
    s = series.dropna()
    if s.empty:
        return None
    if pd.api.types.is_numeric_dtype(s):
        if set(pd.unique(s)) <= {0, 1, 0.0, 1.0}:
            return series.astype("float").round().astype("Int64")
        return None
    norm = s.astype(str).str.strip().str.lower()
    if set(pd.unique(norm)) <= (POSITIVE_WORDS | NEGATIVE_WORDS):
        return series.astype(str).str.strip().str.lower().map(
            lambda v: 1 if v in POSITIVE_WORDS else (0 if v in NEGATIVE_WORDS else np.nan)
        ).astype("Int64")
    return None


def load_folder(root, role):
    """Every tabular file under root, labelled with the given role."""
    datasets, skipped = [], []
    for path in find_tables(root):
        df = read_table(path)
        if df is None or df.empty:
            continue
        smi_col = pick_column(df.columns, SMILES_HINTS)
        if smi_col is None:
            skipped.append((path, "no SMILES column", list(df.columns)[:8]))
            continue
        lab_col, labels = None, None
        for c in df.columns:
            if c == smi_col:
                continue
            cand = coerce_labels(df[c])
            if cand is not None and cand.notna().sum() >= MIN_CLASS:
                lab_col, labels = c, cand
                break
        if lab_col is None:
            skipped.append((path, "no binary label column", list(df.columns)[:8]))
            continue

        enz = enzyme_of(os.path.relpath(path, root))
        if enz is None:
            col = pick_column(df.columns, ["enzyme", "cyp", "isoform"])
            enz = enzyme_of(df[col].iloc[0]) if col is not None else None
        if enz is None:
            skipped.append((path, "could not identify enzyme", list(df.columns)[:8]))
            continue

        mask = labels.notna()
        datasets.append({
            "enzyme": enz, "role": role,
            "smiles": df.loc[mask, smi_col].astype(str).tolist(),
            "y": labels[mask].astype(int).to_numpy(),
            "source": os.path.relpath(path, root),
            "smi_col": smi_col, "lab_col": lab_col,
        })
    return datasets, skipped


def load_tdc(cache):
    """Fetch the five Veith inhibition sets through scikit-fingerprints.

    scikit-fingerprints mirrors the TDC ADME datasets and ships proper wheels.
    PyTDC itself pins old rdkit/pandas and resolves to an unusable version on
    current Python, so it is deliberately not used here.
    """
    try:
        from skfp.datasets.tdc import adme
    except ImportError as exc:
        sys.exit("scikit-fingerprints is not installed or failed to import.\n"
                 f"  underlying error: {exc}\n"
                 "  run: pip install scikit-fingerprints")
    os.makedirs(cache, exist_ok=True)
    datasets = []
    for enz, name in TDC_INHIBITION.items():
        loader = getattr(adme, f"load_{enz.lower()}_veith")
        print(f"  fetching {name} ...", flush=True)
        df = loader(data_dir=cache, as_frame=True)
        cols = list(df.columns)
        smi_col = pick_column(cols, SMILES_HINTS)
        lab_col = pick_column(cols, LABEL_HINTS)
        if smi_col is None:
            smi_col = cols[0]            # skfp returns SMILES first
        if lab_col is None or lab_col == smi_col:
            lab_col = cols[-1]           # label last
        labels = coerce_labels(df[lab_col])
        if labels is None:
            sys.exit(f"{name}: column '{lab_col}' is not binary; columns were {cols}")
        mask = labels.notna()
        datasets.append({
            "enzyme": enz, "role": "inhibitor",
            "smiles": df.loc[mask, smi_col].astype(str).tolist(),
            "y": labels[mask].astype(int).to_numpy(),
            "source": f"TDC:{name}",
            "smi_col": smi_col, "lab_col": lab_col,
        })
    return datasets


# ---------------------------------------------------------------- chemistry

def featurize(smiles_list):
    rows, keep, mols = [], [], []
    for i, smi in enumerate(smiles_list):
        if not isinstance(smi, str) or not smi.strip():
            continue
        mol = Chem.MolFromSmiles(smi)
        if mol is None:
            continue
        rows.append(_GEN.GetFingerprintAsNumPy(mol))
        keep.append(i)
        mols.append(mol)
    if not rows:
        return np.zeros((0, FP_BITS), dtype=np.uint8), [], []
    return np.vstack(rows).astype(np.uint8), keep, mols


def scaffold_of(mol):
    try:
        return MurckoScaffold.MurckoScaffoldSmiles(mol=mol, includeChirality=False)
    except Exception:
        return ""


def inchikey_block(mol):
    try:
        return Chem.MolToInchiKey(mol).split("-")[0]
    except Exception:
        return None


def scaffold_split(mols, test_frac=0.2, seed=SEED):
    """Whole Bemis-Murcko scaffold groups; large groups to train, rare to test."""
    groups = defaultdict(list)
    for i, m in enumerate(mols):
        groups[scaffold_of(m)].append(i)
    buckets = sorted(groups.values(), key=lambda g: (-len(g), g[0]))
    target = int(round(test_frac * len(mols)))
    cap = max(2, len(mols) // 20)
    test, train = [], []
    for g in buckets:
        if len(test) + len(g) <= target and len(g) < cap:
            test.extend(g)
        else:
            train.extend(g)
    if not test:
        idx = np.random.default_rng(seed).permutation(len(mols))
        cut = max(1, target)
        test, train = list(idx[:cut]), list(idx[cut:])
    return np.array(train, dtype=int), np.array(test, dtype=int)


# ---------------------------------------------------------------- reference

def fetch_ddiben(cache):
    os.makedirs(cache, exist_ok=True)
    paths = {}
    for name, url in DDIBEN_FILES.items():
        dest = os.path.join(cache, name)
        if not os.path.exists(dest):
            print(f"  downloading {name} ...")
            urllib.request.urlretrieve(url, dest)
        paths[name] = dest
    return paths


def split_drugs(path):
    ids = set()
    with open(path) as fh:
        for line in fh:
            p = line.split()
            if len(p) >= 2:
                ids.add(int(p[0]))
                ids.add(int(p[1]))
    return ids


# ---------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--substrates", required=True,
                    help="path to the Ni et al. Interaction_Dataset folder")
    ap.add_argument("--inhibitors", default="tdc",
                    help="'tdc' to fetch the Veith sets, or a path to a folder")
    ap.add_argument("--out", default="./cyp_out")
    ap.add_argument("--inspect", action="store_true",
                    help="report what was found and train nothing")
    ap.add_argument("--exclude", default="",
                    help="drop the test drugs of these splits from CYP training "
                         "data, so their features are cold predictions. "
                         "e.g. --exclude S2, or --exclude S1,S2")
    args = ap.parse_args()

    sub_root = os.path.expanduser(args.substrates)
    out_dir = os.path.expanduser(args.out)
    os.makedirs(out_dir, exist_ok=True)
    if not os.path.isdir(sub_root):
        sys.exit(f"not a directory: {sub_root}")

    # 1. discover ----------------------------------------------------------
    print("=" * 72)
    print("1. Label sources")
    print("=" * 72)
    print(f"substrates: {sub_root}")
    datasets, skipped = load_folder(sub_root, "substrate")

    # Report the substrate side before touching the network, so a failure
    # fetching the inhibition data still leaves you with useful output.
    print(f"  found {len(datasets)} substrate files:")
    for d in datasets:
        n, pos = len(d["y"]), int(d["y"].sum())
        print(f"    {d['enzyme'] or '?':<9s} n={n:>6d} pos={pos:>6d}  "
              f"[{d['smi_col']} | {d['lab_col']}]  {d['source']}")
    if skipped:
        print(f"  skipped {len(skipped)}:")
        for path, why, cols in skipped[:20]:
            print(f"    {os.path.basename(path)}: {why}; columns: {cols}")
    print()

    if args.inhibitors.lower() == "tdc":
        print("inhibitors: Therapeutics Data Commons (Veith et al. 2009)")
        datasets += load_tdc(os.path.join(out_dir, "tdc_cache"))
    else:
        inh_root = os.path.expanduser(args.inhibitors)
        print(f"inhibitors: {inh_root}")
        if not os.path.isdir(inh_root):
            sys.exit(f"not a directory: {inh_root}")
        d2, s2 = load_folder(inh_root, "inhibitor")
        datasets += d2
        skipped += s2

    # Merge files that describe the same (enzyme, role), e.g. Ni's
    # pre-split train/test CSVs.
    merged = {}
    for d in datasets:
        k = (d["enzyme"], d["role"])
        if k in merged:
            merged[k]["smiles"] += d["smiles"]
            merged[k]["y"] = np.concatenate([merged[k]["y"], d["y"]])
            merged[k]["source"] += " + " + d["source"]
        else:
            merged[k] = d
    datasets = [merged[k] for k in sorted(merged)]

    print(f"\n{len(datasets)} (enzyme, role) datasets after merging duplicate files:\n")
    stats = []
    for d in datasets:
        n, pos = len(d["y"]), int(d["y"].sum())
        print(f"  {d['enzyme']:<9s} {d['role']:<11s} n={n:>6d} pos={pos:>6d} "
              f"({pos/n:>6.1%})  [{d['smi_col']} | {d['lab_col']}]")
        print(f"            {d['source']}")
        stats.append({"enzyme": d["enzyme"], "role": d["role"], "n": n,
                      "n_positive": pos, "positive_rate": round(pos / n, 4),
                      "source": d["source"]})
    pd.DataFrame(stats).to_csv(os.path.join(out_dir, "cyp_dataset_stats.csv"), index=False)

    if skipped:
        print(f"\nskipped {len(skipped)} files:")
        for path, why, cols in skipped[:20]:
            print(f"  {os.path.basename(path)}: {why}; columns: {cols}")

    have = {(d["enzyme"], d["role"]) for d in datasets}
    pairable = sorted({e for e, r in have if r == "substrate"} &
                      {e for e, r in have if r == "inhibitor"})
    sub_only = sorted({e for e, r in have if r == "substrate"} - set(pairable))
    inh_only = sorted({e for e, r in have if r == "inhibitor"} - set(pairable))
    print(f"\nenzymes with BOTH roles (usable for the pair feature): {pairable}")
    if sub_only:
        print(f"substrate only (no pair feature possible): {sub_only}")
    if inh_only:
        print(f"inhibitor only (no pair feature possible): {inh_only}")

    if args.inspect:
        print(f"\n--inspect set, stopping. Stats written to "
              f"{os.path.join(out_dir, 'cyp_dataset_stats.csv')}")
        return
    if not pairable:
        sys.exit("\nNo enzyme has both roles. The pair feature cannot be built.")

    # 2. DrugBank reference ------------------------------------------------
    print("\n" + "=" * 72)
    print("2. The 1,710 DrugBank drugs EmerGNN uses")
    print("=" * 72)
    paths = fetch_ddiben(os.path.join(out_dir, "ddiben_cache"))
    node2id = json.load(open(paths["node2id.json"]))
    id2smiles = json.load(open(paths["id2smiles.json"]))
    n_drug = len(node2id)
    id2db = {v: k for k, v in node2id.items()}
    dbids = [id2db.get(i, "") for i in range(n_drug)]
    db_smiles = [id2smiles.get(str(i), "") for i in range(n_drug)]
    Xdb, db_keep, db_mols = featurize(db_smiles)
    print(f"{n_drug} drugs, {len(db_keep)} parsed into fingerprints")

    db_keys = {}
    for pos, idx in enumerate(db_keep):
        k = inchikey_block(db_mols[pos])
        if k:
            db_keys.setdefault(k, []).append(idx)

    # Optional: exclude held-out DDI test drugs from CYP predictor training,
    # so that every test-drug feature is a genuine cold structural prediction.
    paths_split = {"S1": paths["S1_test_ddi.txt"], "S2": paths["S2_test_ddi.txt"]}
    excl_keys, excl_note = set(), "none"
    want = [s.strip().upper() for s in args.exclude.split(",") if s.strip()]
    if want:
        excl_ids = set()
        for s in want:
            if s not in paths_split:
                sys.exit(f"--exclude: unknown split '{s}', expected S1 and/or S2")
            excl_ids |= split_drugs(paths_split[s])
        idx_to_key = {}
        for pos, idx in enumerate(db_keep):
            k = inchikey_block(db_mols[pos])
            if k:
                idx_to_key[idx] = k
        excl_keys = {idx_to_key[i] for i in excl_ids if i in idx_to_key}
        excl_note = "+".join(want)
        print(f"excluding test drugs of {excl_note}: {len(excl_ids)} drugs, "
              f"{len(excl_keys)} distinct InChIKey blocks")

    # 3. train -------------------------------------------------------------
    print("\n" + "=" * 72)
    print("3. Per-enzyme models")
    print("=" * 72)
    report, prob_cols, prob_data, train_keys = [], [], [], {}

    for d in datasets:
        tag = f"{d['enzyme']}/{d['role']}"
        X, keep, mols = featurize(d["smiles"])
        y = d["y"][keep]

        n_removed = 0
        if excl_keys:
            mask = np.array([inchikey_block(m) not in excl_keys for m in mols])
            n_removed = int((~mask).sum())
            X, y = X[mask], y[mask]
            mols = [m for m, ok in zip(mols, mask) if ok]

        pos, neg = int(y.sum()), len(y) - int(y.sum())
        if pos < MIN_CLASS or neg < MIN_CLASS:
            print(f"  [skip] {tag}: {pos} pos / {neg} neg, too few")
            continue

        tr, te = scaffold_split(mols)
        clf = RandomForestClassifier(n_estimators=N_TREES, n_jobs=-1,
                                     random_state=SEED, min_samples_leaf=2,
                                     class_weight="balanced_subsample")
        auc = pr = float("nan")
        if len(np.unique(y[te])) == 2:
            clf.fit(X[tr], y[tr])
            p = clf.predict_proba(X[te])[:, 1]
            auc = roc_auc_score(y[te], p)
            pr = average_precision_score(y[te], p)

        clf.fit(X, y)                                  # refit on everything
        probs = np.full(n_drug, np.nan, dtype=np.float32)
        probs[np.array(db_keep, dtype=int)] = clf.predict_proba(Xdb)[:, 1]

        prob_cols.append(f"{d['enzyme']}|{d['role']}")
        prob_data.append(probs)
        train_keys[tag] = {inchikey_block(m) for m in mols} - {None}
        report.append({
            "enzyme": d["enzyme"], "role": d["role"], "n_total": len(y),
            "n_pos": pos, "pos_rate": round(float(y.mean()), 4),
            "n_excluded": n_removed, "excluded_splits": excl_note,
            "n_train": len(tr), "n_test": len(te),
            "scaffold_roc_auc": round(float(auc), 4),
            "scaffold_pr_auc": round(float(pr), 4), "source": d["source"],
        })
        drop = f"  (-{n_removed} excluded)" if n_removed else ""
        print(f"  {tag:<22s} n={len(y):>6d} pos={pos:>5d}  "
              f"scaffold ROC-AUC={auc:.3f}  PR-AUC={pr:.3f}{drop}")

    if not prob_data:
        sys.exit("No model met the minimum class counts.")

    # 4. overlap -----------------------------------------------------------
    print("\n" + "=" * 72)
    print("4. Overlap with the DDI test splits (InChIKey first block)")
    print("=" * 72)
    s1_test, s1_train = split_drugs(paths["S1_test_ddi.txt"]), split_drugs(paths["S1_train_ddi.txt"])
    s2_test, s2_train = split_drugs(paths["S2_test_ddi.txt"]), split_drugs(paths["S2_train_ddi.txt"])
    s1_new, s2_new = s1_test - s1_train, s2_test - s2_train

    overlap = []
    for tag, keys in train_keys.items():
        hits = set()
        for k in keys:
            hits.update(db_keys.get(k, []))
        overlap.append({"model": tag, "drugbank_matched": len(hits),
                        "S1_test": len(hits & s1_test), "S1_unseen": len(hits & s1_new),
                        "S2_test": len(hits & s2_test), "S2_unseen": len(hits & s2_new)})
        print(f"  {tag:<22s} {len(hits):>4d} DrugBank drugs;  "
              f"S1 unseen {len(hits & s1_new):>3d}/{len(s1_new)}, "
              f"S2 unseen {len(hits & s2_new):>3d}/{len(s2_new)}")
    print(f"\n  S1 test: {len(s1_test)} drugs, {len(s1_new)} unseen in training")
    print(f"  S2 test: {len(s2_test)} drugs, {len(s2_new)} unseen in training")
    print("\n  An overlap is not label leakage into the DDI task, but it does mean"
          "\n  that drug's CYP feature came from a measured assay rather than a cold"
          "\n  prediction. Report these counts.")

    # 5. write -------------------------------------------------------------
    P = np.stack(prob_data, axis=1)
    np.savez_compressed(os.path.join(out_dir, "cyp_probs.npz"),
                        probs=P, columns=np.array(prob_cols),
                        drugbank_ids=np.array(dbids),
                        node_ids=np.arange(n_drug),
                        pairable_enzymes=np.array(pairable))
    pd.DataFrame(report).to_csv(os.path.join(out_dir, "cyp_model_report.csv"), index=False)
    pd.DataFrame(overlap).to_csv(os.path.join(out_dir, "cyp_overlap_report.csv"), index=False)

    missing = int(np.isnan(P).any(axis=1).sum())
    print("\n" + "=" * 72)
    print(f"cyp_probs.npz          {P.shape}  ({missing} drugs NaN, no fingerprint)")
    print(f"columns                {prob_cols}")
    print(f"cyp_model_report.csv   {len(report)} models")
    print(f"cyp_overlap_report.csv {len(overlap)} rows")
    print(f"cyp_dataset_stats.csv  {len(stats)} sources")
    print("=" * 72)


if __name__ == "__main__":
    main()
