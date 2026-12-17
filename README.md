# Replication package

Injecting structure-predicted cytochrome P450 (CYP) features into EmerGNN for
drug-drug interaction prediction under distribution shift, on the DDI-Ben
DrugBank splits at gamma-zero 0.55.

Every number in the report except one table can be recomputed from the material
here, on a laptop, with no GPU and no retraining. The per-pair prediction dumps
in `predictions/` are the processed dataset that makes this possible.

## Requirements

Python 3.10 or later with `numpy` and `scikit-learn`. Nothing else, and no GPU.
Each command below finishes in seconds to a few minutes. Run them from the
repository root.

## Reproducing each table

| Report content | Command | Check |
|---|---|---|
| Dataset statistics, per-enzyme counts and classifier AUCs | read `classifier_reports/cyp_dataset_stats.csv` and `cyp_model_report.csv` directly | the `n`, `n_positive` and `scaffold_roc_auc` columns are the quoted values |
| Overlap before and after excluding held-out drugs | read `classifier_reports/cyp_overlap_report.csv` | `S2_unseen` is 0 for all eleven models |
| S2 condition table, all nine conditions plus variants and the positive control | see "S2 table" below | baseline 0.0449, +CYP 0.0489, shuffled 0.0488 |
| S1 run table, stratified direction table, and the decision rule | see "S1 tables" below | +CYP 1234 fixed macro-F1 0.3308, G +0.0398 |
| Test-time ablation | see "Ablation" below | +CYP 2345 cost +0.0131 against a range of 0.0049 |
| Mechanism permutation table | `python3 code/analysis/mechanism_permutation.py` | output already stored at `results/mechanism_permutation_10000.txt` |
| Dilution construction | output already stored at `results/dilute_poscontrol_log.txt` | the two target standalone scores |
| Checkpoint readout | `code/analysis/weight_readout.py` | **not reproducible here**, needs the trained checkpoints, see Not included |

### S2 table

The nine S2 condition runs predate the per-pair dump instrumentation, so their
numbers come from the run logs. `code/parse_logs.py` extracts the evaluation
lines and reports the mean over the scoring window, which is epochs 22 to 40 on
S2 and 16 to 34 on S1.

```
python3 code/parse_logs.py --split S2 \
  logs/s2_baseline_40ep.log logs/s2_base_s1.log logs/s2_base_s2.log \
  logs/s2_cyp_s1234.log logs/s2_cyp_s1.log logs/s2_cyp_s2.log \
  logs/s2_shuf_s1234.log logs/s2_shuf_s1.log logs/s2_shuf_s2.log
```

Averaging the three seeds of each condition gives 0.0449 for the baseline,
0.0489 for the target and 0.0488 for the shuffled control. Substitute
`s2_B_*`, `s2_C_*`, `s2_D_*` and `s2_E_*` for the four injection variants, and
`s2_base_t4_s1234.log` for the device-matched baseline.

For the positive control use the recovered logs, not the originals:

```
python3 code/parse_logs.py --split S2 \
  logs/s2_pos_s1234_recovered.log logs/s2_pos_s1_recovered.log
```

### S1 tables

```
python3 code/analysis/pair_level.py --split S1 \
  --run cyp1234=predictions/s1_cyp_s1234 \
  --run shuf1234=predictions/s1_shuf_s1234 \
  --run cyp2345=predictions/s1_cyp_s2345 \
  --run shuf2345=predictions/s1_shuf_s2345 \
  --run base2345=predictions/s1_base_s2345 \
  --contrast cyp1234:shuf1234 --contrast cyp2345:shuf2345 \
  --contrast shuf2345:base2345 \
  --linked code/analysis/cyp_linked.npz --bootstrap 2000
```

This produces the per-run metrics on both denominators, the balanced
inhibition-against-induction accuracy by graph stratum, the pre-registered
contrasts, G, and the drug-level bootstrap interval around G. Stored output is
at `results/pair_level_s1_final.txt`.

### Ablation

```
python3 code/analysis/pair_level.py --split S1 \
  --ablation predictions/ablation/s1_cyp_s2345_latest \
  --contrast ablOrig:ablPerm0 \
  --linked code/analysis/cyp_linked.npz --bootstrap 2000
```

Repeat for `s1_cyp_s1234_latest` and `s1_shuf_s2345_latest`. The metric costs
and flip counts are also stored at `results/ablation_*.txt`. Note that
`--contrast ablOrig:ablPerm0` compares against one permutation only; the
reported cost is against the mean of all three, which the stored summaries give.

## What is included

- `code/` the patch that is the entire model modification, the feature builder,
  the log parser, and the analysis scripts
- `features/` the injected feature matrices, including the real CYP matrix, the
  fitted positive control and the two dilutions
- `classifier_reports/` per-enzyme dataset statistics, model AUCs and the
  overlap audit
- `predictions/` per-pair test predictions for every run, one folder per run,
  each row giving head, tail, true label and predicted label
- `logs/` run logs with progress-bar lines stripped and every evaluation line
  preserved
- `results/` stored outputs of the analysis scripts

## Not included, and why

**Trained checkpoints.** About 9 MB each across more than twenty runs. Only the
checkpoint readout table needs them, since it reads head weights out of the
trained model. Available on request. Everything else, the ablation included,
recomputes from `predictions/`.

**DDI-Ben splits and the knowledge graph.** Not ours to redistribute. Available
from the DDI-Ben repository. Needed only to regenerate the features from source
or to rerun training, not to reproduce any table above. The `feature_only_test.py`
script also needs the training pair lists from it.

**CYP source data.** The substrate sets come from the curated CYP450 interaction
dataset and the inhibition sets from Veith et al. through Therapeutics Data
Commons. Both are public and `code/build_cyp_features.py` fetches the inhibition
sets directly. `classifier_reports/` provides the processed per-enzyme summary.

## Provenance notes

Two positive-control logs are named `*_recovered.log` because the originals were
truncated when their cell was re-run, since `tee` truncates on startup. They were
rebuilt from console output and their window means were verified against the
prediction dumps. The truncated originals are kept rather than deleted.

Superseded scripts are deliberately absent. Earlier versions of `pair_level.py`
scored modal predictions across the window and used a split-half noise floor,
both of which the reporting protocol replaced, and an earlier rank-bound analysis
was retracted. Running them would produce numbers that contradict the report.

The loose files that sat directly in the prediction output folder are excluded,
because that location mixed a failed run with a later variant and the rows could
not be attributed to a condition. Every folder in `predictions/` is attributable
to exactly one run.

## Regenerating from scratch

Requires a GPU and roughly 22 hours per S1 run.

```
git clone https://github.com/LARS-research/DDI-Bench.git
cd DDI-Bench/DDI_Ben/EmerGNN/DrugBank
python3 /path/to/code/patch_emergnn_cyp_v2.py --repo .
python3 evaluate.py --dataset=S1_finger_55 --n_epoch=40 --epoch_per_test=2 \
  --seed=1234 --gpu=0 --cyp=/path/to/features/cyp_probs.npz \
  --dump_pred=/path/to/predictions/s1_cyp_s1234
```

Add `--cyp_shuffle` for the shuffled control, drop `--cyp` for the baseline, and
see the patch script's header for the four injection variants.
