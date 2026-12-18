# Replication package

Injecting structure-predicted cytochrome P450 (CYP) features into EmerGNN for
drug-drug interaction prediction under distribution shift, on the DDI-Ben
DrugBank splits at gamma-zero 0.55.

Most of the report reproduces from this package alone, on a laptop, with no GPU
and no retraining, because the per-pair prediction dumps in `predictions/` carry
the head, tail, true label and predicted label for every test pair of every run.
Four of the reported results additionally need the DDI-Ben data itself, which we
do not redistribute but which is one clone away, and those are the checkpoint
readout, the feature-only table, the mechanism permutation table and the count
of drugs carrying a CYP edge, each of which reads the split files directly. The
stored output of each is in `results/` or `classifier_reports/` either way.

## Requirements

Python 3.10 or later with `numpy` and `scikit-learn`, plus `torch` for the
checkpoint readout only. No GPU. Each command below finishes in seconds to a few
minutes. Run them from the repository root.

## Reproducing each table

| Report content | Command | Needs |
|---|---|---|
| Dataset statistics, per-enzyme counts and classifier AUCs | read `classifier_reports/cyp_dataset_stats.csv` and `cyp_model_report.csv` | nothing |
| Overlap before and after excluding held-out drugs | read `classifier_reports/cyp_overlap_report.csv` | nothing |
| S2 condition table, all nine conditions plus variants and the positive control | see "S2 table" below | nothing |
| S1 run table, the stratified figure, and the decision rule | see "S1 tables" below | nothing |
| Test-time ablation, costs and within-checkpoint G | see "Ablation" below | nothing |
| Checkpoint readout | see "Readout" below | a DDI-Ben clone, for the split's test file |
| Feature-only table | `python3 code/analysis/feature_only_test.py --data <DDI-Ben>/DDI_Ben/EmerGNN/DrugBank/data` | a DDI-Ben clone |
| Mechanism permutation table | `python3 code/analysis/mechanism_permutation.py --project <path>` | a DDI-Ben clone; stored at `results/mechanism_permutation_10000.txt` |
| Dilution construction | read `results/dilute_poscontrol_log.txt` | nothing |
| CYP gene nodes, and how many held-out drugs carry a CYP edge | `python3 code/analysis/kg_redundancy.py --data <DDI-Ben>/DDI_Ben/EmerGNN/DrugBank/data` | a DDI-Ben clone |

### S2 table

The nine S2 condition runs predate the per-pair dump instrumentation, so their
numbers come from the run logs. `code/parse_logs.py` extracts the evaluation
lines, splitting on carriage returns as well as newlines because the progress bar
leaves evaluation lines after one, and reports the mean over the scoring window,
which is epochs 22 to 40 on S2 and 16 to 34 on S1.

```
python3 code/parse_logs.py --split S2 \
  logs/s2_baseline_40ep.log logs/s2_base_s1.log logs/s2_base_s2.log \
  logs/s2_cyp_s1234.log logs/s2_cyp_s1.log logs/s2_cyp_s2.log \
  logs/s2_shuf_s1234.log logs/s2_shuf_s1.log logs/s2_shuf_s2.log
```

Averaging the three seeds of each condition gives 0.0449 for the baseline, 0.0489
for the target and 0.0488 for the shuffled control. Substitute `s2_B_*`, `s2_C_*`,
`s2_D_*` and `s2_E_*` for the four injection variants and `s2_base_t4_*` for the
device-matched baseline. For the positive control use the recovered logs, not the
originals, for the reason given under Provenance:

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

This gives the per-run metrics on both denominators, the balanced
inhibition-against-induction accuracy by graph stratum, the pre-registered
contrasts, G, and the drug-level bootstrap interval around G. Stored output is at
`results/pair_level_s1_final.txt`. For the S2 variant B and positive-control
contrasts, substitute `--split S2` and the `s2_B_*`, `s2_base_t4_*` and `s2_pos_*`
folders; stored output is at `results/pair_level_s2_variantB.txt`.

### Ablation

```
python3 code/analysis/pair_level.py --split S1 \
  --ablation predictions/ablation/s1_cyp_s2345_latest \
  --contrast ablOrig:ablPerm0 \
  --linked code/analysis/cyp_linked.npz --bootstrap 2000
```

Repeat for `s1_cyp_s1234_latest` and `s1_shuf_s2345_latest`. The metric costs and
flip counts are also stored at `results/ablation_*.txt`. Note that
`--contrast ablOrig:ablPerm0` compares against one permutation only, while the
reported cost and the reported within-checkpoint G are against the mean of all
three, which the stored summaries give. To re-run the ablation itself rather than
recompute from its dumps, use `code/ablate_cyp.py` with the checkpoints in
`checkpoints/`, which needs a GPU and a patched DDI-Ben clone.

### Readout

```
python3 code/analysis/weight_readout.py \
  --checkpoint checkpoints/<name>.pt \
  --cyp features/cyp_probs.npz \
  --test <DDI-Ben>/DDI_Ben/EmerGNN/DrugBank/data/S1_finger_55/test_ddi.txt
```

Add `--shuffle` for the shuffled-control checkpoint, since that run saw the
feature under a permutation and the readout has to match what it saw. Exact
filenames are in `checkpoints/MANIFEST.txt`.

## What is included

- `code/` the patch that is the entire model modification, the feature builder,
  the log parser, and the analysis scripts
- `features/` the injected feature matrices, being the real CYP matrix, the
  fitted positive control and the two dilutions
- `classifier_reports/` per-enzyme dataset statistics, model AUCs and the overlap
  audit, which are the numbers quoted in the Dataset section
- `predictions/` per-pair test predictions for every run, one folder per run,
  plus the ablation passes under `predictions/ablation/`
- `checkpoints/` the trained models the reported analyses actually load, which
  are the five in the readout table plus the matched shuffled control used by the
  ablation
- `logs/` run logs with progress-bar lines stripped and every evaluation line
  preserved
- `results/` stored outputs of the analysis scripts

## Not included, and why

**The remaining training checkpoints.** Around fifty files at roughly 9 MB each.
No reported table needs them, because every condition's predictions are already
here as dumps, so loading a model would reproduce predictions we have already
shipped. The six that reported analyses do load are included. The rest are
available on request.

**DDI-Ben's splits and knowledge graph.** Not ours to redistribute, and available
from the DDI-Ben repository. Needed for the feature-only table, the mechanism
permutation table and the readout's test file, and for any retraining. Not needed
for any table that depends only on test-set predictions, because the dumps carry
the pair identities and labels directly.

**CYP source data.** The substrate sets come from the curated CYP450 interaction
dataset and the inhibition sets from Veith et al. through Therapeutics Data
Commons. Both are public, and `code/build_cyp_features.py` fetches the inhibition
sets directly. The substitutes here are the finished feature matrices in
`features/`, which make rebuilding unnecessary, and `classifier_reports/`, which
makes the per-enzyme numbers checkable without it.

## Provenance notes

Two positive-control logs are named `*_recovered.log` because the originals were
truncated when their cell was re-run, since `tee` truncates on startup. They were
rebuilt from console output and their window means were verified against the
prediction dumps. The truncated originals are kept rather than deleted, so point
the parser at the recovered files.

Superseded scripts are deliberately absent, because running them would produce
numbers that contradict the report. Earlier versions of `pair_level.py` scored
modal predictions across the window and used a split-half noise floor, both of
which the reporting protocol replaced, and an earlier rank-bound analysis was
retracted. The mechanism test also went through two earlier generations, a single
shuffle and then a 500-permutation single-ordering null, both replaced by
`mechanism_permutation.py` at 10,000 permutations with the both-orderings
statistic, and neither is shipped.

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
