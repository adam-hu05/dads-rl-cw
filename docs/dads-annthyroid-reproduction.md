# DADS Annthyroid reproduction (setting 1.1)

## Scope and paper target

This reproduces the single-anomaly-class Annthyroid condition in setting 1.1 of Chen et al. (AAMAS 2024): labelled anomaly fraction 0.1, contamination ratio 0.1, normal-to-labelled-anomaly ratio 0, and seeds 1, 20, 42, 50, 99, 101, 135, 145, 165, 200. The paper reports Annthyroid AUC-PR of **0.839 ± 0.026** in Table 1, averaged over ten seeds. The main paper says datasets are split stratified into 60/20/20 train/validation/test partitions; this repository implements that split in `semi_supervised_ad_sampling`.

The coursework brief is an assessment document: its reproduction and reporting requirements inform the documentation, but its later fraud-detection project scope is not part of this experiment.

## Paper/repository differences

The original `config/dads` files are unchanged. This reproduction uses `config/dads_reproduction` and has these paper-aligned values:

- Appendix score threshold `THscore=0.1` (repository default: 0.7).
- Appendix learning warmup 20,000 steps (repository default: 5,000).
- Appendix one update per step (repository default: 16 updates every 16 steps). Those defaults have equal average update counts but a different update cadence.
- Dataset sampling already seeds Python and NumPy, but the DADS builder passed the seed to a constructor that ignored it. `src/models/dads.py` now initializes Python, NumPy, and PyTorch RNGs from that seed before constructing/training the agent.

The appendix lists three reward values `[1.0, 5.0, 0.5]`, while the repository reward logic reads four entries: `[1.0, -1.0, 5.0, 0.5]`. The appendix does not describe the negative reward case or map its three symbols to all four branches. To avoid silently changing the reward function, the reproduction retains the repository's four-entry list. This is a remaining implementation/appendix discrepancy.

The paper's reported primary metric is test AUC-PR. The repository also saves test ROC-AUC and `p95`; validation checkpoint selection is based on ROC-AUC.

## Run

From the project root, run:

```bash
set -o pipefail
conda run -n dads python benchmark.py --model dads --setting repro-annthyroid \
  --config_dir ./config/dads_reproduction \
  --results_dir ./results/reproduction 2>&1 | tee ./results/reproduction/run.log
```

This writes `results/reproduction/dads_repro-annthyroid.csv`, one row per seed. The benchmark writes its accumulated rows after each completed seed. Summarize the raw CSV with:

```bash
conda run -n dads python reproduction/summarize_reproduction.py \
  results/reproduction/dads_repro-annthyroid.csv
```

The summary reports arithmetic mean and sample standard deviation (`ddof=1`) for ROC-AUC, PR-AUC, and p95. The published comparison is AUC-PR `0.839 ± 0.026`.

## Environment and implementation

- Python 3.8.20
- PyTorch 2.4.1
- NumPy 1.23.5
- pandas 1.5.3
- scikit-learn 1.3.2
- Gym 0.23.1 (from the project environment)
- Device: CPU
- Input: checked-in `data/annthyroid.csv`
- Split: stratified train/validation/test, 60/20/20, with each seed as `random_state`
- Model training budget: 10 episodes × 5,000 steps; evaluation every 500 steps
- No fraud dataset, Random Forest, or additional benchmark condition is included.

The project also retains the user's prior minimal lazy imports in `src/models/builder.py`; those imports do not change DADS behavior.
