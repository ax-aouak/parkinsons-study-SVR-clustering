# Parkinson's severity from voice: SVR regression with leakage-safe validation

Mini-project **T4Vr1-B3** for *Programming for Data Science* (theme T4 Health,  G1 regression).
Task: predict `total_UPDRS` (Parkinson's severity score) from voice measurements with a **Support Vector Regressor**, and test whether the result holds for patients the model has never seen.

## Headline result

**With these voice features, SVR does not predict severity for unseen patients better than always guessing the training mean.**
A random split makes the model look better (R² +0.07) only because the same patients appear in both training and test.

| Evaluation (patient-disjoint unless noted) | MAE | RMSE | R² |
|---|---|---|---|
| Dummy mean, reference test fold | 9.433 | 11.392 | -0.713 |
| SVR default, reference test fold | 10.328 | 12.738 | -1.142 |
| SVR tuned (C=1, gamma=0.001), reference test fold | 10.291 | 12.184 | -0.959 |
| SVR, all 5 reference folds (mean ± sd) | 8.903 ± 1.438 | 10.799 | -0.201 ± 0.432 |
| Dummy mean, all 5 folds (mean ± sd) | 8.89 ± 1.28 | n/a | -0.214 ± 0.30 |
| S1: 70/30 hold-out by patient, 10 seeds | 9.688 ± 1.455 | 11.409 | -0.128 |
| S2: train on younger, test on older patients | 10.154 | 13.342 | -0.699 |
| S3: random KFold (leaks patients, for contrast only) | 8.230 ± 0.250 | 10.299 | +0.073 |

Why: 93.4% of the variance of `total_UPDRS` lies **between patients**, and a patient's voice measures are very similar across their recordings, so a random split rewards memorising patients.

## Data

[Parkinsons Telemonitoring](https://doi.org/10.24432/C5ZS3N) (UCI, Tsanas and Little, 2009, CC BY 4.0): 5,875 recordings from 42 patients, no missing values.
Features (18): 16 voice measures (5 jitter, 6 shimmer, NHR, HNR, RPDE, DFA, PPE), age, sex.
Excluded: `motor_UPDRS` (r = 0.947 with the target, a near-copy of it) and `test_time`. `subject#` is used only to group recordings by patient.
The clinical scores are interpolated between visits and the data is for teaching only, with no clinical value.

The raw file is not redistributed here: download it from the UCI page and place `parkinsons_updrs.data` in `data/raw/`.

## Method

1. **Reference split (shared by the group):** `GroupKFold(5)` by patient. Fold 0 is the test set (8 patients, 1,137 rows); the other 34 patients (4,738 rows) are used for training. An `assert` checks that no patient appears on both sides.
2. **Pipeline:** `StandardScaler` + `SVR(kernel="rbf", epsilon=0.1)`, so scaling is learned inside each training fold only.
3. **Tuning:** `GridSearchCV` with `GroupKFold(5)` on the training patients, C in {1, 10, 100} x gamma in {0.001, 0.01, 0.1}, scored by MAE. The test fold is used once.
4. **Baseline:** `DummyRegressor(strategy="mean")`.
5. **Experiments:** scaling vs no scaling, three splitting strategies (S1, S2, S3), and an ablation removing the nonlinear measures RPDE, DFA and PPE.
6. **Optional extras** (logged separately in `results/results_extra.csv`): wider grid, re-tuning inside S1 and S2, per-fold comparison with the Dummy.

## Other findings

| Question | Result |
|---|---|
| Does scaling help? | CV MAE 8.840 with vs 9.486 without; the single test fold slightly favours no scaling (10.291 vs 9.945). Differences are within fold noise (sd about 1.0). |
| Do RPDE, DFA, PPE matter? | Removing them changes MAE by -0.037, RMSE by +0.092, R² by -0.030: negligible. |
| Does a wider grid help? | Best C=0.1, gamma=1e-5 gives CV MAE 8.399 but test MAE 10.297, the same as 10.291. |
| Does re-tuning inside S1/S2 matter? | S1 MAE 9.730 vs 9.688 fixed; S2 identical. |
| SVR vs Dummy per fold | SVR wins 2 of 5 folds (MAE mean 9.06 ± 1.13 vs 8.89 ± 1.28). |

## Group comparison (G1)

Results reported by the others on the same data. Figures are as they reported them.

| Model (pair) | Evaluation | MAE | R² |
|---|---|---|---|
| Dummy mean | fold 0 test | 9.433 | -0.713 |
| KNN (B2) | fold 0 test | 9.755 | -0.797 |
| SVR (B3, this repo) | fold 0 test | 10.291 | -0.959 |
| MLP (B6) | fold 0 test | 11.32 | -1.21 |
| ElasticNet (B1) | 5 folds, mean ± sd | 8.87 ± 1.18 | -0.17 ± 0.27 |

No model family beats the Dummy baseline on unseen patients.

## Limitations

Only 42 patients (28 men, 14 women); the reference test fold has 8 patients, so single-fold numbers are noisy; the target is interpolated; one dataset only. Not a clinical tool.

## Repository layout

```
data/raw/            original UCI file (download it yourself)
data/processed/      cleaned dataset
notebooks/           T4Vr1-B3_notebook.ipynb  (run top to bottom)
results/             results.csv, results_extra.csv
figures/  tables/    generated plots and tables
report/              short report (PDF)
requirements.txt
```

## Reproduce

```bash
python -m venv .venv
source .venv/Scripts/activate      # Git Bash on Windows; use .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
jupyter lab                        # open notebooks/T4Vr1-B3_notebook.ipynb, Run All
```

Tested with Python 3 and scikit-learn 1.10.0. All random seeds are fixed (S1 uses seeds 42 to 51); SVR itself is deterministic.

## Author

ax.aouak
