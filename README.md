# Parkinson's severity from voice: regression and clustering

Two mini-projects on the UCI _Parkinsons Telemonitoring_ data (T4 Health), both with leakage-safe, patient-aware validation.

| Project                                                      | Notebook                                | Question                                                         |
| ------------------------------------------------------------ | --------------------------------------- | ---------------------------------------------------------------- |
| **Regression (SVR)**, T4Vr1-B3, Programming for Data Science | `notebooks/T4Vr1-B3_notebook.ipynb`     | Can an SVR predict `total_UPDRS` for patients it has never seen? |
| **Clustering**, M1 Machine Learning mini-project             | `notebooks/clustering_phenotypes.ipynb` | Do voice-only clusters (phenotypes) line up with severity?       |

**Common finding.** With these voice features, neither a supervised model nor unsupervised clusters capture severity for unseen patients. A random split makes results look better only because the same patients appear in training and test.

## Data

[Parkinsons Telemonitoring](https://doi.org/10.24432/C5ZS3N) (UCI, Tsanas and Little, 2009, CC BY 4.0): 5,875 recordings from 42 patients, no missing values.
Features: 16 voice measures (5 jitter, 6 shimmer, NHR, HNR, RPDE, DFA, PPE), plus age and sex (regression only).
Excluded everywhere: `motor_UPDRS` (r = 0.947 with the target, a near-copy of it) and `test_time`. `subject#` is used only to group recordings by patient.
The clinical scores are interpolated between visits and the data is for teaching only, with no clinical value.

The raw file is not redistributed here: download it from the UCI page and place `parkinsons_updrs.data` in `data/raw/`.

---

# Part 1. Regression: SVR with leakage-safe validation

**Task.** Predict `total_UPDRS` (Parkinson's severity score) from voice measurements with a Support Vector Regressor, and test whether the result holds for patients the model has never seen.

## Headline result

**With these voice features, SVR does not predict severity for unseen patients better than always guessing the training mean.**
A random split makes the model look better (R² +0.07) only because the same patients appear in both training and test.

| Evaluation (patient-disjoint unless noted)           | MAE           | RMSE   | R²             |
| ---------------------------------------------------- | ------------- | ------ | -------------- |
| Dummy mean, reference test fold                      | 9.433         | 11.392 | -0.713         |
| SVR default, reference test fold                     | 10.328        | 12.738 | -1.142         |
| SVR tuned (C=1, gamma=0.001), reference test fold    | 10.291        | 12.184 | -0.959         |
| SVR, all 5 reference folds (mean ± sd)               | 8.903 ± 1.438 | 10.799 | -0.201 ± 0.432 |
| Dummy mean, all 5 folds (mean ± sd)                  | 8.89 ± 1.28   | n/a    | -0.214 ± 0.30  |
| S1: 70/30 hold-out by patient, 10 seeds              | 9.688 ± 1.455 | 11.409 | -0.128         |
| S2: train on younger, test on older patients         | 10.154        | 13.342 | -0.699         |
| S3: random KFold (leaks patients, for contrast only) | 8.230 ± 0.250 | 10.299 | +0.073         |

Why: 93.4% of the variance of `total_UPDRS` lies **between patients**, and a patient's voice measures are very similar across their recordings, so a random split rewards memorising patients.

## Method

1. **Reference split (shared by the group):** `GroupKFold(5)` by patient. Fold 0 is the test set (8 patients, 1,137 rows); the other 34 patients (4,738 rows) are used for training. An `assert` checks that no patient appears on both sides.
2. **Pipeline:** `StandardScaler` + `SVR(kernel="rbf", epsilon=0.1)`, so scaling is learned inside each training fold only.
3. **Tuning:** `GridSearchCV` with `GroupKFold(5)` on the training patients, C in {1, 10, 100} x gamma in {0.001, 0.01, 0.1}, scored by MAE. The test fold is used once.
4. **Baseline:** `DummyRegressor(strategy="mean")`.
5. **Experiments:** scaling vs no scaling, three splitting strategies (S1, S2, S3), and an ablation removing the nonlinear measures RPDE, DFA and PPE.
6. **Optional extras** (logged separately in `results/results_extra.csv`): wider grid, re-tuning inside S1 and S2, per-fold comparison with the Dummy.

## Other findings

| Question                            | Result                                                                                                                                                    |
| ----------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Does scaling help?                  | CV MAE 8.840 with vs 9.486 without; the single test fold slightly favours no scaling (10.291 vs 9.945). Differences are within fold noise (sd about 1.0). |
| Do RPDE, DFA, PPE matter?           | Removing them changes MAE by -0.037, RMSE by +0.092, R² by -0.030: negligible.                                                                            |
| Does a wider grid help?             | Best C=0.1, gamma=1e-5 gives CV MAE 8.399 but test MAE 10.297, the same as 10.291.                                                                        |
| Does re-tuning inside S1/S2 matter? | S1 MAE 9.730 vs 9.688 fixed; S2 identical.                                                                                                                |
| SVR vs Dummy per fold               | SVR wins 2 of 5 folds (MAE mean 9.06 ± 1.13 vs 8.89 ± 1.28).                                                                                              |

## Group comparison (G1)

Results reported by the other pairs on the same data. Figures are as they reported them.

| Model (pair)        | Evaluation         | MAE         | R²           |
| ------------------- | ------------------ | ----------- | ------------ |
| Dummy mean          | fold 0 test        | 9.433       | -0.713       |
| KNN (B2)            | fold 0 test        | 9.755       | -0.797       |
| SVR (B3, this repo) | fold 0 test        | 10.291      | -0.959       |
| MLP (B6)            | fold 0 test        | 11.32       | -1.21        |
| ElasticNet (B1)     | 5 folds, mean ± sd | 8.87 ± 1.18 | -0.17 ± 0.27 |

No model family beats the Dummy baseline on unseen patients.

---

# Part 2. Clustering: voice phenotypes vs severity

**Question.** Do clusters found from the 16 voice measures alone line up with severity (terciles of `total_UPDRS`), measured by normalised mutual information (NMI)?
**Hypothesis.** No: severity lies 93.4% between patients, so structure in the voice should reflect voice quality and speaker, not severity level.

## Headline result

**Confirmed for severity: the clusters are stable but unrelated to severity.**

| Check (k = 2, chosen by silhouette, not by NMI)              | Result                                                                   |
| ------------------------------------------------------------ | ------------------------------------------------------------------------ |
| NMI(cluster, severity), fit on all patients                  | 0.005, inside the patient-aware null (97.5th percentile 0.029, p = 0.53) |
| NMI on unseen patients (GroupKFold 5)                        | 0.030 ± 0.013, below the null mean 0.050; 0 of 5 folds significant       |
| NMI(cluster, patient identity)                               | 0.104 (upper bound about 0.31 for 2 clusters)                            |
| Stability on 80% patient subsamples                          | ARI 0.90 ± 0.08                                                          |
| Within-patient view (voice and severity centred per patient) | NMI 0.0002, no link                                                      |

**What the clusters are.** Both clusters contain 41 of the 42 patients. Cluster 0 is a more perturbed voice (higher jitter, shimmer and PPE, lower HNR), cluster 1 a cleaner one. Their mean `total_UPDRS` differs by only 2.8 points (standard deviation 10.7).

## Method

1. **Leakage guard.** Only the 16 voice measures are clustered. `total_UPDRS`, `motor_UPDRS`, `test_time` and `subject#` are never in X (asserted); severity is used only to evaluate the clusters.
2. **Preprocessing.** Yeo-Johnson transform and standardisation, then PCA keeping 90% of the variance (4 components).
3. **Choosing k.** By silhouette, Davies-Bouldin, Calinski-Harabasz and inertia only. NMI is reported but not used.
4. **Algorithms.** k-means, Gaussian mixture, Ward hierarchical and DBSCAN. DBSCAN finds one cluster plus 3.1% noise, so its internal metrics are reported as not meaningful.
5. **k-means from scratch.** NumPy implementation (k-means++ and Lloyd), compared with scikit-learn: same solution at k = 2 (ARI 1.000), ARI 0.993 at k = 3.
6. **Patient-aware evaluation.** Clusters are fitted on training patients and applied to unseen patients; stability is measured on patient subsamples; confidence intervals use a bootstrap over patients.
7. **Patient-aware null.** A row-wise random baseline is far too easy, because severity is almost constant within a patient and any partition that separates patients gets some NMI by coincidence. The null keeps each patient's cluster pattern but borrows it from a randomly chosen other patient.

Outputs: `figures/clustering/`, `tables/clustering/`, `results_clustering.csv`.

---

## Limitations

Only 42 patients (28 men, 14 women); the reference test fold has 8 patients, so single-fold numbers are noisy; the target is interpolated between visits; one dataset only. These are descriptive correlations: no diagnosis or causal claim follows. Not a clinical tool.

## Repository layout

```
data/raw/            original UCI file (download it yourself)
data/processed/      cleaned dataset
notebooks/           T4Vr1-B3_notebook.ipynb (regression), clustering_phenotypes.ipynb (clustering)
results/             results.csv, results_extra.csv
results_clustering.csv
figures/  tables/    generated plots and tables (clustering ones in figures/clustering and tables/clustering)
requirements.txt
```

## Reproduce

```bash
python -m venv .venv
source .venv/Scripts/activate      # Git Bash on Windows; use .venv/bin/activate on Linux/macOS
pip install -r requirements.txt
jupyter lab                        # open a notebook from notebooks/ and Run All
```

Python 3, scikit-learn 1.10.0. All random seeds are fixed (regression S1 uses seeds 42 to 51; clustering uses seed 42); SVR itself is deterministic.

## Author

ax.aouak
