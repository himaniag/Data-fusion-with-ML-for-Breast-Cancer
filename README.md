# Data-fusion-with-ML-for-Breast-Cancer
# Multi-omics data fusion with machine learning for breast cancer receptor status prediction and risk stratification

![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

This repository holds the code for the manuscript **"Multi-omics data fusion with machine learning for breast cancer receptor status prediction and risk stratification"**.

A single Jupyter notebook, which runs in Google Colab or locally, reproduces every result table and figure in the paper. It follows a **leakage-free learning protocol**: imputation, scaling, feature selection, hyper-parameter tuning and synthetic-data generation are all fitted on the training folds only, and test folds contain only real patients. The notebook then uses the out-of-fold (OOF) predictions from this protocol for four things:

- statistical comparison of seven learners
- cross-cohort transfer (METABRIC microarray ↔ TCGA RNA-seq)
- finding patients whose immunohistochemistry (IHC) receptor label disagrees with their transcriptome, and testing whether that disagreement predicts survival
- measuring how common protocol errors (data leakage) inflate reported performance

---

## Key results

| Result | Value |
|---|---|
| ER status from omics, METABRIC (AUC, 95% CI) | 0.957 (0.943–0.968) |
| ER status from omics, TCGA-BRCA (AUC, 95% CI) | 0.953 (0.931–0.973) |
| ER model transferred from METABRIC (microarray) to TCGA (RNA-seq), 22 shared genes | AUC 0.902 |
| Friedman test across the 7 learners | χ²F = 31.5, p = 2.1 × 10⁻⁵ (ensembles ranked first, GraphSGC last) |
| Naive paired t-test vs corrected resampled t-test | 10 of 28 naive "significant" differences reversed |
| IHC ER-positive but transcriptome ER-low patients, disease-specific death | adjusted HR 1.81 (95% CI 1.15–2.85); 2.25 at the confident-learning threshold |
| Train-only generative augmentation (SMOTE, GMM, Gaussian copula, cWGAN-GP) | AUC changed by at most 0.042; no change significant after Holm correction |

---

## Repository structure

```
.
├── BC_MultiOmics_Receptor_Discordance_Colab.ipynb   # complete pipeline (E0–E8)
├── README.md
├── LICENSE
├── data/                      # input CSVs (not included, see "Data")
└── results/                   # outputs of the published run
    ├── RESULTS_SUMMARY.md     # auto-generated summary of all experiments
    ├── tables/                # 54 CSV result tables
    └── figures/               # F1–F9, PNG (300 dpi) and PDF
```

> **Note:** the published outputs are kept in `results/`, not `outputs/`. When `RESUME = True`, the notebook reuses any finished tables it finds in its output folder, so results copied there would be reloaded rather than recomputed.

---

## Data

This repository does not include the data. All inputs are public; download them from the sources below, under their own terms of use.

| File | Required | Contents / use | Source |
|---|---|---|---|
| `METABRIC_RNA_Mutation.csv` | Yes | METABRIC, 1,904 patients: 489 mRNA z-scores and 173 mutation indicators (662 features), clinical variables, ER/PR/HER2 labels, overall and disease-specific survival | Kaggle: [Breast Cancer Gene Expression Profiles (METABRIC)](https://www.kaggle.com/datasets/raghadalharbi/breast-cancer-gene-expression-profiles-metabric), derived from cBioPortal `brca_metabric` |
| `brca_data_w_subtypes_tcga.csv` | Yes | TCGA-BRCA, 705 patients: 604 mRNA (`rs_`), 860 copy-number (`cn_`), 249 mutation (`mu_`) and 223 protein (`pp_`) features (1,936 in total), plus ER/PR/HER2 status and vital status | Processed public derivative of TCGA-BRCA (NCI Genomic Data Commons) <!-- add the public download link here --> |
| `Breast Cancer METABRIC.csv` | Optional | Full METABRIC clinical table; supplies relapse-free survival (RFS) for E3, linked by patient ID | cBioPortal `brca_metabric` clinical data |
| `brca_metabric_clinical_data.csv` | Optional | Fallback source for RFS | cBioPortal `brca_metabric` clinical export |

- Without an RFS file, the RFS rows of E3 are skipped and everything else runs.
- File names are matched case-insensitively on their core name, so prefixes such as `Copy of` are fine.
- If the files are not in the data folder, the **Locate the data files** cell searches the Colab session and the mounted Google Drive, copies what it finds into the data folder, and in Colab asks you to upload anything still missing.

---

## Quick start (Google Colab)

1. Upload the notebook to Google Colab.
2. Make the CSV files available, either in a Google Drive folder or by uploading them to the Colab session.
3. In the **Configuration** cell, set `DATA_DIR` to the folder that holds the CSVs and `OUT_DIR` to the folder where results should be written.
4. Choose **Runtime → Run all** and allow Google Drive access when asked.
5. A full run takes about 1.5–2 h on a CPU runtime; cWGAN-GP is the slowest part, and a GPU runtime speeds it up. Results are checkpointed to `OUT_DIR`, so after a disconnect, choose **Run all** again and finished experiments are reused.
6. The last cell zips all tables and figures and downloads the archive.

## Running locally

```bash
# download or clone this repository, then from its top folder:
pip install numpy pandas scipy scikit-learn matplotlib xgboost lightgbm shap scikit-survival torch jupyter
mkdir -p data                  # copy the CSV files here
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output BC_executed.ipynb BC_MultiOmics_Receptor_Discordance_Colab.ipynb
```

Outside Colab, the notebook reads from `data/` and writes to `outputs/tables/` and `outputs/figures/`. The optional packages are only needed for some outputs; without them the notebook falls back or skips:

| Package missing | What happens |
|---|---|
| `shap` / `xgboost` | E7 uses permutation importance instead of SHAP |
| `scikit-survival` | the random survival forest and gradient-boosted survival models in E3 are skipped |
| `torch` | cWGAN-GP is skipped in E5 |

## Configuration

Edit the **Configuration** cell before running:

| Option | Default | Meaning |
|---|---|---|
| `DATA_DIR` | a Google Drive folder (Colab) / `data` (local) | Folder with the input CSVs |
| `OUT_DIR` | a Google Drive folder (Colab) / `outputs` (local) | Folder for `tables/`, `figures/` and `RESULTS_SUMMARY.md` |
| `FAST` | `False` | `True` runs 1 CV repeat and a short GAN for a quick end-to-end check (numbers will not match the paper) |
| `GBM_BACKEND` | `'sklearn'` | `'sklearn'` (HistGradientBoosting) reproduces the manuscript; `'xgboost'`, `'lightgbm'` or `'auto'` also work |
| `GAN_STEPS` | `None` (2,000; 400 in fast mode) | cWGAN-GP training steps |
| `RESUME` | `True` | Reuse finished experiments in `OUT_DIR`; set `False` to recompute everything |
| `SEED` | `42` | Random seed |

---

## What the notebook runs

| Step | Analysis |
|---|---|
| **E0** | Data audit: event coding, label sources, RFS linkage |
| **E1** | ER/PR/HER2 status from omics only: 7 learners, 5-fold stratified CV × 3 repeats, per-omics ablation, bootstrap CIs, OOF predictions |
| **E2** | Cross-cohort transfer of ER and PR models between METABRIC (microarray) and TCGA (RNA-seq) on 22 shared genes |
| **E3** | Survival (OS, DSS, RFS): Kaplan–Meier with correct event coding, ridge Cox with a stacked mRNA risk score, random survival forest, gradient-boosted survival, C-index and time-dependent AUC |
| **E4** | IHC ER vs transcriptome-inferred ER: discordant groups, adjusted Cox model, threshold sensitivity, differentially expressed genes, PAM50 composition |
| **E5** | Generative augmentation fitted on training folds only: SMOTE, Gaussian mixture, Gaussian copula and cWGAN-GP; fidelity and privacy diagnostics |
| **E6** | Leakage audit: pre-split augmentation, synthetic rows in the test set, follow-up time used as a feature |
| **E7** | Feature importance with gene names (SHAP) |
| **E8** | Statistical comparison of learners: Nadeau–Bengio corrected resampled t-test vs naive t-test, Friedman + Iman–Davenport + Nemenyi critical difference, DeLong test, calibration (ECE, slope), training time, survival and augmentation tests (Holm), confident-learning threshold |

**Learners:** logistic regression (CV-tuned), random forest, histogram gradient boosting, multilayer perceptron, inductive simplified graph convolution (GraphSGC), soft-vote ensemble (LR + RF + GBM) and stacked late fusion (one model per omics view, combined by a meta-learner).

Clinical covariates are used only in the survival models and never as inputs for receptor prediction.

---

## Outputs

**Figures** (`figures/`, PNG at 300 dpi and PDF), mapped to the manuscript:

| File | Manuscript |
|---|---|
| `F1_receptor_ROC` | Figure 2 |
| `F2_TCGA_omics_ablation` | Figure 3 |
| `F9_model_comparison_calibration` | Figure 4 |
| `F3_KM_ER_correct_vs_previous` | Figure 5 |
| `F5_discordance_KM_forest` | Figure 6 |
| `F6_augmentation_delta_AUC` | Figure 7 |
| `F7_leakage_audit` | Figure 8 |
| `F8_top_features` | Figure 9 |
| `F4_KM_PAM50_DSS` | Figure S1 |

Figure 1 (the framework diagram) is not generated by the code.

**Tables** (`tables/`, 54 CSV files) are named after the experiment that writes them:

| Prefix | Main files |
|---|---|
| `E0_` | `E0_data_audit.csv` |
| `E1_` | `E1_receptor_models.csv` (all models, all tasks), `E1_receptor_ablation.csv`, per-task fold results (`E1_folds_*`) and OOF predictions (`E1_oof_*`) |
| `E2_` | `E2_crosscohort.csv` |
| `E3_` | `E3_survival_cindex.csv`, `E3_survival_folds.csv` |
| `E4_` | `E4_discordance_groups.csv`, `E4_cox_adjusted_DSS.csv`, `E4_threshold_sensitivity.csv`, `E4_discordant_vs_concordant_genes.csv`, `E4_group_PAM50_composition.csv`, … |
| `E5_` | `E5_augmentation.csv`, `E5_augmentation_folds.csv`, `E5_generator_fidelity.csv` |
| `E6_` | `E6_leakage_audit.csv` |
| `E7_` | `E7_top_features.csv` |
| `E8_` | `E8_corrected_ttests.csv`, `E8_delong.csv`, `E8_friedman_nemenyi.csv`, `E8_calibration.csv`, `E8_runtime.csv`, `E8_survival_tests.csv`, `E8_augmentation_wilcoxon.csv`, `E8_confident_learning_threshold.csv` |

`RESULTS_SUMMARY.md` collects the headline tables of every experiment in one file.

---

## Reproducibility

- The manuscript numbers come from a full run on Google Colab (CPU runtime) with `GBM_BACKEND = 'sklearn'` and `SEED = 42`.
- On other hardware or library versions, results can differ slightly, usually in the third decimal. The Gaussian copula (eigendecomposition) and cWGAN-GP (PyTorch) steps are platform-dependent.
- Training times (`E8_runtime.csv`, Table 6) depend on the hardware and are meant for relative comparison only.

---

## Citation

Citation details will be added after the review process.

When using the data, please cite the original sources: METABRIC (Curtis et al., *Nature* 2012; Pereira et al., *Nature Communications* 2016), cBioPortal, and TCGA-BRCA via the NCI Genomic Data Commons.

## License

The code is released under the MIT License (see `LICENSE`). The datasets are not covered by this license and remain subject to their providers' terms.

## Disclaimer

This code is for research use only and is not intended for clinical decision-making.

## Acknowledgements

We thank the METABRIC and TCGA consortia for making their data public, and cBioPortal and the NCI Genomic Data Commons for hosting it.
