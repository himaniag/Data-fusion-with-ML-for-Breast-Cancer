# Data-fusion-with-ML-for-Breast-Cancer
# Multi-omics data fusion with machine learning for breast cancer receptor status prediction and risk stratification

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25383640.svg)](https://doi.org/10.5281/zenodo.25383640)
[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/himaniag/Data-fusion-with-ML-for-Breast-Cancer/blob/main/Code/BC_MultiOmics_Receptor_Discordance_Colab.ipynb)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License](https://img.shields.io/badge/license-CC%20BY%204.0-lightgrey)

Code, data and results for the manuscript **"Multi-omics data fusion with machine learning for breast cancer receptor status prediction and risk stratification"**.

A single Jupyter notebook reproduces every result in the paper. It runs in Google Colab or locally. The notebook follows a **leakage-free learning protocol**: imputation, scaling, feature selection, hyper-parameter tuning and synthetic-data generation are all fitted on the training folds only, and test folds contain only real patients. The out-of-fold (OOF) predictions from this protocol are then used to:

- compare seven learners statistically
- transfer models between cohorts (METABRIC microarray ↔ TCGA RNA-seq)
- find patients whose immunohistochemistry (IHC) receptor label disagrees with their transcriptome, and test whether that disagreement predicts survival
- measure how common protocol errors (data leakage) inflate reported performance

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
├── Code/
│   └── BC_MultiOmics_Receptor_Discordance_Colab.ipynb   # complete pipeline (E0–E8)
├── Dataset/
│   ├── METABRIC_RNA_Mutation.csv                        # METABRIC input
│   └── brca_data_w_subtypes_tcga.csv                    # TCGA-BRCA input
├── Figures/                                             # manuscript Figures 1–9 and S1
├── Tables/
│   └── Tables_1-11.docx                                 # manuscript Tables 1–11
├── Supplementary Material/
│   ├── Supplementary_Material.docx                      # Table S1, Figure S1, Tables S2–S10
│   └── Supplementary_Tables_S2-S10.xlsx                 # Tables S2–S10 as spreadsheets
└── README.md
```

---

## Data

The `Dataset/` folder holds the two input files the notebook needs. Both are copies of public data and remain under their original terms of use.

| File | Contents | Source |
|---|---|---|
| `METABRIC_RNA_Mutation.csv` | 1,904 patients: 489 mRNA z-scores and 173 mutation indicators (662 features), clinical variables, ER/PR/HER2 labels, overall and disease-specific survival | [Breast Cancer Gene Expression Profiles (METABRIC)](https://www.kaggle.com/datasets/raghadalharbi/breast-cancer-gene-expression-profiles-metabric) on Kaggle, derived from cBioPortal `brca_metabric` |
| `brca_data_w_subtypes_tcga.csv` | 705 patients: 604 mRNA (`rs_`), 860 copy-number (`cn_`), 249 mutation (`mu_`) and 223 protein (`pp_`) features (1,936 in total), plus ER/PR/HER2 status and vital status | Processed public derivative of TCGA-BRCA (NCI Genomic Data Commons) |

**Relapse-free survival (optional).** The RFS results in E3 also need the full METABRIC clinical table from cBioPortal (`brca_metabric`), saved as `Breast Cancer METABRIC.csv` or `brca_metabric_clinical_data.csv` in the data folder. It is not included here. Without it, the RFS rows are skipped and everything else runs.

---

## Running in Google Colab

1. Click **Open in Colab** above.
2. Add a new code cell at the top and run it to copy the repository (and its data) into the session:
   ```python
   !git clone --depth 1 https://github.com/himaniag/Data-fusion-with-ML-for-Breast-Cancer.git
   ```
3. In the **Configuration** cell, point the notebook to the data and to an output folder:
   ```python
   DATA_DIR = '/content/Data-fusion-with-ML-for-Breast-Cancer/Dataset'
   OUT_DIR  = '/content/drive/MyDrive/<your-folder>/outputs'   # a Drive folder keeps results after a disconnect
   ```
4. Choose **Runtime → Run all** and allow Google Drive access when asked.
5. A full run takes about 1.5–2 h on a CPU runtime; cWGAN-GP is the slowest part, and a GPU runtime speeds it up. Results are checkpointed to `OUT_DIR`, so after a disconnect, choose **Run all** again and finished experiments are reused.
6. The last cell zips all result tables and figures and downloads the archive.

Instead of cloning, you can set `DATA_DIR = '/content/data'` and upload the two CSV files when the notebook asks for them.

## Running locally

```bash
git clone https://github.com/himaniag/Data-fusion-with-ML-for-Breast-Cancer.git
cd Data-fusion-with-ML-for-Breast-Cancer/Code
pip install numpy pandas scipy scikit-learn matplotlib xgboost lightgbm shap scikit-survival torch jupyter
```

In the **Configuration** cell, set `DATA_DIR = '../Dataset'` (the local default is `data`). Then run:

```bash
jupyter nbconvert --to notebook --execute --ExecutePreprocessor.timeout=-1 \
    --output BC_executed.ipynb BC_MultiOmics_Receptor_Discordance_Colab.ipynb
```

Results are written to `Code/outputs/tables/` and `Code/outputs/figures/`. The optional packages are only needed for some outputs; without them the notebook falls back or skips:

| Package missing | What happens |
|---|---|
| `shap` / `xgboost` | E7 uses permutation importance instead of SHAP |
| `scikit-survival` | the random survival forest and gradient-boosted survival models in E3 are skipped |
| `torch` | cWGAN-GP is skipped in E5 |

## Configuration

Options in the **Configuration** cell:

| Option | Default | Meaning |
|---|---|---|
| `DATA_DIR` | a Google Drive folder (Colab) / `data` (local) | Folder with the input CSVs |
| `OUT_DIR` | a Google Drive folder (Colab) / `outputs` (local) | Folder for `tables/`, `figures/` and `RESULTS_SUMMARY.md` |
| `FAST` | `False` | `True` runs 1 CV repeat and a short GAN for a quick end-to-end check (numbers will not match the paper) |
| `GBM_BACKEND` | `'sklearn'` | `'sklearn'` (HistGradientBoosting) reproduces the manuscript; `'xgboost'`, `'lightgbm'` or `'auto'` also work |
| `GAN_STEPS` | `None` (2,000; 400 in fast mode) | cWGAN-GP training steps |
| `RESUME` | `True` | Reuse finished experiments in `OUT_DIR`; set `False` (or delete `OUT_DIR`) to recompute everything |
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

**Figures.** The notebook saves each figure as PNG (300 dpi) and PDF under its own name. The `Figures/` folder holds the same figures under their manuscript names:

| Manuscript | File in `Figures/` | Notebook output |
|---|---|---|
| Figure 1 | `Figure_1_Framework.jpeg` | — (framework diagram, not generated by the code) |
| Figure 2 | `Figure_2_ROC_receptor_status.png` | `F1_receptor_ROC` |
| Figure 3 | `Figure_3_TCGA_view_ablation.png` | `F2_TCGA_omics_ablation` |
| Figure 4 | `Figure_4_Friedman_ranks_and_calibration.png` | `F9_model_comparison_calibration` |
| Figure 5 | `Figure_5_KM_by_ER_status.png` | `F3_KM_ER_correct_vs_previous` |
| Figure 6 | `Figure_6_Disagreement_KM_and_Cox_forest.png` | `F5_discordance_KM_forest` |
| Figure 7 | `Figure_7_Augmentation_delta_AUC.png` | `F6_augmentation_delta_AUC` |
| Figure 8 | `Figure_8_Leakage_audit.png` | `F7_leakage_audit` |
| Figure 9 | `Figure_9_SHAP_top_features.png` | `F8_top_features` |
| Figure S1 | `Figure_S1_DSS_by_PAM50.png` | `F4_KM_PAM50_DSS` |

**Tables.** The notebook writes 54 CSV tables, each named after the experiment that produces it (`E0_` … `E8_`), plus `RESULTS_SUMMARY.md` with the headline tables of every experiment. The formatted manuscript tables are in `Tables/Tables_1-11.docx`, and the supplementary tables are in `Supplementary Material/`.

---

## Reproducibility

- The manuscript numbers come from a full run on Google Colab (CPU runtime) with `GBM_BACKEND = 'sklearn'` and `SEED = 42`.
- On other hardware or library versions, results can differ slightly, usually in the third decimal. The Gaussian copula (eigendecomposition) and cWGAN-GP (PyTorch) steps are platform-dependent.
- Training times (Table 6) depend on the hardware and are meant for relative comparison only.

---

## Citation

The version of this repository used in the manuscript is archived on Zenodo:

```bibtex
@software{data_fusion_ml_bc_2026,
  title     = {Data Fusion_ML_BC},
  version   = {v1},
  publisher = {Zenodo},
  year      = {2026},
  doi       = {10.5281/zenodo.25383640},
  url       = {https://doi.org/10.5281/zenodo.25383640}
}
```

The citation for the article will be added on publication. When using the data, please also cite the original sources: METABRIC (Curtis et al., *Nature* 2012; Pereira et al., *Nature Communications* 2016), cBioPortal, and TCGA-BRCA via the NCI Genomic Data Commons.

## License

The code and results in this repository are released under the [Creative Commons Attribution 4.0 International License (CC BY 4.0)](https://creativecommons.org/licenses/by/4.0/). The files in `Dataset/` are copies of public datasets and remain subject to their original providers' terms.

## Disclaimer

This code is for research use only and is not intended for clinical decision-making.

## Acknowledgements

We thank the METABRIC and TCGA consortia for making their data public, and cBioPortal and the NCI Genomic Data Commons for hosting it.
