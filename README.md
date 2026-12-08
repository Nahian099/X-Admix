# X-Admix: cross-attention fusion of genotype, local ancestry and social determinants of health

Python and PyTorch code for the X-Admix preprint on medRxiv. https://doi.org/10.64898/2026.09.03.26362179

## Overview

X-Admix is a multimodal deep learning model that integrates three data types for disease risk prediction: SNP genotypes, local ancestry, and social determinants of health (SDOH). Each modality is embedded as a sequence of tokens with genomic position and chromosome encodings. Three pairwise cross-attention streams (genotype to ancestry, genotype to SDOH, ancestry to SDOH) are pooled with learned CLS tokens and combined through a softmax gate. The fused representation is passed to a random forest classifier.

The code covers the full workflow: feature selection, model training with hyperparameter search and stream ablations, and an interpretability analysis that identifies gene-environment and gene-ancestry interactions. It was applied to the BIG Initiative cohort and replicated on All of Us.

## Methods used

Deep learning: multi-head cross-attention, transformer-style fusion, attention pooling, gated multimodal fusion (PyTorch).
Training: nested cross-validation with an inner validation split, early stopping, cosine learning-rate schedule, mixed precision (AMP), reproducible seeding.
Hyperparameter optimization: Bayesian sweeps with Weights & Biases.
Feature selection: per-fold two-pipeline ensemble (L1-regularized logistic regression and random forest, with chi-squared or recursive-feature-elimination pre-screening), ranking features on the training fold by permutation importance and SHAP; per-fold KNN imputation.
Interpretability: Captum (feature ablation, layer gradient x activation), SHAP, attention weight analysis, stream ablation, cross-method consensus of feature interactions.
Statistics: Nadeau-Bengio corrected t-tests for cross-validated metrics.
Genomic annotation: GWAS Catalog and Ensembl REST APIs for gene mapping.

## Files

```
src/attn_analysis.py                          attention weight extraction and plots
notebooks/00_feature_selection.ipynb          per-fold feature selection for genotype, LA and SDOH (random forest pipeline)
notebooks/01_gwas_neuro_asthma_genes.ipynb    neuro-immune asthma genes from the GWAS Catalog
notebooks/02_train_ablation_aou.ipynb         model training, W&B sweep and stream ablations (All of Us)
notebooks/03_interpretability_big.ipynb       interpretability analysis (BIG cohort)
notebooks/04_interpretability_aou.ipynb       interpretability replication (All of Us)
notebooks/02b_train_ablation_big.ipynb        model training, W&B sweep, stream ablations, fixed-gate and classifier comparisons (BIG)
notebooks/05_baselines_big.ipynb              tuned baselines (BIG)
notebooks/feature_selection_adaptation_original_code/   BIG per-fold feature selection and fold splits, adapted from Tahmin et al. (2025), Sci Rep 15:40243
notebooks/plink_commands.txt                  genotype QC and LD pruning
scripts/make_synthetic_data.py                synthetic example data in the BIG input format
```

## Example data
No participant data are included. `scripts/make_synthetic_data.py` generates synthetic data in the BIG input format. Results on these data are illustrative only. Run `python scripts/make_synthetic_data.py --out notebooks/data` to generate it.


## Running the code

1. Run 00_feature_selection to write the per-fold selected SNP and local ancestry features to selected_feats/. For local ancestry, set "clip_lo": 0 and "clip_hi": 1 in FIXED_CONFIG and point the input to the LA matrix.
2. Run 02_train_ablation_aou to tune and evaluate the model. Set DISABLED_STREAM to "", "ge", "le" or "gl" to run the full model or an ablation.
3. Run 03 or 04 with the chosen hyperparameters. Each retrains the model per fold, exports Captum and SHAP attributions to captum_outputs/, and writes the interaction tables (Q1 to Q7) to the output folder.

Notebook 01 is independent and only needs a GWAS Catalog studies download.

## Requirements

Python 3.10, PyTorch, Captum, SHAP, scikit-learn, imbalanced-learn, pandas, NumPy, SciPy, Matplotlib, Seaborn, PyArrow, Weights & Biases and requests. A GPU is recommended for training. Create the environment with conda env create -f environment.yml.

## Data

No data is included. The BIG Initiative and All of Us data are under controlled access. All of Us analyses must be run inside the Researcher Workbench.

