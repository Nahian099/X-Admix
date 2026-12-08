"""
make_synthetic_data.py

Generates a fully SYNTHETIC example dataset in the input format expected by
the BIG notebooks (02b_train_ablation_big, 03_interpretability_big,
05_baselines_big; files under data/).

No participant data were used to create these files: every value is drawn
from fixed, hand-chosen distributions with a fixed seed. Feature names are
placeholders (chrN_POS_REF_ALT), sample IDs are placeholders (SYN_0001...),
and the outcome contains a small planted signal so that the pipeline runs
end to end and produces non-trivial output. Results obtained on these files
are not meaningful and must not be compared with the paper.

Usage:
    python scripts/make_synthetic_data.py --out data --n 240 --seed 42
"""
import argparse
import os

import numpy as np
import pandas as pd

GENES = ["GENE%02d" % i for i in range(1, 41)]  # placeholder gene symbols


def feature_names(rng, n, prefix_chr_pool):
    """Placeholder variant names in chrN_POS_REF_ALT format (parsed by the model)."""
    names = set()
    while len(names) < n:
        c = rng.choice(prefix_chr_pool)
        pos = int(rng.integers(1_000_000, 200_000_000))
        ref, alt = rng.choice(list("ACGT"), size=2, replace=False)
        names.add(f"chr{c}_{pos}_{ref}_{alt}")
    return sorted(names)


def main(out, n, n_snp, n_la, n_folds, k_snp, k_la, seed):
    rng = np.random.default_rng(seed)
    os.makedirs(out, exist_ok=True)

    samples = [f"SYN_{i:04d}" for i in range(1, n + 1)]
    chroms = [str(c) for c in range(1, 23)]

    # ---- genotype: ordinal 1/2/3 from random allele frequencies ----
    snp_cols = feature_names(rng, n_snp, chroms)
    maf = rng.uniform(0.05, 0.5, size=n_snp)
    dosage = rng.binomial(2, maf, size=(n, n_snp))          # 0/1/2
    geno = pd.DataFrame(dosage + 1, index=samples, columns=snp_cols)  # 1/2/3

    # ---- local ancestry: AFR proportion per segment, 0 / 0.5 / 1 ----
    la_cols = feature_names(rng, n_la, chroms)
    p_afr = rng.uniform(0.6, 0.9, size=n_la)
    la = rng.binomial(2, p_afr, size=(n, n_la)) / 2.0
    la_df = pd.DataFrame(la, index=samples, columns=la_cols)

    # ---- SDOH: four area-level variables ----
    sdoh = pd.DataFrame({
        "SAMPLE_NAME": [s.replace("_", "-") for s in samples],  # notebook converts '-' to '_'
        "A27_PM25": rng.normal(9.5, 0.8, size=n).round(2),
        "A9_SVI": rng.uniform(0, 1, size=n).round(3),
        "A20_SCORE_ADI_NATRANK": rng.integers(1, 101, size=n),
        "A13_URBAN": rng.choice(["Urban", "Rural"], size=n, p=[0.8, 0.2]),
    })

    # ---- outcome with a small planted signal (so the pipeline has something to find) ----
    s1, s2 = snp_cols[0], snp_cols[1]
    l1 = la_cols[0]
    pm = (sdoh["A27_PM25"].values - 9.5) / 0.8
    logit = (0.6 * pm
             + 0.5 * (geno[s1].values - 2)
             + 0.8 * (geno[s2].values - 2) * (la_df[l1].values - 0.75)
             + rng.normal(0, 1, size=n))
    y = (logit > np.median(logit)).astype(int)
    y_df = pd.DataFrame({"y": y}, index=samples)

    # ---- folds: training-sample lists per fold (stratified) ----
    from sklearn.model_selection import StratifiedKFold
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = list(skf.split(np.zeros(n), y))
    for k, (tr, _) in enumerate(folds):
        pd.DataFrame({"sample": [samples[i] for i in tr]}).to_csv(
            os.path.join(out, f"fold_snps_{k}_all_index.csv"), index=False)

    # ---- per-fold selected-feature tables (placeholder rankings, training data only) ----
    def ranked(cols, X, tr, k):
        # simple univariate score on the TRAINING fold only (stand-in for the real selection)
        Xtr, ytr = X.iloc[tr], y[tr]
        score = (Xtr[ytr == 1].mean() - Xtr[ytr == 0].mean()).abs()
        top = score.sort_values(ascending=False).head(k)
        return pd.DataFrame({"colname": top.index, "importance": top.values,
                             "rank_within_fold": np.arange(1, len(top) + 1)})

    snp_lr, snp_rf, la_lr, la_rf = [], [], [], []
    for k, (tr, _) in enumerate(folds, start=1):
        a = ranked(snp_cols, geno, tr, k_snp); a.insert(0, "fold", k); snp_lr.append(a)
        b = ranked(snp_cols, geno, tr, k_snp); b.insert(0, "fold", k); snp_rf.append(b)
        c = ranked(la_cols, la_df, tr, k_la); c.insert(0, "fold", k); la_lr.append(c)
        d = ranked(la_cols, la_df, tr, k_la); d.insert(0, "fold", k); la_rf.append(d)
    pd.concat(snp_lr).to_csv(os.path.join(out, "selected_features_by_fold_lr_snp.csv"), index=False)
    pd.concat(snp_rf).to_csv(os.path.join(out, "selected_features_by_fold_rf_snp.csv"), index=False)
    pd.concat(la_lr).to_csv(os.path.join(out, "top_by_fold_la_neuro_asthma_lr.csv"), index=False)
    pd.concat(la_rf).to_csv(os.path.join(out, "top_by_fold_la_neuro_asthma.csv"), index=False)

    # ---- placeholder SNP-to-gene map ----
    pd.DataFrame({"SNP": snp_cols + la_cols,
                  "Gene": rng.choice(GENES, size=n_snp + n_la)}).to_csv(
        os.path.join(out, "gene_snp_merged.csv"), index=False)

    # ---- global ancestry (AFR proportion); used only to align samples in 05_baselines_big ----
    pd.DataFrame({"#sample": [s.replace("_", "-") for s in samples],
                  "AFR": rng.uniform(0.6, 0.95, size=n).round(4)}).to_csv(
        os.path.join(out, "global_ancestry.csv"), index=False)

    # ---- write the main input files in the notebook's expected layout ----
    geno.to_csv(os.path.join(out, "features_pruned_aa.csv"))               # read with index_col='Unnamed: 0'
    y_df.to_csv(os.path.join(out, "y_pruned_aa.csv"))                       # read with index_col='Unnamed: 0'
    la_df.T.to_csv(os.path.join(out, "red_features_pruned_combined_only_ancs.csv"))  # features x samples
    sdoh.to_csv(os.path.join(out, "big_sdoh.csv"), index=False)

    print(f"Wrote synthetic data for {n} samples, {n_snp} SNPs, {n_la} LA features to {out}/")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data")
    ap.add_argument("--n", type=int, default=240)
    ap.add_argument("--n_snp", type=int, default=200)
    ap.add_argument("--n_la", type=int, default=300)
    ap.add_argument("--n_folds", type=int, default=10)
    ap.add_argument("--k_snp", type=int, default=15)
    ap.add_argument("--k_la", type=int, default=150)
    ap.add_argument("--seed", type=int, default=42)
    a = ap.parse_args()
    main(a.out, a.n, a.n_snp, a.n_la, a.n_folds, a.k_snp, a.k_la, a.seed)
