"""
Attention weight extraction and analysis for the X-Admix cross-attention fusion model.

Typical use in the interpretability notebooks:

    # inside the CV loop, after training each fold
    fold_attn = attention_analysis_pipeline(fusion_model, test_loader,
                                            geno_cols, la_cols, env_cols, device,
                                            disabled_streams=DISABLED_STREAMS)
    all_attn_results.append(fold_attn)

    # after cross-validation
    attn_agg = aggregate_attention_across_folds(all_attn_results, DISABLED_STREAMS)
    print_attention_summary(attn_agg, DISABLED_STREAMS)
    save_attention_results(attn_agg, save_dir=SAVE_DIR, prefix=_PFX,
                           disabled_streams=DISABLED_STREAMS)

    # once the Q1 feature tables exist
    plot_attention_dashboard(attn_agg, DISABLED_STREAMS, all_attn_results,
                             q1_geno=q1_geno, q1_la=q1_la, q1_sdoh=q1_sdoh,
                             save_dir="figs", prefix=_PFX)
"""

import os
import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt


# ----------------------------------------------------------
# 1. Extract raw attention weights from the model
# ----------------------------------------------------------

@torch.no_grad()
def extract_attention_weights(fusion_model, loader, device):
    """
    Run forward pass over an entire DataLoader, accumulate attention
    weights from every batch, and return them averaged over samples.

    Returns dict with keys:
        pool_gl, pool_ge, pool_le   — each (nhead, T_features)
        cross_gl, cross_ge, cross_le — each (nhead, T_query, T_key)
        gate_w                       — (3,)
        n_samples                    — int
    """
    fusion_model.eval()
    fuser = fusion_model.fuser

    accum = {
        "pool_gl": [], "pool_ge": [], "pool_le": [],
        "cross_gl": [], "cross_ge": [], "cross_le": [],
    }
    n = 0

    for G, L, E, _ in loader:
        G, L, E = G.to(device), L.to(device), E.to(device)
        fusion_model(G, L, E)  # populates stored weights
        B = G.size(0)
        n += B

        # Pool weights: stored as (B, nhead, 1, T) after _store_weights
        # We squeeze the query dim (1) → (B, nhead, T), then sum over batch
        for key, attr in [("pool_gl", "pool_weights_gl"),
                          ("pool_ge", "pool_weights_ge"),
                          ("pool_le", "pool_weights_le")]:
            w = getattr(fuser, attr, None)
            if w is not None:
                w = w.detach().cpu()
                if w.dim() == 4:
                    w = w.squeeze(2)          # (B, nhead, T)
                accum[key].append(w.sum(0))   # sum over batch → (nhead, T)

        # Cross-attention weights: stored as (B, nhead, Tq, Tk)
        for key, attr in [("cross_gl", "attn_weights_g_to_l"),
                          ("cross_ge", "attn_weights_g_to_e"),
                          ("cross_le", "attn_weights_l_to_e")]:
            w = getattr(fuser, attr, None)
            if w is not None:
                w = w.detach().cpu()
                accum[key].append(w.sum(0))   # (nhead, Tq, Tk)

    # Average over all samples
    result = {"n_samples": n}
    for key in accum:
        if accum[key]:
            result[key] = torch.stack(accum[key]).sum(0) / n   # mean
        else:
            result[key] = None

    # Gate weights (from last forward pass — constant per model)
    result["gate_w"] = fuser.gate_w.detach().cpu().numpy() if fuser.gate_w is not None else None

    return result


# ----------------------------------------------------------
# 2. Pool-weight importance: which features does the CLS
#    token attend to most in each stream?
# ----------------------------------------------------------

def summarize_pool_importance(attn_out, geno_cols, la_cols, env_cols,
                              disabled_streams=(), top_k=20):
    """
    For each active stream, average the CLS-pool attention across heads
    to get a single importance score per raw feature.

    Returns dict[stream_name] → DataFrame(feature, pool_attn, rank)
    sorted descending.

    Stream → feature mapping:
        gl pool attends to cross-attn output whose QUERY = genotype
        ge pool attends to cross-attn output whose QUERY = genotype
        le pool attends to cross-attn output whose QUERY = ancestry
    So pool_gl weights are over Tg positions (genotype features),
       pool_ge over Tg, pool_le over Tl.
    """
    _stream_info = {
        "gl": ("pool_gl", geno_cols,  "SNP_LA:  CLS→genotype tokens"),
        "ge": ("pool_ge", geno_cols,  "SNP_ENV: CLS→genotype tokens"),
        "le": ("pool_le", la_cols,    "LA_ENV:  CLS→ancestry tokens"),
    }
    disabled = set(disabled_streams)
    results = {}

    for stream_code, (pool_key, col_names, desc) in _stream_info.items():
        if stream_code in disabled:
            continue
        w = attn_out.get(pool_key)
        if w is None:
            continue

        # w is (nhead, T) — average across heads
        mean_attn = w.mean(dim=0).numpy()   # (T,)

        if len(mean_attn) != len(col_names):
            print(f"  WARNING: {pool_key} has {len(mean_attn)} positions "
                  f"but {len(col_names)} column names — skipping")
            continue

        df = pd.DataFrame({
            "feature": col_names,
            "pool_attn": mean_attn,
        })
        df = df.sort_values("pool_attn", ascending=False).reset_index(drop=True)
        df["rank"] = range(1, len(df) + 1)
        df.attrs["description"] = desc
        results[stream_code] = df

    return results


# ----------------------------------------------------------
# 3. Cross-attention pairs: which query feature attends
#    most to which key feature?
# ----------------------------------------------------------

def top_cross_attention_pairs(attn_out, geno_cols, la_cols, env_cols,
                              disabled_streams=(), top_k=30):
    """
    For each active stream, find the top-K (query_feature, key_feature)
    pairs by head-averaged attention weight.

    Returns dict[stream_name] → DataFrame(query, key, attn_score, rank)
    """
    _stream_info = {
        "gl": ("cross_gl", geno_cols, la_cols,  "G→LA"),
        "ge": ("cross_ge", geno_cols, env_cols, "G→ENV"),
        "le": ("cross_le", la_cols,   env_cols, "LA→ENV"),
    }
    disabled = set(disabled_streams)
    results = {}

    for stream_code, (cross_key, q_cols, k_cols, label) in _stream_info.items():
        if stream_code in disabled:
            continue
        w = attn_out.get(cross_key)
        if w is None:
            continue

        # w is (nhead, Tq, Tk) — average across heads
        mean_w = w.mean(dim=0).numpy()   # (Tq, Tk)

        if mean_w.shape != (len(q_cols), len(k_cols)):
            print(f"  WARNING: {cross_key} shape {mean_w.shape} doesn't match "
                  f"({len(q_cols)}, {len(k_cols)}) — skipping")
            continue

        # Flatten and get top-K
        flat = mean_w.ravel()
        top_idx = np.argpartition(-flat, min(top_k, len(flat) - 1))[:top_k]
        top_idx = top_idx[np.argsort(-flat[top_idx])]

        rows = []
        for idx in top_idx:
            qi, ki = divmod(idx, len(k_cols))
            rows.append({
                "query": q_cols[qi],
                "key": k_cols[ki],
                "attn_score": float(flat[idx]),
            })

        df = pd.DataFrame(rows)
        df["rank"] = range(1, len(df) + 1)
        df.attrs["description"] = label
        results[stream_code] = df

    return results


# ----------------------------------------------------------
# 4. Fold-level pipeline: run inside the CV loop and
#    aggregate across folds
# ----------------------------------------------------------

def attention_analysis_pipeline(
    fusion_model, loader,
    geno_cols, la_cols, env_cols,
    device,
    disabled_streams=(),
    top_k_pool=20,
    top_k_cross=30,
):
    """
    One-call extraction + summarization for a single fold.

    Returns dict:
        "raw"        → output of extract_attention_weights()
        "pool"       → output of summarize_pool_importance()
        "cross"      → output of top_cross_attention_pairs()
        "gate_w"     → numpy array (3,)
        "cols"       → {"geno": [...], "la": [...], "env": [...]}
                       fold-specific column names (needed for heatmaps later)
    """
    raw = extract_attention_weights(fusion_model, loader, device)

    pool = summarize_pool_importance(
        raw, geno_cols, la_cols, env_cols,
        disabled_streams=disabled_streams,
        top_k=top_k_pool,
    )

    cross = top_cross_attention_pairs(
        raw, geno_cols, la_cols, env_cols,
        disabled_streams=disabled_streams,
        top_k=top_k_cross,
    )

    return {
        "raw": raw,
        "pool": pool,
        "cross": cross,
        "gate_w": raw["gate_w"],
        "cols": {
            "geno": list(geno_cols),
            "la": list(la_cols),
            "env": list(env_cols),
        },
    }


def aggregate_attention_across_folds(fold_results, disabled_streams=()):
    """
    Combine attention_analysis_pipeline() outputs from multiple folds.

    Parameters
    ----------
    fold_results : list[dict]
        Each element is the output of attention_analysis_pipeline() for one fold.

    Returns
    -------
    dict with:
        "pool_agg"  → dict[stream] → DataFrame with mean and std of pool_attn
        "cross_agg" → dict[stream] → DataFrame with fold_count and mean attn
        "gate_agg"  → DataFrame (fold × 3 gate weights)
    """
    disabled = set(disabled_streams)

    # ---- Gate weights ----
    gate_rows = []
    for i, fr in enumerate(fold_results):
        gw = fr["gate_w"]
        if gw is not None:
            gate_rows.append({"fold": i + 1,
                              "w_SNP_LA": gw[0], "w_SNP_ENV": gw[1], "w_LA_ENV": gw[2]})
    gate_agg = pd.DataFrame(gate_rows).set_index("fold") if gate_rows else None

    # ---- Pool importance: average across folds ----
    pool_agg = {}
    for stream_code in ["gl", "ge", "le"]:
        if stream_code in disabled:
            continue
        fold_dfs = [fr["pool"][stream_code]
                    for fr in fold_results
                    if stream_code in fr["pool"]]
        if not fold_dfs:
            continue

        # Merge on feature, compute mean/std of pool_attn
        merged = fold_dfs[0][["feature", "pool_attn"]].rename(
            columns={"pool_attn": "attn_f1"})
        for j, df in enumerate(fold_dfs[1:], 2):
            merged = merged.merge(
                df[["feature", "pool_attn"]].rename(
                    columns={"pool_attn": f"attn_f{j}"}),
                on="feature", how="outer")

        attn_cols = [c for c in merged.columns if c.startswith("attn_f")]
        merged["mean_pool_attn"] = merged[attn_cols].mean(axis=1)
        merged["std_pool_attn"] = merged[attn_cols].std(axis=1)
        merged["fold_count"] = merged[attn_cols].notna().sum(axis=1).astype(int)
        merged = (merged[["feature", "mean_pool_attn", "std_pool_attn", "fold_count"]]
                  .sort_values("mean_pool_attn", ascending=False)
                  .reset_index(drop=True))
        merged["rank"] = range(1, len(merged) + 1)
        pool_agg[stream_code] = merged

    # ---- Cross-attention pairs: count how often each pair appears ----
    cross_agg = {}
    for stream_code in ["gl", "ge", "le"]:
        if stream_code in disabled:
            continue
        pair_counts = {}
        for fr in fold_results:
            if stream_code not in fr["cross"]:
                continue
            for _, row in fr["cross"][stream_code].iterrows():
                key = (row["query"], row["key"])
                if key not in pair_counts:
                    pair_counts[key] = {"scores": [], "count": 0}
                pair_counts[key]["scores"].append(row["attn_score"])
                pair_counts[key]["count"] += 1

        if not pair_counts:
            continue

        rows = []
        for (q, k), info in pair_counts.items():
            rows.append({
                "query": q, "key": k,
                "fold_count": info["count"],
                "mean_attn": np.mean(info["scores"]),
                "std_attn": np.std(info["scores"]),
            })
        df = (pd.DataFrame(rows)
              .sort_values(["fold_count", "mean_attn"], ascending=[False, False])
              .reset_index(drop=True))
        df["rank"] = range(1, len(df) + 1)
        cross_agg[stream_code] = df

    return {
        "pool_agg": pool_agg,
        "cross_agg": cross_agg,
        "gate_agg": gate_agg,
    }


# ----------------------------------------------------------
# 5. Printing
# ----------------------------------------------------------

_STREAM_LABEL = {"gl": "G←LA (SNP_LA)", "ge": "G←ENV (SNP_ENV)", "le": "LA←ENV (LA_ENV)"}

def print_attention_summary(agg, disabled_streams=(), top_k_pool=15, top_k_cross=15):
    """Pretty-print the aggregated attention results."""
    disabled = set(disabled_streams)

    # Gate
    if agg["gate_agg"] is not None:
        print("=" * 60)
        print("GATE WEIGHTS (stream-level importance)")
        print("=" * 60)
        g = agg["gate_agg"]
        for col in ["w_SNP_LA", "w_SNP_ENV", "w_LA_ENV"]:
            code = {"w_SNP_LA": "gl", "w_SNP_ENV": "ge", "w_LA_ENV": "le"}[col]
            tag = " [DISABLED]" if code in disabled else ""
            vals = g[col].values
            print(f"  {col:12s}: {vals.mean():.4f} ± {vals.std():.4f}{tag}")
        print()

    # Pool importance
    print("=" * 60)
    print("POOL ATTENTION — which features does the CLS token attend to?")
    print("(higher = model relies more on this feature in this stream)")
    print("=" * 60)
    for stream_code in ["gl", "ge", "le"]:
        if stream_code in disabled or stream_code not in agg["pool_agg"]:
            continue
        df = agg["pool_agg"][stream_code]
        print(f"\n{_STREAM_LABEL[stream_code]} — top {top_k_pool} features")
        print(df.head(top_k_pool)[["rank", "feature", "mean_pool_attn",
                                    "std_pool_attn", "fold_count"]].to_string(index=False))

    # Cross-attention stable pairs
    print()
    print("=" * 60)
    print("CROSS-ATTENTION PAIRS — which query↔key links are strongest?")
    print("(stable = appears in multiple folds)")
    print("=" * 60)
    for stream_code in ["gl", "ge", "le"]:
        if stream_code in disabled or stream_code not in agg["cross_agg"]:
            continue
        df = agg["cross_agg"][stream_code]
        n_folds = agg["gate_agg"].shape[0] if agg["gate_agg"] is not None else 10
        stable = df[df["fold_count"] >= max(2, n_folds // 3)]
        show = stable.head(top_k_cross) if len(stable) > 0 else df.head(top_k_cross)
        label = f"(stable: ≥{max(2, n_folds // 3)} folds)" if len(stable) > 0 else "(top by mean)"
        print(f"\n{_STREAM_LABEL[stream_code]} {label}")
        print(show[["rank", "query", "key", "fold_count",
                     "mean_attn"]].to_string(index=False))


# ----------------------------------------------------------
# 6. Save to CSV
# ----------------------------------------------------------

def save_attention_results(agg, save_dir, prefix="", disabled_streams=()):
    """Save aggregated attention results to CSVs."""
    os.makedirs(save_dir, exist_ok=True)
    disabled = set(disabled_streams)

    if agg["gate_agg"] is not None:
        agg["gate_agg"].to_csv(os.path.join(save_dir, f"{prefix}attn_gate_weights.csv"))

    for stream_code, df in agg["pool_agg"].items():
        if stream_code not in disabled:
            df.to_csv(os.path.join(
                save_dir, f"{prefix}attn_pool_{stream_code}.csv"), index=False)

    for stream_code, df in agg["cross_agg"].items():
        if stream_code not in disabled:
            df.to_csv(os.path.join(
                save_dir, f"{prefix}attn_cross_{stream_code}.csv"), index=False)

    print(f"Attention results saved to {save_dir}/{prefix}attn_*.csv")


# ----------------------------------------------------------
# 7. VISUALIZATIONS
# ----------------------------------------------------------

_STREAM_COLORS = {"gl": "#8b5cf6", "ge": "#10b981", "le": "#f59e0b"}
_MODALITY_COLORS = {"GENO": "#8b5cf6", "LA": "#f59e0b", "SDOH": "#10b981"}


def _short_feature_name(name, max_len=28):
    """Shorten long SNP names for plot labels."""
    s = str(name)
    # strip modality prefix if present
    if ":" in s:
        s = s.split(":", 1)[1]
    if len(s) > max_len:
        return s[:max_len - 2] + ".."
    return s



# 7a. Gate weights

def plot_gate_weights(agg, disabled_streams=(), save_path=None, show=True):
    """
    Bar chart of mean gate weight per stream with fold-level variability.
    Shows how the model distributes importance across streams.
    """
    gate = agg["gate_agg"]
    if gate is None:
        print("No gate weights to plot.")
        return

    disabled = set(disabled_streams)
    cols = ["w_SNP_LA", "w_SNP_ENV", "w_LA_ENV"]
    codes = ["gl", "ge", "le"]
    labels = ["G←LA\n(SNP_LA)", "G←ENV\n(SNP_ENV)", "LA←ENV\n(LA_ENV)"]

    fig, ax = plt.subplots(figsize=(5, 3.5))
    x = np.arange(len(cols))
    means = [gate[c].mean() for c in cols]
    stds = [gate[c].std() for c in cols]
    colors = [_STREAM_COLORS[c] if c not in disabled else "#d1d5db" for c in codes]
    edge_colors = ["#374151" if c not in disabled else "#9ca3af" for c in codes]

    bars = ax.bar(x, means, yerr=stds, width=0.55, color=colors,
                  edgecolor=edge_colors, linewidth=0.8, capsize=4,
                  error_kw={"linewidth": 1.2})

    # Scatter individual fold values
    for i, col in enumerate(cols):
        jitter = np.random.default_rng(42).uniform(-0.12, 0.12, size=len(gate))
        alpha = 0.3 if codes[i] in disabled else 0.6
        ax.scatter(x[i] + jitter, gate[col].values, s=18, color="#374151",
                   alpha=alpha, zorder=3, edgecolors="none")

    # Mark disabled
    for i, code in enumerate(codes):
        if code in disabled:
            ax.text(x[i], means[i] + stds[i] + 0.02, "DISABLED",
                    ha="center", fontsize=7, color="#9ca3af", style="italic")

    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylabel("Gate weight (softmax)", fontsize=9)
    ax.set_title("Stream gate weights across folds", fontsize=10, pad=8)
    ax.set_ylim(0, max(means) + max(stds) + 0.12)
    ax.axhline(1 / 3, color="#9ca3af", ls="--", lw=0.8, alpha=0.5, label="uniform 1/3")
    ax.legend(fontsize=7, loc="upper right")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


# 7b. Pool attention — top features per stream

def plot_pool_attention(agg, disabled_streams=(), top_k=15,
                        save_path=None, show=True):
    """
    Horizontal bar chart per active stream showing which features
    the CLS token attends to most.
    """
    disabled = set(disabled_streams)
    active_streams = [s for s in ["gl", "ge", "le"]
                      if s not in disabled and s in agg["pool_agg"]]

    if not active_streams:
        print("No active pool attention data to plot.")
        return

    n = len(active_streams)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, max(4, top_k * 0.3 + 1)))
    if n == 1:
        axes = [axes]

    for ax, stream_code in zip(axes, active_streams):
        df = agg["pool_agg"][stream_code].head(top_k).iloc[::-1]  # reverse for bottom-up
        labels = [_short_feature_name(f) for f in df["feature"]]
        vals = df["mean_pool_attn"].values
        errs = df["std_pool_attn"].values

        # Color by modality
        # pool_gl/pool_ge attend over genotype tokens, pool_le over ancestry tokens
        bar_colors = [_MODALITY_COLORS["LA" if stream_code == "le" else "GENO"]] * len(df)

        y = np.arange(len(df))
        ax.barh(y, vals, xerr=errs, height=0.65, color=bar_colors,
                edgecolor="#374151", linewidth=0.4, capsize=2,
                error_kw={"linewidth": 0.8, "alpha": 0.6})
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_xlabel("Mean pool attention", fontsize=8)
        ax.set_title(f"{_STREAM_LABEL[stream_code]}\nTop {top_k} features",
                     fontsize=9, pad=6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Fold count annotation on bars
        for j, (v, fc) in enumerate(zip(vals, df["fold_count"].values)):
            ax.text(v + errs[j] * 0.1 + 0.001, y[j],
                    f" {fc}f", va="center", fontsize=6, color="#6b7280")

    # Legend for modality colors
    import matplotlib.patches as mpatches
    legend_handles = [mpatches.Patch(color=_MODALITY_COLORS[m], label=m)
                      for m in ("GENO", "LA")]
    fig.legend(handles=legend_handles, loc="lower center",
               ncol=2, fontsize=8, frameon=False,
               bbox_to_anchor=(0.5, -0.02))

    plt.suptitle("CLS Pool Attention — which features does the model\n"
                 "attend to when summarizing each stream?",
                 fontsize=10, y=1.03)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


# 7c. Cross-attention heatmap — top query×key

def plot_cross_attention_heatmap(attn_out, geno_cols, la_cols, env_cols,
                                 stream_code="gl", top_q=15, top_k_keys=10,
                                 save_path=None, show=True):
    """
    Heatmap of cross-attention weights for ONE stream, trimmed to the
    top query features (by row-sum attention) × top key features
    (by column-sum). Shows which specific query→key links are hot.

    NOTE: This uses a SINGLE fold's raw attention (from attn_out,
    not aggregated). Best used on the last fold or a representative fold.
    """
    _info = {
        "gl": ("cross_gl", geno_cols, la_cols, "Genotype query", "Ancestry key"),
        "ge": ("cross_ge", geno_cols, env_cols, "Genotype query", "SDOH key"),
        "le": ("cross_le", la_cols, env_cols, "Ancestry query", "SDOH key"),
    }

    cross_key, q_cols, k_cols, q_label, k_label = _info[stream_code]
    w = attn_out.get(cross_key)
    if w is None:
        print(f"No cross-attention data for stream '{stream_code}'.")
        return

    # Head-averaged attention matrix
    mat = w.mean(dim=0).numpy()  # (Tq, Tk)

    if mat.shape != (len(q_cols), len(k_cols)):
        print(f"Shape mismatch: {mat.shape} vs ({len(q_cols)}, {len(k_cols)})")
        return

    # Select top queries (highest total outgoing attention)
    q_scores = mat.sum(axis=1)
    top_q_idx = np.argsort(-q_scores)[:top_q]
    # Select top keys (highest total incoming attention)
    k_scores = mat.sum(axis=0)
    top_k_idx = np.argsort(-k_scores)[:top_k_keys]

    sub = mat[np.ix_(top_q_idx, top_k_idx)]
    q_names = [_short_feature_name(q_cols[i], 25) for i in top_q_idx]
    k_names = [_short_feature_name(k_cols[i], 25) for i in top_k_idx]

    fig, ax = plt.subplots(figsize=(max(4, top_k_keys * 0.7 + 2),
                                     max(3, top_q * 0.35 + 1.5)))
    im = ax.imshow(sub, aspect="auto", cmap="YlOrRd")
    ax.set_xticks(range(len(k_names)))
    ax.set_xticklabels(k_names, rotation=45, ha="right", fontsize=7)
    ax.set_yticks(range(len(q_names)))
    ax.set_yticklabels(q_names, fontsize=7)
    ax.set_xlabel(k_label, fontsize=9)
    ax.set_ylabel(q_label, fontsize=9)
    ax.set_title(f"Cross-attention: {_STREAM_LABEL[stream_code]}\n"
                 f"Top {top_q} queries × top {top_k_keys} keys (head-averaged)",
                 fontsize=9, pad=8)
    plt.colorbar(im, ax=ax, shrink=0.7, label="Attention weight")

    # Annotate high cells
    vmax = sub.max()
    for i in range(sub.shape[0]):
        for j in range(sub.shape[1]):
            if sub[i, j] > vmax * 0.6:
                ax.text(j, i, f"{sub[i, j]:.3f}", ha="center", va="center",
                        fontsize=6, color="white" if sub[i, j] > vmax * 0.75 else "#374151")

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


# 7d. Cross-attention pair stability

def plot_cross_pair_stability(agg, disabled_streams=(), top_k=20,
                              min_folds=2, save_path=None, show=True):
    """
    Dot plot showing the most stable cross-attention pairs across folds.
    X = mean attention score, Y = pair label, dot size = fold count.
    Only pairs appearing in >= min_folds are shown.

    """
    disabled = set(disabled_streams)
    active_streams = [s for s in ["gl", "ge", "le"]
                      if s not in disabled and s in agg["cross_agg"]]

    if not active_streams:
        print("No cross-attention pair data to plot.")
        return

    n = len(active_streams)
    fig, axes = plt.subplots(1, n, figsize=(5.5 * n, max(4, top_k * 0.3 + 1)))
    if n == 1:
        axes = [axes]

    for ax, sc in zip(axes, active_streams):
        df = agg["cross_agg"][sc]
        df = df[df["fold_count"] >= min_folds].head(top_k).iloc[::-1]

        if df.empty:
            ax.text(0.5, 0.5, f"No pairs with ≥{min_folds} folds",
                    ha="center", va="center", transform=ax.transAxes,
                    fontsize=9, color="#9ca3af")
            ax.set_title(f"{_STREAM_LABEL[sc]}", fontsize=9)
            continue

        labels = [f"{_short_feature_name(r['query'], 18)} → "
                  f"{_short_feature_name(r['key'], 18)}"
                  for _, r in df.iterrows()]
        y = np.arange(len(df))

        # Size encodes fold count, color encodes stream
        n_folds_max = df["fold_count"].max()
        sizes = 30 + 120 * (df["fold_count"].values / max(n_folds_max, 1))

        ax.scatter(df["mean_attn"].values, y, s=sizes,
                   c=_STREAM_COLORS[sc], alpha=0.75,
                   edgecolors="#374151", linewidths=0.5, zorder=3)

        # Error bars for std
        if "std_attn" in df.columns:
            ax.errorbar(df["mean_attn"].values, y,
                        xerr=df["std_attn"].values,
                        fmt="none", ecolor="#9ca3af", elinewidth=0.8,
                        capsize=2, zorder=2)

        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=6.5)
        ax.set_xlabel("Mean attention", fontsize=8)
        ax.set_title(f"{_STREAM_LABEL[sc]}\nStable pairs (≥{min_folds} folds)",
                     fontsize=9, pad=6)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # Annotate fold counts
        for j, (v, fc) in enumerate(zip(df["mean_attn"].values, df["fold_count"].values)):
            ax.text(v, y[j] + 0.3, f"{fc}f", fontsize=6, color="#6b7280",
                    ha="center")

    plt.suptitle("Cross-Attention Pair Stability\n"
                 "(dot size = fold count, only stable pairs shown)",
                 fontsize=10, y=1.04)
    plt.tight_layout()

    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()


# 7e. Pool vs FA comparison scatter

def plot_pool_vs_fa(agg, q1_df, stream_code, modality_key,
                    top_k=30, save_path=None, show=True):
    """
    Scatter plot comparing pool attention rank vs Feature Ablation rank
    for a single stream/modality. Points in the lower-left are features
    that BOTH methods agree are important.

    Parameters
    ----------
    agg         : output of aggregate_attention_across_folds()
    q1_df       : the Q1 DataFrame for this modality (q1_geno, q1_la, or q1_sdoh)
                  must have columns 'feature' and 'mean_abs'
    stream_code : 'gl', 'ge', or 'le'
    modality_key: just for the title, e.g. "Genotype", "Ancestry"
    """
    if stream_code not in agg["pool_agg"]:
        print(f"No pool data for stream {stream_code}.")
        return

    pool_df = agg["pool_agg"][stream_code].copy()
    pool_df = pool_df.rename(columns={"rank": "pool_rank"})

    # Add FA rank from Q1
    q1 = q1_df.copy()
    q1["fa_rank"] = q1["mean_abs"].rank(ascending=False)

    merged = pool_df.merge(q1[["feature", "fa_rank"]], on="feature", how="inner")

    if merged.empty:
        print(f"No overlapping features between pool attention and Q1 for {stream_code}.")
        return

    # Take top K by either method
    merged = merged[
        (merged["pool_rank"] <= top_k) | (merged["fa_rank"] <= top_k)
    ].copy()

    fig, ax = plt.subplots(figsize=(5.5, 5))

    ax.scatter(merged["fa_rank"], merged["pool_rank"],
               s=40, c=_STREAM_COLORS[stream_code], alpha=0.65,
               edgecolors="#374151", linewidths=0.5)

    # Label features in the "both agree" quadrant (top-K in both)
    agree_mask = (merged["pool_rank"] <= top_k // 2) & (merged["fa_rank"] <= top_k // 2)
    for _, row in merged[agree_mask].iterrows():
        ax.annotate(_short_feature_name(row["feature"], 20),
                    (row["fa_rank"], row["pool_rank"]),
                    fontsize=6, alpha=0.8,
                    xytext=(4, 4), textcoords="offset points")

    # Diagonal reference
    lim = max(merged["fa_rank"].max(), merged["pool_rank"].max()) + 2
    ax.plot([0, lim], [0, lim], ls="--", color="#d1d5db", lw=0.8, zorder=0)

    # Quadrant shading
    mid = top_k // 2
    ax.axvspan(0, mid, ymin=0, ymax=mid / lim, alpha=0.06, color="#10b981", zorder=0)
    ax.text(mid * 0.35, mid * 0.35, "Both agree\nimportant",
            fontsize=7, color="#10b981", ha="center", va="center", alpha=0.7)

    ax.set_xlabel("Feature Ablation rank (lower = more important)", fontsize=9)
    ax.set_ylabel("Pool attention rank (lower = more attended)", fontsize=9)
    ax.set_title(f"Pool Attention vs Feature Ablation — {modality_key}\n"
                 f"Stream: {_STREAM_LABEL[stream_code]}", fontsize=9, pad=8)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_xlim(0, lim)
    ax.set_ylim(0, lim)
    ax.invert_xaxis()
    ax.invert_yaxis()

    # Spearman correlation
    from scipy.stats import spearmanr
    rho, pval = spearmanr(merged["fa_rank"], merged["pool_rank"])
    ax.text(0.97, 0.03, f"Spearman ρ = {rho:.3f}\np = {pval:.2e}",
            transform=ax.transAxes, fontsize=7, ha="right", va="bottom",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#d1d5db", alpha=0.8))

    plt.tight_layout()
    if save_path:
        os.makedirs(os.path.dirname(save_path) or ".", exist_ok=True)
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    if show:
        plt.show()
    plt.close()

    return rho, pval


# 7f. Full dashboard — one call for all plots

def plot_attention_dashboard(agg, disabled_streams=(),
                             all_attn_results=None,
                             geno_cols=None, la_cols=None, env_cols=None,
                             q1_geno=None, q1_la=None, q1_sdoh=None,
                             save_dir=None, prefix="", show=True):
    """
    Generate all meaningful attention plots with one call.

    Call this after the Q1 tables have been built.

    Parameters
    ----------
    agg                   : output of aggregate_attention_across_folds()
    disabled_streams      : tuple of disabled stream codes
    all_attn_results      : list of per-fold attention_analysis_pipeline() outputs.
                            The LAST fold is used for cross-attention heatmaps.
                            If None, heatmaps are skipped.
    geno_cols, la_cols, env_cols :
                            Feature name lists for heatmaps. The function tries
                            three sources in order:
                              1) all_attn_results[-1]["cols"]
                              2) these explicit parameters
                              3) skip heatmaps if neither available
    q1_geno, q1_la, q1_sdoh : Q1 DataFrames. If provided,
                               pool-vs-FA scatter plots are generated.
                               Pass None to skip those plots.
    save_dir              : if provided, all plots saved here
    prefix                : filename prefix (e.g. "2wise_no_gl_")
    """
    disabled = set(disabled_streams)

    def _sp(name):
        return os.path.join(save_dir, f"{prefix}{name}") if save_dir else None

    # 1. Gate weights
    plot_gate_weights(agg, disabled_streams=disabled_streams,
                      save_path=_sp("attn_gate_weights.png"), show=show)

    # 2. Pool attention bars
    plot_pool_attention(agg, disabled_streams=disabled_streams, top_k=15,
                        save_path=_sp("attn_pool_importance.png"), show=show)

    # 3. Cross-attention pair stability
    n_folds = agg["gate_agg"].shape[0] if agg["gate_agg"] is not None else 10
    plot_cross_pair_stability(agg, disabled_streams=disabled_streams,
                              top_k=20, min_folds=max(2, n_folds // 3),
                              save_path=_sp("attn_cross_pair_stability.png"),
                              show=show)

    # 4. Cross-attention heatmaps — resolve column names
    _gc = _lc = _ec = None
    if all_attn_results is not None and len(all_attn_results) > 0:
        last_fold = all_attn_results[-1]
        attn_out_raw = last_fold["raw"]

        # Try stored cols first, then explicit params
        if "cols" in last_fold:
            _gc = last_fold["cols"]["geno"]
            _lc = last_fold["cols"]["la"]
            _ec = last_fold["cols"]["env"]
        elif all(x is not None for x in [geno_cols, la_cols, env_cols]):
            _gc, _lc, _ec = geno_cols, la_cols, env_cols
        else:
            print("  Skipping heatmaps: no column names available. "
                  "Pass geno_cols, la_cols and env_cols.")

        if _gc is not None:
            for sc in ["gl", "ge", "le"]:
                if sc in disabled:
                    continue
                plot_cross_attention_heatmap(
                    attn_out_raw, _gc, _lc, _ec,
                    stream_code=sc, top_q=15, top_k_keys=10,
                    save_path=_sp(f"attn_heatmap_{sc}.png"), show=show)

    # 5. Pool vs FA comparison (only if Q1 data provided)
    _q1_map = {
        "gl": (q1_geno, "Genotype"),
        "ge": (q1_geno, "Genotype"),
        "le": (q1_la,   "Ancestry"),
    }
    for sc in ["gl", "ge", "le"]:
        if sc in disabled:
            continue
        q1, mod_name = _q1_map[sc]
        if q1 is not None and "feature" in q1.columns and "mean_abs" in q1.columns:
            plot_pool_vs_fa(agg, q1, stream_code=sc, modality_key=mod_name,
                            save_path=_sp(f"attn_pool_vs_fa_{sc}.png"), show=show)

    if save_dir:
        print(f"\nAll attention plots saved to {save_dir}/{prefix}attn_*.png")
