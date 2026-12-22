"""Leakage-controlled evaluation harness for Fraudulent Job Posting Classifier.

Implements:
- Exact-text deduplication
- StratifiedGroupKFold grouped by company_profile (empty profiles get unique groups)
- Optional TF-IDF cosine > 0.90 near-duplicate group merging (connected components)
- Repeated CV over seeds (42, 123, 2026)
- Pooled out-of-fold metrics with company-group bootstrap 95% CIs
- Paired LinearSVC minus LogisticRegression differences on identical resamples
- Probability calibration (Brier score vs constant-prior reference)
- Metadata ablation (text-only vs full features)
- Train-only chi2 red-flag mining inside each fold
- Fast --smoke mode for CI (uses synthetic data when CSV is absent)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from imblearn.over_sampling import RandomOverSampler
from scipy import sparse
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
from sklearn.feature_selection import chi2
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    balanced_accuracy_score,
    brier_score_loss,
    confusion_matrix,
    f1_score,
    matthews_corrcoef,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MaxAbsScaler, OneHotEncoder
from sklearn.svm import LinearSVC

from model import DATA_PATH, load_data, preprocess_dataframe

DEFAULT_SEEDS = (42, 123, 2026)
CAT_COLS = [
    "employment_type",
    "required_experience",
    "required_education",
    "industry",
    "function",
]
NUM_COLS = [
    "has_company_logo",
    "has_questions",
    "telecommuting",
    "desc_len",
    "req_len",
    "profile_len",
    "benefits_len",
]


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest().upper()


def deduplicate_exact(df: pd.DataFrame) -> pd.DataFrame:
    """Drop rows with duplicate stripped text_all, preserving first occurrence."""
    key = df["text_all"].fillna("").astype(str).str.strip()
    mask = ~key.duplicated(keep="first")
    return df.loc[mask].reset_index(drop=True)


def assign_company_groups(df: pd.DataFrame) -> np.ndarray:
    """Group by normalized company_profile; empty/blank profiles get unique groups."""
    groups = []
    for idx, val in enumerate(df["company_profile"].fillna("").astype(str)):
        norm = " ".join(val.lower().split())
        if not norm:
            groups.append(f"__empty_{idx}")
        else:
            groups.append(f"co_{hashlib.sha1(norm.encode('utf-8')).hexdigest()[:16]}")
    return np.asarray(groups, dtype=object)


class _UnionFind:
    def __init__(self, n: int) -> None:
        self.parent = list(range(n))

    def find(self, x: int) -> int:
        while self.parent[x] != x:
            self.parent[x] = self.parent[self.parent[x]]
            x = self.parent[x]
        return x

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.parent[rb] = ra


def merge_neardup_groups(
    df: pd.DataFrame,
    base_groups: np.ndarray,
    threshold: float = 0.90,
    max_features: int = 10000,
    chunk_size: int = 250,
) -> tuple[np.ndarray, dict[str, int]]:
    """Merge company groups connected by TF-IDF cosine similarity > threshold.

    Uses chunked sparse matrix multiplication to bound peak memory usage.
    """
    unique_base, group_ids = np.unique(base_groups, return_inverse=True)
    uf = _UnionFind(len(unique_base))

    texts = df["text_all"].fillna("").astype(str).tolist()
    vec = TfidfVectorizer(stop_words="english", max_features=max_features)
    X_tfidf = vec.fit_transform(texts)
    X_tfidf_t = X_tfidf.T.tocsr()

    n = X_tfidf.shape[0]
    n_edges = 0
    for start in range(0, n, chunk_size):
        end = min(start + chunk_size, n)
        sim = X_tfidf[start:end].dot(X_tfidf_t)
        coo = sim.tocoo()
        global_rows = start + coo.row
        mask = (coo.col > global_rows) & (coo.data > threshold)
        for global_r, global_c in zip(global_rows[mask], coo.col[mask]):
            n_edges += 1
            uf.union(int(group_ids[int(global_r)]), int(group_ids[int(global_c)]))

    roots = np.asarray([uf.find(int(g)) for g in group_ids], dtype=np.int64)
    merged_unique, merged_ids = np.unique(roots, return_inverse=True)
    merged_groups = np.asarray([f"nd_{i}" for i in merged_ids], dtype=object)

    stats = {
        "threshold": threshold,
        "edges_above_threshold": int(n_edges),
        "groups_before": int(len(unique_base)),
        "groups_after": int(len(merged_unique)),
    }
    return merged_groups, stats


def _identity(x: Any) -> Any:
    return x


def _pretokenize_series(texts: pd.Series) -> list[list[str]]:
    """Stateless per-row tokenization identical to TfidfVectorizer(stop_words='english').

    Applies only regex splitting and the fixed English stopword list per row;
    no cross-row statistics or labels are accessed.
    """
    analyzer = TfidfVectorizer(stop_words="english").build_analyzer()
    return [analyzer(t) for t in texts.fillna("").astype(str).tolist()]


def build_classifier(
    model_name: str,
    cat_cols: list[str],
    num_cols: list[str],
    seed: int,
    text_only: bool = False,
    pretokenized: bool = False,
) -> Pipeline:
    text_col = "_tokens" if pretokenized else "text_all"
    vec = (
        TfidfVectorizer(analyzer=_identity, max_features=10000)
        if pretokenized
        else TfidfVectorizer(stop_words="english", max_features=10000)
    )
    transformers: list[tuple[str, Any, Any]] = [("text", vec, text_col)]
    if not text_only:
        transformers.append(("categorical", OneHotEncoder(handle_unknown="ignore"), cat_cols))
        num_transformer: Any = (
            MaxAbsScaler() if model_name in {"logreg", "svc_balanced"} else "passthrough"
        )
        transformers.append(("numeric", num_transformer, num_cols))

    preprocessor = ColumnTransformer(transformers=transformers)
    if model_name == "svc":
        clf = LinearSVC(random_state=seed)
    elif model_name == "svc_balanced":
        clf = LinearSVC(class_weight="balanced", random_state=seed)
    elif model_name == "logreg":
        clf = LogisticRegression(
            class_weight="balanced", solver="lbfgs", max_iter=1000, random_state=seed
        )
    else:
        raise ValueError(f"Unknown model_name: {model_name}")

    return Pipeline([("preprocess", preprocessor), ("clf", clf)])


def assert_disjoint_groups(
    groups: np.ndarray, train_idx: np.ndarray, val_idx: np.ndarray
) -> None:
    """Hard leakage guard: fail if any company/near-dup group spans train and val."""
    overlap = set(groups[train_idx]).intersection(set(groups[val_idx]))
    if overlap:
        raise AssertionError(
            f"Group leakage detected: {len(overlap)} overlapping groups across train/val split"
        )


def mine_red_flags_from_split(
    texts: pd.Series, labels: pd.Series, top_n: int = 50
) -> list[str]:
    """Fit CountVectorizer + chi2 strictly on the provided training split."""
    if len(set(labels.tolist())) < 2:
        return []
    vec = CountVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=min(5, max(1, len(texts) // 20)),
    )
    X_vec = vec.fit_transform(texts.fillna("").astype(str))
    scores, _ = chi2(X_vec, labels)
    scores = np.nan_to_num(scores, nan=-1.0)
    names = vec.get_feature_names_out()
    top_idx = np.argsort(scores)[::-1][:top_n]
    return [str(names[i]) for i in top_idx]


def compute_binary_metrics(
    y_true: np.ndarray, y_pred: np.ndarray, y_score: np.ndarray
) -> dict[str, Any]:
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()
    total = int(tn + fp + fn + tp)
    pos_rate = float(np.mean(y_true))
    maj_acc = float(max(pos_rate, 1.0 - pos_rate))
    specificity = float(tn / (tn + fp)) if (tn + fp) > 0 else 0.0
    pr_auc = float(average_precision_score(y_true, y_score)) if pos_rate > 0 else 0.0
    roc_auc = (
        float(roc_auc_score(y_true, y_score))
        if 0.0 < pos_rate < 1.0
        else 0.5
    )
    return {
        "accuracy": round(float(accuracy_score(y_true, y_pred)), 4),
        "majority_accuracy": round(maj_acc, 4),
        "balanced_accuracy": round(float(balanced_accuracy_score(y_true, y_pred)), 4),
        "precision": round(float(precision_score(y_true, y_pred, zero_division=0)), 4),
        "recall": round(float(recall_score(y_true, y_pred, zero_division=0)), 4),
        "f1": round(float(f1_score(y_true, y_pred, zero_division=0)), 4),
        "f1_macro": round(float(f1_score(y_true, y_pred, average="macro", zero_division=0)), 4),
        "specificity": round(specificity, 4),
        "mcc": round(float(matthews_corrcoef(y_true, y_pred)), 4),
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "confusion_matrix": {
            "tp": int(tp),
            "fp": int(fp),
            "tn": int(tn),
            "fn": int(fn),
            "total": total,
        },
    }


def _bootstrap_ci(values: list[float]) -> list[float]:
    arr = np.asarray(values, dtype=np.float64)
    if len(arr) == 0:
        return [0.0, 0.0]
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return [round(float(lo), 4), round(float(hi), 4)]


def cluster_bootstrap_pooled_oof(
    y_true_rep: np.ndarray,
    svc_pred_rep: np.ndarray,
    svc_score_rep: np.ndarray,
    lr_pred_rep: np.ndarray,
    lr_score_rep: np.ndarray,
    groups: np.ndarray,
    n_reps: int = 1000,
    seed: int = 42,
    ordinary: bool = False,
) -> dict[str, Any]:
    """Bootstrap CIs across unique rows (ordinary) or unique groups (cluster).

    Arrays have shape (n_seeds, n_rows). Each resample draws groups (or rows)
    once and pools ALL seed predictions for those selected groups/rows so
    cross-seed dependence is never treated as extra independent samples.
    """
    n_seeds, n_rows = y_true_rep.shape
    rng = np.random.default_rng(seed)

    if ordinary:
        cluster_rows = [np.array([i], dtype=np.int64) for i in range(n_rows)]
    else:
        buckets: dict[Any, list[int]] = defaultdict(list)
        for i, g in enumerate(groups):
            buckets[g].append(i)
        cluster_rows = [np.asarray(idxs, dtype=np.int64) for idxs in buckets.values()]

    n_clusters = len(cluster_rows)
    cluster_lengths = np.asarray([len(c) for c in cluster_rows], dtype=np.int64)
    flat_idx = np.concatenate(cluster_rows)
    offsets = np.zeros(n_clusters + 1, dtype=np.int64)
    np.cumsum(cluster_lengths, out=offsets[1:])

    # Precompute per-cluster sufficient statistics for fast exact confusion counts
    y0 = y_true_rep[0]
    svc_tp_c = np.zeros(n_clusters, dtype=np.int64)
    svc_fp_c = np.zeros(n_clusters, dtype=np.int64)
    svc_tn_c = np.zeros(n_clusters, dtype=np.int64)
    svc_fn_c = np.zeros(n_clusters, dtype=np.int64)
    lr_tp_c = np.zeros(n_clusters, dtype=np.int64)
    lr_fp_c = np.zeros(n_clusters, dtype=np.int64)
    lr_tn_c = np.zeros(n_clusters, dtype=np.int64)
    lr_fn_c = np.zeros(n_clusters, dtype=np.int64)

    for cid, idxs in enumerate(cluster_rows):
        yy = y_true_rep[:, idxs]
        sp = svc_pred_rep[:, idxs]
        lp = lr_pred_rep[:, idxs]
        svc_tp_c[cid] = int(np.sum((yy == 1) & (sp == 1)))
        svc_fp_c[cid] = int(np.sum((yy == 0) & (sp == 1)))
        svc_tn_c[cid] = int(np.sum((yy == 0) & (sp == 0)))
        svc_fn_c[cid] = int(np.sum((yy == 1) & (sp == 0)))
        lr_tp_c[cid] = int(np.sum((yy == 1) & (lp == 1)))
        lr_fp_c[cid] = int(np.sum((yy == 0) & (lp == 1)))
        lr_tn_c[cid] = int(np.sum((yy == 0) & (lp == 0)))
        lr_fn_c[cid] = int(np.sum((yy == 1) & (lp == 0)))

    svc_pr_aucs: list[float] = []
    lr_pr_aucs: list[float] = []
    diff_pr_aucs: list[float] = []
    diff_f1s: list[float] = []
    svc_precs: list[float] = []
    svc_recs: list[float] = []
    svc_f1s: list[float] = []
    svc_specs: list[float] = []
    lr_precs: list[float] = []
    lr_recs: list[float] = []
    lr_f1s: list[float] = []
    lr_specs: list[float] = []

    y_flat_all = y_true_rep.reshape(-1)
    svc_score_all = svc_score_rep.reshape(-1)
    lr_score_all = lr_score_rep.reshape(-1)

    for _ in range(n_reps):
        drawn = rng.integers(0, n_clusters, size=n_clusters)
        weights_c = np.bincount(drawn, minlength=n_clusters)

        # Confusion metrics from cluster weights (exact, O(n_clusters))
        stp = int(np.dot(weights_c, svc_tp_c))
        sfp = int(np.dot(weights_c, svc_fp_c))
        stn = int(np.dot(weights_c, svc_tn_c))
        sfn = int(np.dot(weights_c, svc_fn_c))
        sp_val = stp / (stp + sfp) if (stp + sfp) > 0 else 0.0
        sr_val = stp / (stp + sfn) if (stp + sfn) > 0 else 0.0
        sf1_val = (2 * stp) / (2 * stp + sfp + sfn) if (2 * stp + sfp + sfn) > 0 else 0.0
        sspec_val = stn / (stn + sfp) if (stn + sfp) > 0 else 0.0

        ltp = int(np.dot(weights_c, lr_tp_c))
        lfp = int(np.dot(weights_c, lr_fp_c))
        ltn = int(np.dot(weights_c, lr_tn_c))
        lfn = int(np.dot(weights_c, lr_fn_c))
        lp_val = ltp / (ltp + lfp) if (ltp + lfp) > 0 else 0.0
        lr_val = ltp / (ltp + lfn) if (ltp + lfn) > 0 else 0.0
        lf1_val = (2 * ltp) / (2 * ltp + lfp + lfn) if (2 * ltp + lfp + lfn) > 0 else 0.0
        lspec_val = ltn / (ltn + lfp) if (ltn + lfp) > 0 else 0.0

        svc_precs.append(sp_val)
        svc_recs.append(sr_val)
        svc_f1s.append(sf1_val)
        svc_specs.append(sspec_val)
        lr_precs.append(lp_val)
        lr_recs.append(lr_val)
        lr_f1s.append(lf1_val)
        lr_specs.append(lspec_val)
        diff_f1s.append(sf1_val - lf1_val)

        # Sample weights for PR-AUC (avoids duplicating arrays)
        if stp + sfn == 0:
            continue
        row_w = np.empty(n_rows, dtype=np.int64)
        row_w[flat_idx] = np.repeat(weights_c, cluster_lengths)
        if n_seeds == 1:
            w_all = row_w
        else:
            w_all = np.tile(row_w, n_seeds)
        nz = w_all > 0
        s_ap = float(
            average_precision_score(
                y_flat_all[nz], svc_score_all[nz], sample_weight=w_all[nz]
            )
        )
        l_ap = float(
            average_precision_score(
                y_flat_all[nz], lr_score_all[nz], sample_weight=w_all[nz]
            )
        )
        svc_pr_aucs.append(s_ap)
        lr_pr_aucs.append(l_ap)
        diff_pr_aucs.append(s_ap - l_ap)

    return {
        "method": "ordinary_bootstrap" if ordinary else "company_group_bootstrap",
        "n_reps": n_reps,
        "n_clusters": n_clusters,
        "svc": {
            "pr_auc_ci95": _bootstrap_ci(svc_pr_aucs),
            "precision_ci95": _bootstrap_ci(svc_precs),
            "recall_ci95": _bootstrap_ci(svc_recs),
            "f1_ci95": _bootstrap_ci(svc_f1s),
            "specificity_ci95": _bootstrap_ci(svc_specs),
        },
        "logreg": {
            "pr_auc_ci95": _bootstrap_ci(lr_pr_aucs),
            "precision_ci95": _bootstrap_ci(lr_precs),
            "recall_ci95": _bootstrap_ci(lr_recs),
            "f1_ci95": _bootstrap_ci(lr_f1s),
            "specificity_ci95": _bootstrap_ci(lr_specs),
        },
        "paired_svc_minus_logreg": {
            "pr_auc_ci95": _bootstrap_ci(diff_pr_aucs),
            "f1_ci95": _bootstrap_ci(diff_f1s),
        },
    }


def evaluate_stage(
    name: str,
    df: pd.DataFrame,
    groups: np.ndarray | None,
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    n_splits: int = 5,
    n_boot: int = 1000,
    text_only: bool = False,
    mine_flags_in_fold: bool = False,
    compute_calibration: bool = False,
) -> dict[str, Any]:
    """Run repeated CV for one evaluation stage and return structured metrics."""
    y = df["fraudulent"].astype(int).to_numpy()
    use_pretok = "_tokens" in df.columns
    text_col = "_tokens" if use_pretok else "text_all"
    feature_cols = [text_col] if text_only else ([text_col] + CAT_COLS + NUM_COLS)
    X = df[feature_cols]
    n_rows = len(df)
    n_seeds = len(seeds)

    y_true_rep = np.zeros((n_seeds, n_rows), dtype=np.int64)
    svc_pred_rep = np.zeros((n_seeds, n_rows), dtype=np.int64)
    svc_score_rep = np.zeros((n_seeds, n_rows), dtype=np.float64)
    lr_pred_rep = np.zeros((n_seeds, n_rows), dtype=np.int64)
    lr_score_rep = np.zeros((n_seeds, n_rows), dtype=np.float64)

    svc_fold_pr_aucs: list[float] = []
    lr_fold_pr_aucs: list[float] = []
    cal_svc_oof = np.zeros(n_rows, dtype=np.float64) if compute_calibration else None
    cal_lr_oof = np.zeros(n_rows, dtype=np.float64) if compute_calibration else None
    uncal_lr_oof = np.zeros(n_rows, dtype=np.float64) if compute_calibration else None
    fold_flag_counts: list[int] = []

    for s_idx, seed in enumerate(seeds):
        if groups is not None:
            splitter = StratifiedGroupKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            splits = list(splitter.split(X, y, groups))
        else:
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
            splits = list(splitter.split(X, y))

        y_true_rep[s_idx] = y
        for train_idx, val_idx in splits:
            if groups is not None:
                assert_disjoint_groups(groups, train_idx, val_idx)

            X_tr, y_tr = X.iloc[train_idx], y[train_idx]
            X_va, y_va = X.iloc[val_idx], y[val_idx]

            # Project model: RandomOverSampler inside training fold only + LinearSVC
            ros = RandomOverSampler(random_state=seed)
            X_tr_res, y_tr_res = ros.fit_resample(X_tr, y_tr)
            svc = build_classifier(
                "svc", CAT_COLS, NUM_COLS, seed, text_only=text_only, pretokenized=use_pretok
            )
            svc.fit(X_tr_res, y_tr_res)
            s_scores = svc.decision_function(X_va)
            s_preds = svc.predict(X_va)
            svc_score_rep[s_idx, val_idx] = s_scores
            svc_pred_rep[s_idx, val_idx] = s_preds
            svc_fold_pr_aucs.append(float(average_precision_score(y_va, s_scores)))
            del svc

            # Baseline: TF-IDF + LogisticRegression (class_weight='balanced')
            lr = build_classifier(
                "logreg", CAT_COLS, NUM_COLS, seed, text_only=text_only, pretokenized=use_pretok
            )
            lr.fit(X_tr, y_tr)
            l_scores = lr.predict_proba(X_va)[:, 1]
            l_preds = lr.predict(X_va)
            lr_score_rep[s_idx, val_idx] = l_scores
            lr_pred_rep[s_idx, val_idx] = l_preds
            lr_fold_pr_aucs.append(float(average_precision_score(y_va, l_scores)))
            del lr

            # Fold-wise train-only chi2 red-flag mining (FD-02 audit proof)
            if mine_flags_in_fold and s_idx == 0:
                terms = mine_red_flags_from_split(
                    df["text_all"].iloc[train_idx], pd.Series(y_tr), top_n=50
                )
                fold_flag_counts.append(len(terms))

            # Calibration check on seed 0 (true prior, no oversampling inside calibration)
            if compute_calibration and s_idx == 0:
                assert cal_svc_oof is not None and cal_lr_oof is not None and uncal_lr_oof is not None
                uncal_lr_oof[val_idx] = l_scores
                cal_svc = CalibratedClassifierCV(
                    estimator=build_classifier(
                        "svc_balanced",
                        CAT_COLS,
                        NUM_COLS,
                        seed,
                        text_only=text_only,
                        pretokenized=use_pretok,
                    ),
                    method="sigmoid",
                    cv=3,
                )
                cal_svc.fit(X_tr, y_tr)
                cal_svc_oof[val_idx] = cal_svc.predict_proba(X_va)[:, 1]
                del cal_svc

                cal_lr = CalibratedClassifierCV(
                    estimator=build_classifier(
                        "logreg",
                        CAT_COLS,
                        NUM_COLS,
                        seed,
                        text_only=text_only,
                        pretokenized=use_pretok,
                    ),
                    method="sigmoid",
                    cv=3,
                )
                cal_lr.fit(X_tr, y_tr)
                cal_lr_oof[val_idx] = cal_lr.predict_proba(X_va)[:, 1]
                del cal_lr

        print(f"  stage={name} seed={seed} done", flush=True)

    y_flat = y_true_rep.reshape(-1)
    svc_metrics = compute_binary_metrics(y_flat, svc_pred_rep.reshape(-1), svc_score_rep.reshape(-1))
    lr_metrics = compute_binary_metrics(y_flat, lr_pred_rep.reshape(-1), lr_score_rep.reshape(-1))
    maj_pred = np.zeros_like(y_flat)
    maj_metrics = compute_binary_metrics(y_flat, maj_pred, np.zeros_like(y_flat, dtype=np.float64))

    svc_metrics["fold_mean_pr_auc"] = round(float(np.mean(svc_fold_pr_aucs)), 4)
    lr_metrics["fold_mean_pr_auc"] = round(float(np.mean(lr_fold_pr_aucs)), 4)

    boot = cluster_bootstrap_pooled_oof(
        y_true_rep=y_true_rep,
        svc_pred_rep=svc_pred_rep,
        svc_score_rep=svc_score_rep,
        lr_pred_rep=lr_pred_rep,
        lr_score_rep=lr_score_rep,
        groups=groups if groups is not None else np.arange(n_rows, dtype=object),
        n_reps=n_boot,
        seed=seeds[0],
        ordinary=(groups is None),
    )

    result: dict[str, Any] = {
        "stage": name,
        "n_unique_rows": int(n_rows),
        "n_repetitions": int(n_seeds),
        "n_display": f"{n_rows:,} unique rows x {n_seeds} repetitions",
        "fraud_rate": round(float(np.mean(y)), 4),
        "grouped": groups is not None,
        "text_only": text_only,
        "seeds": list(seeds),
        "n_splits": int(n_splits),
        "svc": svc_metrics,
        "logreg": lr_metrics,
        "majority_baseline": maj_metrics,
        "paired_svc_minus_logreg": {
            "pr_auc_diff": round(float(svc_metrics["pr_auc"] - lr_metrics["pr_auc"]), 4),
            "pr_auc_ci95": boot["paired_svc_minus_logreg"]["pr_auc_ci95"],
            "f1_diff": round(float(svc_metrics["f1"] - lr_metrics["f1"]), 4),
            "f1_ci95": boot["paired_svc_minus_logreg"]["f1_ci95"],
        },
        "bootstrap": boot,
    }

    if mine_flags_in_fold:
        result["train_only_chi2_fold_term_counts"] = fold_flag_counts

    if compute_calibration:
        assert cal_svc_oof is not None and cal_lr_oof is not None and uncal_lr_oof is not None
        p = float(np.mean(y))
        result["calibration_seed0"] = {
            "seed": int(seeds[0]),
            "constant_prior_brier": round(p * (1.0 - p), 5),
            "calibrated_svc_sigmoid_cv3_brier": round(float(brier_score_loss(y, cal_svc_oof)), 5),
            "calibrated_logreg_sigmoid_cv3_brier": round(float(brier_score_loss(y, cal_lr_oof)), 5),
            "uncalibrated_balanced_logreg_brier": round(float(brier_score_loss(y, uncal_lr_oof)), 5),
            "calibrated_svc_pr_auc": round(float(average_precision_score(y, cal_svc_oof)), 4),
            "note": "Calibrated models fit Platt sigmoid (cv=3) on true class priors inside each training fold.",
        }

    return result


def make_synthetic_smoke_df(n_rows: int = 240, seed: int = 42) -> pd.DataFrame:
    """Create a tiny synthetic dataframe strictly for CI smoke checks."""
    rng = np.random.default_rng(seed)
    fraud_themes = [
        ("Data Entry Clerk", "Earn fast weekly payouts typing invoices at home with no interview required", "No experience needed", "Instant bonus"),
        ("Remote Payroll Assistant", "Forward wire transfers locally and retain ten percent commission daily", "Bank account access", "Weekly stipend"),
        ("Mystery Shopper Agent", "Evaluate retail gift cards and submit receipt codes via email immediately", "Smartphone only", "Free vouchers"),
        ("Online Reshipping Coordinator", "Receive international parcels at home and reship labels same business day", "Printer and scanner", "Per parcel cash"),
        ("Crypto Account Moderator", "Manage wallet deposit confirmations for overseas clients flexible hours", "Telegram app", "High payout"),
        ("Virtual Concierge Trainee", "Purchase equipment from approved vendor using mailed cashier check advance", "Basic computer skills", "Signing reward"),
    ]
    legit_themes = [
        ("Software Engineer", "Build backend Python REST APIs and PostgreSQL queries with CI pipelines", "Python SQL git", "Health insurance"),
        ("Product Designer", "Design mobile workflows in Figma conduct usability studies and ship tokens", "Figma UX research", "Paid leave"),
        ("Mechanical Engineer", "Develop CAD assemblies thermal simulations and manufacturing tolerance specs", "SolidWorks FEA", "Retirement match"),
        ("Clinical Nurse", "Provide inpatient care administer medications and coordinate discharge plans", "RN license BLS", "Tuition aid"),
        ("Financial Analyst", "Prepare quarterly variance forecasts budget models and board presentations", "Excel GAAP modeling", "Dental vision"),
        ("Store Manager", "Oversee daily retail scheduling inventory audits and customer service standards", "Retail leadership", "Employee discount"),
    ]
    rows = []
    for i in range(n_rows):
        is_fraud = int(i % 10 == 0)
        theme_idx = (i // 10) % 6 if is_fraud else i % 6
        title, desc, req, ben = fraud_themes[theme_idx] if is_fraud else legit_themes[theme_idx]
        comp = f"Org_{i // 4}" if i % 5 != 0 else ""
        rows.append(
            {
                "title": f"{title} {i % 3}",
                "description": f"{desc} unit {i} division {i % 7}",
                "requirements": req,
                "company_profile": f"Established firm profile {comp} sector {i % 8}" if comp else "",
                "benefits": ben,
                "employment_type": "Part-time" if is_fraud else "Full-time",
                "required_experience": "Entry level" if is_fraud else "Mid-Senior level",
                "required_education": "Unknown" if is_fraud else "Bachelor's Degree",
                "industry": "Unknown" if is_fraud else "Computer Software",
                "function": "Administrative" if is_fraud else "Engineering",
                "has_company_logo": 0 if is_fraud else int(rng.random() > 0.2),
                "has_questions": int(rng.random() > 0.5),
                "telecommuting": is_fraud,
                "fraudulent": is_fraud,
            }
        )
    return preprocess_dataframe(pd.DataFrame(rows))


def render_evaluation_markdown(report: dict[str, Any]) -> str:
    lines = [
        "# Evaluation Report",
        "",
        f"> Generated automatically by `evaluate.py` on `{report['generated_at']}`.",
        f"> Mode: `{report['mode']}` | Dataset SHA-256: `{report['dataset_sha256']}`",
        "",
    ]
    if report["mode"] == "smoke":
        lines.extend(
            [
                "> **Note:** Smoke mode verifies evaluation pipeline execution only. "
                "Do not cite smoke metrics as model performance.",
                "",
            ]
        )

    lines.extend(
        [
            "## Leakage Chain (Pooled Out-of-Fold Metrics)",
            "",
            "| Stage | n | Grouped | SVC PR-AUC (95% CI) | Fold-Mean | LogReg PR-AUC | Paired SVC-LogReg (95% CI) | Acc (Majority) | P / R / F1 / Spec |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )
    for st in report["stages"]:
        svc = st["svc"]
        lr = st["logreg"]
        pdiff = st["paired_svc_minus_logreg"]
        sci = st["bootstrap"]["svc"]["pr_auc_ci95"]
        lines.append(
            f"| `{st['stage']}` | {st['n_display']} | {st['grouped']} | "
            f"**{svc['pr_auc']:.4f}** `[{sci[0]:.4f}, {sci[1]:.4f}]` | {svc['fold_mean_pr_auc']:.4f} | "
            f"{lr['pr_auc']:.4f} | `{pdiff['pr_auc_diff']:+.4f}` `[{pdiff['pr_auc_ci95'][0]:+.4f}, {pdiff['pr_auc_ci95'][1]:+.4f}]` | "
            f"{svc['accuracy']:.4f} ({svc['majority_accuracy']:.4f}) | "
            f"{svc['precision']:.4f} / {svc['recall']:.4f} / {svc['f1']:.4f} / {svc['specificity']:.4f} |"
        )

    lines.extend(["", "## Pooled Confusion Matrices (Across All Repetitions)", ""])
    lines.append("| Stage | Model | TP | FP | TN | FN | Total |")
    lines.append("|---|---|---|---|---|---|---|")
    for st in report["stages"]:
        for mkey, mlabel in [("svc", "LinearSVC"), ("logreg", "LogisticRegression"), ("majority_baseline", "Majority (all 0)")]:
            cm = st[mkey]["confusion_matrix"]
            lines.append(
                f"| `{st['stage']}` | {mlabel} | {cm['tp']} | {cm['fp']} | {cm['tn']} | {cm['fn']} | {cm['total']} |"
            )

    if "neardup_stats" in report and report["neardup_stats"]:
        nd = report["neardup_stats"]
        lines.extend(
            [
                "",
                "## Near-Duplicate Group Merging",
                "",
                f"- TF-IDF cosine threshold: `{nd['threshold']}`",
                f"- Edges above threshold: `{nd['edges_above_threshold']}`",
                f"- Groups before -> after: `{nd['groups_before']}` -> `{nd['groups_after']}`",
            ]
        )

    if "calibration_summary" in report and report["calibration_summary"]:
        cal = report["calibration_summary"]
        lines.extend(
            [
                "",
                f"## Probability Calibration (Company-Grouped 5-Fold, Seed {cal['seed']})",
                "",
                "| Model | Brier Score | PR-AUC |",
                "|---|---|---|",
                f"| Constant prior `p(1-p)` | `{cal['constant_prior_brier']:.5f}` | — |",
                f"| Uncalibrated balanced LogisticRegression | `{cal['uncalibrated_balanced_logreg_brier']:.5f}` | — |",
                f"| Calibrated LinearSVC (`sigmoid`, cv=3) | `{cal['calibrated_svc_sigmoid_cv3_brier']:.5f}` | `{cal['calibrated_svc_pr_auc']:.4f}` |",
                f"| Calibrated LogisticRegression (`sigmoid`, cv=3) | `{cal['calibrated_logreg_sigmoid_cv3_brier']:.5f}` | — |",
            ]
        )

    if "ablation_text_only" in report and report["ablation_text_only"]:
        ab = report["ablation_text_only"]
        ab_sci = ab["bootstrap"]["svc"]["pr_auc_ci95"]
        lines.extend(
            [
                "",
                "## Metadata Ablation (Company-Grouped, Text-Only vs Full)",
                "",
                "| Variant | n | SVC PR-AUC (95% CI) | SVC F1 | Recall |",
                "|---|---|---|---|---|",
                f"| `text_only` | {ab['n_display']} | {ab['svc']['pr_auc']:.4f} `[{ab_sci[0]:.4f}, {ab_sci[1]:.4f}]` | {ab['svc']['f1']:.4f} | {ab['svc']['recall']:.4f} |",
            ]
        )
        full_ref = next((s for s in report["stages"] if s["stage"] == "iii_company_grouped_5fold"), None)
        if full_ref:
            fci = full_ref["bootstrap"]["svc"]["pr_auc_ci95"]
            lines.append(
                f"| `full_features` | {full_ref['n_display']} | {full_ref['svc']['pr_auc']:.4f} `[{fci[0]:.4f}, {fci[1]:.4f}]` | {full_ref['svc']['f1']:.4f} | {full_ref['svc']['recall']:.4f} |"
            )

    lines.extend(
        [
            "",
            "## Interpretation Notes",
            "",
            "- Earlier single random splits on EMSCAD leak exact duplicates and shared company profiles across train and test.",
            "- Always compare `accuracy` against the majority-class baseline (`0` fraud predictions); PR-AUC and F1 are primary on this imbalanced task.",
            "- These metrics reflect offline EMSCAD performance and do not guarantee real-world generalization against novel or polished scams.",
            "",
        ]
    )
    return "\n".join(lines)


def run_evaluation(
    data_path: str = DATA_PATH,
    output_json: str = "reports/evaluation.json",
    output_md: str = "docs/EVALUATION.md",
    smoke: bool = False,
    n_boot: int = 1000,
    neardup_threshold: float = 0.90,
) -> dict[str, Any]:
    if smoke:
        if os.path.exists(data_path):
            raw_df = preprocess_dataframe(load_data(data_path))
            df = pd.concat(
                [
                    g.sample(n=min(len(g), 250), random_state=42)
                    for _, g in raw_df.groupby("fraudulent", sort=True)
                ],
                ignore_index=True,
            )
            ds_hash = sha256_file(data_path)
        else:
            df = make_synthetic_smoke_df(n_rows=240, seed=42)
            ds_hash = "SYNTHETIC_SMOKE"
        dedup_df = deduplicate_exact(df)
        groups = assign_company_groups(dedup_df)
        nd_groups, nd_stats = merge_neardup_groups(dedup_df, groups, threshold=neardup_threshold)
        st_grouped = evaluate_stage(
            "smoke_company_grouped",
            dedup_df,
            groups,
            seeds=(42,),
            n_splits=3,
            n_boot=min(n_boot, 100),
            mine_flags_in_fold=True,
            compute_calibration=True,
        )
        st_nd = evaluate_stage(
            "smoke_neardup_merged",
            dedup_df,
            nd_groups,
            seeds=(42,),
            n_splits=3,
            n_boot=min(n_boot, 100),
        )
        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "mode": "smoke",
            "dataset_sha256": ds_hash,
            "neardup_stats": nd_stats,
            "stages": [st_grouped, st_nd],
            "calibration_summary": st_grouped.get("calibration_seed0"),
            "ablation_text_only": None,
        }
    else:
        if not os.path.exists(data_path):
            raise FileNotFoundError(f"Dataset not found: {data_path}")
        ds_hash = sha256_file(data_path)
        raw_df = preprocess_dataframe(load_data(data_path))
        print("Pre-tokenizing text_all (stateless per-row analyzer)...", flush=True)
        raw_df["_tokens"] = _pretokenize_series(raw_df["text_all"])
        dedup_df = deduplicate_exact(raw_df)
        co_groups = assign_company_groups(dedup_df)
        nd_groups, nd_stats = merge_neardup_groups(
            dedup_df, co_groups, threshold=neardup_threshold
        )
        print(
            f"Dedup: {len(raw_df):,} -> {len(dedup_df):,} rows | "
            f"groups: {nd_stats['groups_before']:,} -> {nd_stats['groups_after']:,} "
            f"({nd_stats['edges_above_threshold']:,} edges > {neardup_threshold})",
            flush=True,
        )

        print(f"[1/4] Stage (i) random 5-fold on {len(raw_df):,} raw rows...", flush=True)
        st_i = evaluate_stage(
            "i_random_5fold_raw", raw_df, None, seeds=DEFAULT_SEEDS, n_splits=5, n_boot=n_boot
        )

        print(f"[2/4] Stage (ii) random 5-fold on {len(dedup_df):,} exact-dedup rows...", flush=True)
        st_ii = evaluate_stage(
            "ii_random_5fold_exact_dedup", dedup_df, None, seeds=DEFAULT_SEEDS, n_splits=5, n_boot=n_boot
        )

        print(f"[3/4] Stage (iii) company-grouped 5-fold ({len(set(co_groups)):,} groups)...", flush=True)
        st_iii = evaluate_stage(
            "iii_company_grouped_5fold",
            dedup_df,
            co_groups,
            seeds=DEFAULT_SEEDS,
            n_splits=5,
            n_boot=n_boot,
            mine_flags_in_fold=True,
            compute_calibration=True,
        )

        print(
            f"[4/4] Stage (iv) near-dup merged cos>{neardup_threshold} "
            f"({nd_stats['groups_before']:,} -> {nd_stats['groups_after']:,} groups)...",
            flush=True,
        )
        st_iv = evaluate_stage(
            "iv_neardup_merged_5fold",
            dedup_df,
            nd_groups,
            seeds=DEFAULT_SEEDS,
            n_splits=5,
            n_boot=n_boot,
        )

        print("[ablation] text-only company-grouped 5-fold (seeds 42, 123, 2026)...", flush=True)
        ab_text = evaluate_stage(
            "ablation_text_only_company_grouped",
            dedup_df,
            co_groups,
            seeds=DEFAULT_SEEDS,
            n_splits=5,
            n_boot=n_boot,
            text_only=True,
        )

        report = {
            "generated_at": datetime.now(timezone.utc).isoformat(),
            "mode": "full",
            "dataset_sha256": ds_hash,
            "raw_rows": int(len(raw_df)),
            "dedup_rows": int(len(dedup_df)),
            "exact_duplicates_removed": int(len(raw_df) - len(dedup_df)),
            "neardup_stats": nd_stats,
            "stages": [st_i, st_ii, st_iii, st_iv],
            "calibration_summary": st_iii.get("calibration_seed0"),
            "ablation_text_only": ab_text,
        }

    Path(output_json).parent.mkdir(parents=True, exist_ok=True)
    with open(output_json, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)

    Path(output_md).parent.mkdir(parents=True, exist_ok=True)
    with open(output_md, "w", encoding="utf-8") as f:
        f.write(render_evaluation_markdown(report))

    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Leakage-controlled evaluator for job fraud classifier.")
    parser.add_argument("--data", default=DATA_PATH, help="Path to fake_job_postings.csv")
    parser.add_argument("--output-json", default="reports/evaluation.json")
    parser.add_argument("--output-md", default="docs/EVALUATION.md")
    parser.add_argument("--smoke", action="store_true", help="Run fast smoke evaluation for CI.")
    parser.add_argument("--n-boot", type=int, default=1000, help="Bootstrap resamples.")
    parser.add_argument("--neardup-threshold", type=float, default=0.90)
    args = parser.parse_args()

    run_evaluation(
        data_path=args.data,
        output_json=args.output_json,
        output_md=args.output_md,
        smoke=args.smoke,
        n_boot=args.n_boot,
        neardup_threshold=args.neardup_threshold,
    )
    print(f"Wrote {args.output_json} and {args.output_md}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
