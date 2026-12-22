# Evaluation Report

> Generated automatically by `evaluate.py` on `2026-12-22T02:01:12.039363+00:00`.
> Mode: `full` | Dataset SHA-256: `59253295129D8B6A27607F9904F7D4DDF4DBB0EE35E079C7EB51B58B5E62BF60`

## Leakage Chain (Pooled Out-of-Fold Metrics)

| Stage | n | Grouped | SVC PR-AUC (95% CI) | Fold-Mean | LogReg PR-AUC | Paired SVC-LogReg (95% CI) | Acc (Majority) | P / R / F1 / Spec |
|---|---|---|---|---|---|---|---|---|
| `i_random_5fold_raw` | 17,880 unique rows x 3 repetitions | False | **0.8806** `[0.8612, 0.8980]` | 0.8828 | 0.8632 | `+0.0174` `[+0.0096, +0.0251]` | 0.9749 (0.9516) | 0.6892 / 0.8784 / 0.7724 / 0.9798 |
| `ii_random_5fold_exact_dedup` | 16,048 unique rows x 3 repetitions | False | **0.8514** `[0.8283, 0.8732]` | 0.8542 | 0.8146 | `+0.0368` `[+0.0279, +0.0460]` | 0.9740 (0.9553) | 0.6627 / 0.8512 / 0.7452 / 0.9797 |
| `iii_company_grouped_5fold` | 16,048 unique rows x 3 repetitions | True | **0.5875** `[0.4582, 0.7203]` | 0.6389 | 0.5527 | `+0.0348` `[+0.0171, +0.0529]` | 0.9307 (0.9553) | 0.3588 / 0.7006 / 0.4746 / 0.9414 |
| `iv_neardup_merged_5fold` | 16,048 unique rows x 3 repetitions | True | **0.4704** `[0.3205, 0.6572]` | 0.5412 | 0.4547 | `+0.0157` `[-0.0262, +0.0780]` | 0.9314 (0.9553) | 0.3523 / 0.6383 / 0.4540 / 0.9451 |

## Pooled Confusion Matrices (Across All Repetitions)

| Stage | Model | TP | FP | TN | FN | Total |
|---|---|---|---|---|---|---|
| `i_random_5fold_raw` | LinearSVC | 2282 | 1029 | 50013 | 316 | 53640 |
| `i_random_5fold_raw` | LogisticRegression | 2324 | 1736 | 49306 | 274 | 53640 |
| `i_random_5fold_raw` | Majority (all 0) | 0 | 0 | 51042 | 2598 | 53640 |
| `ii_random_5fold_exact_dedup` | LinearSVC | 1831 | 932 | 45061 | 320 | 48144 |
| `ii_random_5fold_exact_dedup` | LogisticRegression | 1897 | 1778 | 44215 | 254 | 48144 |
| `ii_random_5fold_exact_dedup` | Majority (all 0) | 0 | 0 | 45993 | 2151 | 48144 |
| `iii_company_grouped_5fold` | LinearSVC | 1507 | 2693 | 43300 | 644 | 48144 |
| `iii_company_grouped_5fold` | LogisticRegression | 1582 | 4130 | 41863 | 569 | 48144 |
| `iii_company_grouped_5fold` | Majority (all 0) | 0 | 0 | 45993 | 2151 | 48144 |
| `iv_neardup_merged_5fold` | LinearSVC | 1373 | 2524 | 43469 | 778 | 48144 |
| `iv_neardup_merged_5fold` | LogisticRegression | 1469 | 3949 | 42044 | 682 | 48144 |
| `iv_neardup_merged_5fold` | Majority (all 0) | 0 | 0 | 45993 | 2151 | 48144 |

## Near-Duplicate Group Merging

- TF-IDF cosine threshold: `0.9`
- Edges above threshold: `26767`
- Groups before -> after: `4791` -> `4365`

## Probability Calibration (Company-Grouped 5-Fold, Seed 42)

| Model | Brier Score | PR-AUC |
|---|---|---|
| Constant prior `p(1-p)` | `0.04268` | — |
| Uncalibrated balanced LogisticRegression | `0.06979` | — |
| Calibrated LinearSVC (`sigmoid`, cv=3) | `0.02852` | `0.6012` |
| Calibrated LogisticRegression (`sigmoid`, cv=3) | `0.03175` | — |

## Metadata Ablation (Company-Grouped, Text-Only vs Full)

| Variant | n | SVC PR-AUC (95% CI) | SVC F1 | Recall |
|---|---|---|---|---|
| `text_only` | 16,048 unique rows x 3 repetitions | 0.6486 `[0.5611, 0.7351]` | 0.5960 | 0.6272 |
| `full_features` | 16,048 unique rows x 3 repetitions | 0.5875 `[0.4582, 0.7203]` | 0.4746 | 0.7006 |

## Interpretation Notes

- Earlier single random splits on EMSCAD leak exact duplicates and shared company profiles across train and test.
- Always compare `accuracy` against the majority-class baseline (`0` fraud predictions); PR-AUC and F1 are primary on this imbalanced task.
- These metrics reflect offline EMSCAD performance and do not guarantee real-world generalization against novel or polished scams.

---

## Reconciliation With Independent Audit (`reports/reconciliation.json`, December 2026)

### 1. Dedup Rule & Numeric Scaler Attribution (`n = unique rows x 3 repetitions`, `seeds = 42, 123, 2026`)

- **Row & group count difference (`16,048` vs `16,066`):**
  - `evaluate.py` (`strip_16048`): deduplicates on `text_all.str.strip()` and groups on whitespace-collapsed lowercase `company_profile` → **`16,048` rows (`717` fraud), `4,791` groups → `4,365` near-dup groups (`26,767` edges > `0.90`)**.
  - Independent audit (`raw_16066`): deduplicates on unstripped `text_all` (equivalent to the 5 text columns tuple) and groups on `company_profile.strip().lower()` → **`16,066` rows (`718` fraud), `4,795` groups → `4,366` near-dup groups (`26,867` edges > `0.90`; audit reported `4,397` / `26,878`)**.
- All rows below measure **`uncalibrated LinearSVC (RandomOverSampler, full_features)`** unless labeled otherwise (`1,000`-rep bootstrap; ordinary on stage `ii`, company-group on `iii`/`iv`):

| Dedup / Group Rule | Stage | Numeric Scaler | Pooled PR-AUC (95% CI) | Fold-Mean | Audit Ref (`FINAL_CLAIMS.md`, `16,066` rows) |
|---|---|---|---|---|---|
| `strip_16048` | `ii_random_5fold_exact_dedup` | `passthrough` | `0.8442` `[0.8201, 0.8659]` *(eval.json: `0.8514`)* | `0.8480` | `0.8363` |
| `strip_16048` | `ii_random_5fold_exact_dedup` | `MaxAbsScaler` | `0.8812` `[0.8619, 0.8991]` | `0.8812` | — |
| `strip_16048` | `iii_company_grouped_5fold` | `passthrough` | `0.5792` `[0.4354, 0.7244]` *(eval.json: `0.5875`)* | `0.6367` | `0.5912` `[0.4730, 0.7152]` |
| `strip_16048` | `iii_company_grouped_5fold` | `MaxAbsScaler` | `0.6360` `[0.5146, 0.7618]` | `0.6741` | — |
| `strip_16048` | `iv_neardup_merged_5fold` | `passthrough` | `0.4710` `[0.3145, 0.6635]` *(eval.json: `0.4704`)* | `0.5386` | `0.5159` `[0.3659, 0.6743]` |
| `strip_16048` | `iv_neardup_merged_5fold` | `MaxAbsScaler` | `0.4850` `[0.3263, 0.6870]` | `0.5567` | — |
| `raw_16066` | `ii_random_5fold_exact_dedup` | `passthrough` | `0.8497` `[0.8255, 0.8722]` | `0.8535` | `0.8363` |
| `raw_16066` | `ii_random_5fold_exact_dedup` | `MaxAbsScaler` | `0.8777` `[0.8579, 0.8967]` | `0.8781` | — |
| `raw_16066` | `iii_company_grouped_5fold` | `passthrough` | `0.6137` `[0.4930, 0.7424]` | `0.6431` | `0.5912` `[0.4730, 0.7152]` |
| `raw_16066` | `iii_company_grouped_5fold` | `MaxAbsScaler` | `0.6467` `[0.5354, 0.7668]` | `0.6753` | — |
| `raw_16066` | `iv_neardup_merged_5fold` | `passthrough` | `0.4906` `[0.3452, 0.6533]` | `0.5507` | `0.5159` `[0.3659, 0.6743]` |
| `raw_16066` | `iv_neardup_merged_5fold` | `MaxAbsScaler` | `0.5147` `[0.3752, 0.6770]` | `0.5693` | — |

- **Why the numbers differ:**
  - Switching `strip_16048` → `raw_16066` explains **`+0.0196`** (`0.4710 → 0.4906`, roughly half the gap) on Stage `(iv)` under `passthrough`, and keeps Stage `(iii)` well inside the audit CI.
  - Adding `MaxAbsScaler` lifts uncalibrated `LinearSVC` across every stage (`+0.0280` to `+0.0568` on `ii`/`iii`, `+0.0140` to `+0.0241` on `iv`) because raw length features (`desc_len`, `req_len`, `profile_len`, `benefits_len`) reach thousands while TF-IDF/OHE features are in `[0, 1]`.
  - Poor conditioning of unscaled `passthrough` `LinearSVC` also makes results sensitive to harmless row-order permutations (`0.8514` vs `0.8442` on `strip_16048` Stage `ii`, `0.5875` vs `0.5792` on Stage `iii`), which explains the remaining ~`0.01–0.025` difference from the audit (alongside the 11-edge tie difference in near-dup grouping).

### 2. Why Unscaled Calibrated `LinearSVC` Collapsed to PR-AUC `0.1612`

- `reports/evaluation.json` (`stages[2].calibration_seed0`) recorded `calibrated_svc_pr_auc = 0.1612` (Brier `0.04057`) when `NUM_COLS` were passed **unscaled** (`"passthrough"`) into `CalibratedClassifierCV(LinearSVC, method="sigmoid", cv=3)`.
- Reproduced on Fold 0 (`strip_16048`, seed `42`):

| Model Variant (Fold 0, seed `42`) | PR-AUC | Liblinear `ConvergenceWarning` | Raw Decision Range | Platt Sigmoid Slopes `a` (3 inner folds) |
|---|---|---|---|---|
| `uncalibrated full_features (passthrough, class_weight=None)` | `0.7614` | `0 / 1` | `[-2.79, 1.20]` | — |
| `calibrated full_features (passthrough, class_weight=None, cv=3)` | **`0.1655`** | **`3 / 3`** | `[-15.67, 0.06]` | `[-0.0373, -0.1668, -0.9757]` (26× spread) |
| `uncalibrated full_features (passthrough, class_weight=balanced)` | `0.8009` | `0 / 1` | `[-4.27, 2.15]` | — |
| `calibrated full_features (passthrough, class_weight=balanced, cv=3)` | **`0.2446`** | **`3 / 3`** | `[-8.45, 15.60]` | `[-0.6999, -0.0473, -2.7574]` |
| `uncalibrated full_features (MaxAbsScaler, class_weight=balanced)` | `0.8080` | `0 / 1` | `[-3.91, 2.14]` | — |
| `calibrated full_features (MaxAbsScaler, class_weight=balanced, cv=3)` | **`0.8071`** | `2 / 3` | `[-3.52, 1.67]` | `[-3.2116, -3.3764, -3.4446]` |
| `uncalibrated text_only (class_weight=balanced)` | `0.7960` | `0 / 1` | `[-2.89, 1.81]` | — |
| `calibrated text_only (class_weight=balanced, cv=3)` — **served arch** | **`0.8015`** | **`0 / 3`** | `[-2.52, 1.44]` | `[-4.0401, -3.8942, -3.2863]` |

- **Mechanism:** Unscaled length counts prevent liblinear from converging on all 3 inner calibration folds, producing wildly varying margin scales and Platt slopes (26× spread). Averaging the resulting mis-scaled inner-fold probabilities scrambles ranking (`0.7614 → 0.1655`). `MaxAbsScaler` (or dropping `NUM_COLS` in `text_only=True`) restores tight slopes and preserves PR-AUC within `0.006`. Guarded by `test_calibration_keeps_pr_auc_within_0_05_of_uncalibrated` in `tests/test_calibration.py`.

### 3. Paired `text_only − full_features` PR-AUC (`16,048 unique rows x 3 repetitions`, Company-Grouped 5-Fold)

> **Note:** Outer-fold TF-IDF/OHE/MaxAbsScaler transforms were shared across the 3 inner Platt folds for runtime efficiency in the calibrated 3-seed comparison; zero outer validation rows were touched.

| Model Variant Comparison (`1,000`-rep paired company-group bootstrap) | `text_only` PR-AUC (95% CI) | `full_features` PR-AUC (95% CI) | Paired Diff `text_only − full` (95% CI) | Excludes Zero? |
|---|---|---|---|---|
| `uncalibrated LinearSVC (ROS)` vs `full_features (passthrough)` | `0.6486` `[0.5611, 0.7351]` | `0.5792` `[0.4354, 0.7244]` | `+0.0694` `[-0.0332, +0.1563]` | **No** |
| `uncalibrated LinearSVC (ROS)` vs `full_features (MaxAbsScaler)` | `0.6486` `[0.5611, 0.7351]` | `0.6360` `[0.5146, 0.7618]` | `+0.0126` `[-0.0614, +0.0734]` | **No** |
| **`calibrated LinearSVC (balanced, sigmoid cv=3)`** — **served arch** vs `full_features (MaxAbsScaler)` | **`0.6169`** `[0.5075, 0.7248]` *(Brier `0.02634`)* | **`0.6075`** `[0.4774, 0.7434]` *(Brier `0.02833`)* | **`+0.0093`** `[-0.0821, +0.0792]` | **No** |

*(Constant-prior Brier reference: `0.04268`.)* **Conclusion:** All three 95% CIs include zero. There is **no statistically significant PR-AUC gain** from dropping structured metadata; the served model uses `text_only=True` to eliminate structured metadata spoofing (and achieve zero liblinear convergence warnings with lower Brier score).
