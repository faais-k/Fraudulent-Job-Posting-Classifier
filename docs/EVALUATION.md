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
| Calibrated LinearSVC (`sigmoid`, cv=3) | `0.04057` | `0.1612` |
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
