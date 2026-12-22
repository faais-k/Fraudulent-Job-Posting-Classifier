# Audit Fix Log

Track every audited defect fix on branch `fix/audit-hardening`, one commit per issue.

| Issue | Files | Tests Added | Before / After Evidence | Status |
|---|---|---|---|---|
| FD-01 | `evaluate.py`, `tests/test_leakage.py`, `reports/evaluation.json`, `docs/EVALUATION.md` | 6 leakage-guard tests (`tests/test_leakage.py`) | Before: single random split (`model.py:199`) with exact-dup/company leakage (PR-AUC ~0.88–0.92). After: `StratifiedGroupKFold` (`16,048 unique rows x 3 repetitions`), company-grouped PR-AUC **`0.5875`** `[0.4582, 0.7203]`, near-dup merged (`cos>0.90`) **`0.4704`** `[0.3205, 0.6572]`; paired SVC−LogReg on `(iv)`: `+0.0157 [-0.0262, +0.0780]`. `pytest tests/test_leakage.py`: 6/6 passed. Also uncovered unscaled `cal_svc` convergence issue (`PR-AUC 0.1612`) and `text_only` ablation (`0.6486`). | Fixed |
