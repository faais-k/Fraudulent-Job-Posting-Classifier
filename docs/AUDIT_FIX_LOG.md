# Audit Fix Log

Track every audited defect fix on branch `fix/audit-hardening`, one commit per issue.

| Issue | Files | Tests Added | Before / After Evidence | Status |
|---|---|---|---|---|
| FD-01 | `evaluate.py`, `tests/test_leakage.py`, `reports/evaluation.json`, `docs/EVALUATION.md` | 6 leakage-guard tests (`tests/test_leakage.py`) | Before: single random split (`model.py:199`) with exact-dup/company leakage (PR-AUC ~0.88–0.92). After: `StratifiedGroupKFold` (`16,048 unique rows x 3 repetitions`), company-grouped PR-AUC **`0.5875`** `[0.4582, 0.7203]`, near-dup merged (`cos>0.90`) **`0.4704`** `[0.3205, 0.6572]`; paired SVC−LogReg on `(iv)`: `+0.0157 [-0.0262, +0.0780]`. `pytest tests/test_leakage.py`: 6/6 passed. Also uncovered unscaled `cal_svc` convergence issue (`PR-AUC 0.1612`) and `text_only` ablation (`0.6486`). | Fixed |
| FD-02 | `model.py`, `red_flags.json`, `tests/test_red_flags.py` | 2 train-only `chi2` tests (`tests/test_red_flags.py`) | Before: `model.main()` passed full `df` (50/50 rows in test) to `generate_red_flag_patterns`. After: passes `train_df = X_train.assign(fraudulent=y_train)` (40/50 rows in test). Regenerated `red_flags.json` from training split only (`46/50` overlap; removed `expert negotiations`, `following perks`, `novation`, `refined`; added `business people`, `industry bright`, `overviewaker solutions`, `position aker`). `pytest`: 8/8 passed. | Fixed |
| FD-03 | `app.py`, `tests/test_server_config.py` | 2 server-config tests (`tests/test_server_config.py`) | Before: `app.run(debug=True)` unconditionally enabled Werkzeug debugger. After: `get_server_config()` reads `FLASK_DEBUG` (default `False`), `FLASK_HOST` (default `127.0.0.1`), `FLASK_PORT` (default `5000`). `pytest`: 10/10 passed. | Fixed |
