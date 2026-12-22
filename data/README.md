# Dataset Instructions (`fake_job_postings.csv`)

The training and evaluation dataset is **not** committed to this repository (`*.csv` is ignored via `.gitignore`).

## Source & License

- **Dataset:** Employment Scam Aegean Dataset (EMSCAD) / Real or Fake Job Posting Prediction (Kaggle).
- **Upstream reference:** University of the Aegean — Laboratory of Information and Communication Systems Security (`https://emscad.samos.aegean.gr/`), commonly redistributed on Kaggle as `fake_job_postings.csv`.
- **License note:** EMSCAD is governed by its own upstream dataset terms/license (not this repository's MIT License). Verify licensing requirements before redistributing or using commercially.

## Verification

Place `fake_job_postings.csv` in the repository root and verify its hash before running `python evaluate.py` or `python model.py`:

- **Expected size:** `50,061,601` bytes (`17,880` rows)
- **Expected SHA-256:** `59253295129D8B6A27607F9904F7D4DDF4DBB0EE35E079C7EB51B58B5E62BF60`

PowerShell:
```powershell
(Get-FileHash fake_job_postings.csv -Algorithm SHA256).Hash
```

Linux/macOS:
```bash
sha256sum fake_job_postings.csv
```
