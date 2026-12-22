"""Tests ensuring chi2 red-flag mining runs strictly on training data (FD-02)."""

import json
import pandas as pd

import model as model_mod


def test_mined_red_flags_ignore_validation_only_terms(tmp_path):
    train_rows = []
    for i in range(40):
        fraud = int(i % 2 == 0)
        train_rows.append(
            {
                "text_all": (
                    f"urgent scamwire payout bonus claim {i}"
                    if fraud
                    else f"senior backend engineer python api {i}"
                ),
                "fraudulent": fraud,
            }
        )
    val_rows = [
        {"text_all": "zxqvalonlyterm999 urgent payout", "fraudulent": 1}
        for _ in range(30)
    ]
    train_df = pd.DataFrame(train_rows)
    out = tmp_path / "red_flags.json"
    model_mod.generate_red_flag_patterns(train_df, output_path=str(out), top_n=20)
    mined = json.loads(out.read_text(encoding="utf-8"))["auto_red_flags"]
    assert "zxqvalonlyterm999" not in mined
    assert any("scamwire" in t for t in mined)

    # Confirm the injected term WOULD appear if validation rows leaked into mining
    leaked_out = tmp_path / "red_flags_leaked.json"
    leaked_df = pd.concat([train_df, pd.DataFrame(val_rows)], ignore_index=True)
    model_mod.generate_red_flag_patterns(leaked_df, output_path=str(leaked_out), top_n=20)
    leaked_mined = json.loads(leaked_out.read_text(encoding="utf-8"))["auto_red_flags"]
    assert any("zxqvalonlyterm999" in t for t in leaked_mined)


def test_model_main_mines_red_flags_on_training_split_only(tmp_path, monkeypatch):
    rows = []
    for i in range(50):
        fraud = int(i % 5 == 0)
        rows.append(
            {
                "job_id": i,
                "title": "Scam Clerk" if fraud else "Software Engineer",
                "description": (
                    f"Fast cash data entry scamphrase_{i % 2}"
                    if fraud
                    else f"Build python APIs and tests team_{i % 3}"
                ),
                "requirements": "None" if fraud else "Python SQL",
                "company_profile": f"Comp {i // 2}",
                "benefits": "Instant pay" if fraud else "Health",
                "employment_type": "Part-time" if fraud else "Full-time",
                "required_experience": "Entry level",
                "required_education": "Unknown",
                "industry": "Unknown",
                "function": "Engineering",
                "has_company_logo": 0 if fraud else 1,
                "has_questions": 0,
                "telecommuting": fraud,
                "fraudulent": fraud,
            }
        )
    csv_path = tmp_path / "data.csv"
    pd.DataFrame(rows).to_csv(csv_path, index=False)

    captured = {}

    def fake_mine(df_arg, output_path="red_flags.json", top_n=50):
        captured["rows"] = len(df_arg)
        captured["output_path"] = output_path

    monkeypatch.setattr(model_mod, "DATA_PATH", str(csv_path))
    monkeypatch.setattr(model_mod, "MODEL_PATH", str(tmp_path / "m.pkl"))
    monkeypatch.setattr(model_mod, "META_PATH", str(tmp_path / "meta.pkl"))
    monkeypatch.setattr(model_mod, "RED_FLAGS_PATH", str(tmp_path / "rf.json"))
    monkeypatch.setattr(model_mod, "generate_red_flag_patterns", fake_mine)

    model_mod.main()
    # 80/20 split on 50 rows -> training split must be 40 rows, NOT 50
    assert captured["rows"] == 40
