import csv
import json
from pathlib import Path

import pytest

from src.export_human_eval import ExportConfig, export_human_eval
from src.run_grammar import SHEET_COLUMNS, planned_systems, write_sheet
from src.score_human_eval import cohen_kappa, score_human_eval
from src.tables import PHENOMENA, TablesConfig, generate_tables


def test_grammar_dataset_is_valid_and_clean():
    path = Path("data/grammar/ro_grammar.jsonl")
    raw = path.read_text(encoding="utf-8")
    assert not any(ch in raw for ch in "şŞţŢ")
    rows = [json.loads(line) for line in raw.splitlines() if line.strip()]
    assert len(rows) >= 50
    ids = [r["id"] for r in rows]
    assert len(ids) == len(set(ids))
    counts = {p: sum(r["phenomenon"] == p for r in rows) for p in PHENOMENA}
    assert all(c >= 10 for c in counts.values())
    for r in rows:
        full = r["prefix"] + r["middle"] + r["suffix"]
        assert r["middle"].startswith(" ") and "  " not in full and r["accept"]


def test_run_grammar_planned_and_sheet(tmp_path):
    systems = planned_systems("rowiki")
    assert [label for label, *_ in systems] == [
        "oracle_base", "oracle_sft", "fixed_base", "fixed_sft", "cal_base", "cal_sft", "dreamon",
    ]
    out = tmp_path / "sheet.csv"
    write_sheet([{
        "id": "gram-001", "phenomenon": "agreement", "prefix": "o mașină",
        "suffix": " rapidă.", "method": "cal_sft", "prediction": " nouă", "correct": "",
    }], out)
    with open(out, encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        assert tuple(reader.fieldnames) == SHEET_COLUMNS
        assert len(list(reader)) == 1


def test_human_eval_export_and_score(tmp_path):
    data = tmp_path / "test.jsonl"
    data.write_text("\n".join(
        json.dumps({"id": f"r-{i}", "prefix": f"P{i}", "middle": " m", "suffix": f" S{i}"})
        for i in range(6)
    ) + "\n", encoding="utf-8")
    for rel, pred in (("fixed/sft_L16.jsonl", " alpha"), ("cal/sft_L16.jsonl", " beta")):
        p = tmp_path / "res" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(
            json.dumps({"id": f"r-{i}", "prediction": pred}) for i in range(6)
        ) + "\n", encoding="utf-8")

    sheet, key = tmp_path / "sheet.csv", tmp_path / "key.csv"
    cfg = ExportConfig(
        data=data, results_dir=tmp_path / "res", output=sheet, key=key, n=4,
        systems=["fixed_sft=fixed/sft_L16.jsonl", "cal_sft=cal/sft_L16.jsonl"], seed=7,
    )
    assert export_human_eval(cfg) == (4, 8)
    assert "fixed_sft" not in sheet.read_text(encoding="utf-8")

    with open(key, encoding="utf-8") as kh:
        method_by_item = {r["item"]: r["method"] for r in csv.DictReader(kh)}
    with open(sheet, encoding="utf-8") as sh:
        rows = list(csv.DictReader(sh))
    for row in rows:
        rating = "3" if method_by_item[row["item"]] == "cal_sft" else "1"
        row["rating_matei"] = rating
        row["rating_luca"] = rating
    with open(sheet, "w", encoding="utf-8", newline="") as sh:
        w = csv.DictWriter(sh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    summary = score_human_eval(sheet, key)
    assert summary["methods"]["cal_sft"]["mean"] == 3.0
    assert summary["methods"]["fixed_sft"]["mean"] == 1.0
    assert summary["agreement"] == {"n_both": 8, "exact": 1.0, "cohen_kappa": 1.0, "weighted_kappa": 1.0}
    assert cohen_kappa([1, 2, 3, 1], [1, 2, 2, 1], weighted=True) > cohen_kappa([1, 2, 3, 1], [1, 2, 2, 1])

    rows[0]["rating_matei"] = "4"
    with open(sheet, "w", encoding="utf-8", newline="") as sh:
        w = csv.DictWriter(sh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    with pytest.raises(ValueError):
        score_human_eval(sheet, key)


def test_tables_generation(tmp_path):
    gram = tmp_path / "grammar.csv"
    write_sheet([
        {"id": "g1", "phenomenon": "agreement", "prefix": "a", "suffix": "b", "method": "cal_sft", "prediction": "c", "correct": "1"},
        {"id": "g2", "phenomenon": "case", "prefix": "a", "suffix": "b", "method": "cal_sft", "prediction": "d", "correct": "0"},
    ], gram)
    human = tmp_path / "human.json"
    human.write_text(json.dumps({
        "methods": {"cal_sft": {"mean_matei": 2.5, "mean_luca": 2.7, "mean": 2.6}},
        "agreement": {"n_both": 50, "exact": 0.8, "cohen_kappa": 0.7, "weighted_kappa": 0.82},
    }), encoding="utf-8")
    out_dir = tmp_path / "tables"
    written = generate_tables(TablesConfig(csv=Path("results/all.csv"), grammar=gram, human=human, output_dir=out_dir))
    assert {p.name for p in written} == {"main.tex", "diacritics.tex", "grammar.tex", "human.tex"}
    assert r"cal\_sft" in (out_dir / "grammar.tex").read_text(encoding="utf-8")
    assert r"\toprule" in (out_dir / "main.tex").read_text(encoding="utf-8")
