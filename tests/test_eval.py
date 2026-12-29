import csv
import json
import math
from pathlib import Path

import pytest

from src.collect import collect, write_csv
from src.eval import bleu2, rouge_l, summarize, words, write_summary

ROMANIAN_REF = " Și-a cumpărat o mașină nouă."
ROMANIAN_PRED = " și-a cumparat o mașină roșie"


def test_words_keeps_diacritics_and_splits_punctuation():
    assert words(ROMANIAN_REF) == ["și", "a", "cumpărat", "o", "mașină", "nouă"]
    assert words("„Țară”, ÎNTÂI_doi 3,5!") == ["țară", "întâi", "doi", "3", "5"]
    assert words("şi ţara\u0306") == ["și", "țară"]
    assert words("Știință și țară", strip_diacritics=True) == ["stiinta", "si", "tara"]


@pytest.mark.parametrize(
    "reference, prediction, expected_bleu, expected_rouge",
    [
        ("a b c d", "a b d", math.exp(-1 / 3) * math.sqrt(1 / 2), 6 / 7),
        ("a b c", "a b a b", math.sqrt(1 / 6), 4 / 7),
        ("the cat", "the the the", 0.0, 2 / 5),
        ("a b", "b a", 0.0, 1 / 2),
        ("a b", "c d", 0.0, 0.0),
        ("a b", "a", 0.0, 2 / 3),
        ("bun", "bun", 1.0, 1.0),
        ("bun", "foarte bun", 1 / 2, 2 / 3),
        ("a b", "", 0.0, 0.0),
        ("", "a", 0.0, 0.0),
        ("", "", 1.0, 1.0),
    ],
)
def test_hand_computed_scores(
    reference: str, prediction: str, expected_bleu: float, expected_rouge: float
):
    ref, pred = words(reference), words(prediction)
    assert bleu2(ref, pred) == pytest.approx(expected_bleu)
    assert rouge_l(ref, pred) == pytest.approx(expected_rouge)


def test_romanian_scores_with_and_without_diacritics():
    ref, pred = words(ROMANIAN_REF), words(ROMANIAN_PRED)
    assert bleu2(ref, pred) == pytest.approx(math.sqrt(4 / 6 * 2 / 5))
    assert rouge_l(ref, pred) == pytest.approx(4 / 6)
    ref, pred = words(ROMANIAN_REF, True), words(ROMANIAN_PRED, True)
    assert bleu2(ref, pred) == pytest.approx(math.sqrt(5 / 6 * 4 / 5))
    assert rouge_l(ref, pred) == pytest.approx(5 / 6)


def test_romanian_sentence_against_itself_is_one():
    ref = words(ROMANIAN_REF)
    assert bleu2(ref, ref) == rouge_l(ref, ref) == 1.0


def test_rouge_beta_weights_recall():
    ref, pred = words("a b c d"), words("a b")
    assert rouge_l(ref, pred, beta=2.0) == pytest.approx(5 * 0.5 / (0.5 + 4))


def write_results(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [
        {
            "id": "a",
            "reference": ROMANIAN_REF,
            "prediction": ROMANIAN_PRED,
            "true_len": 10,
            "final_len": 7,
            "n_forward": 8,
        },
        {
            "id": "b",
            "reference": " foarte bun",
            "prediction": " foarte bun",
            "true_len": 4,
            "final_len": 4,
            "n_forward": 5,
        },
    ]
    lines = [json.dumps(row, ensure_ascii=False) + "\n" for row in rows]
    path.write_text("".join(lines), encoding="utf-8")


def test_summary_and_collect(tmp_path: Path):
    for name in ("base_L16", "base_L8"):
        write_results(tmp_path / "rowiki" / "fixed" / f"{name}.jsonl")
    write_results(tmp_path / "rowiki" / "oracle" / "sft_ro_Loracle.jsonl")
    for path in sorted(tmp_path.rglob("*.jsonl")):
        write_summary(path)
    stripped = write_summary(tmp_path / "rowiki/fixed/base_L8.jsonl", True)
    assert stripped.name == "base_L8.stripped.summary.json"

    summary = json.loads((tmp_path / "rowiki/fixed/base_L8.summary.json").read_text())
    assert summary["n_examples"] == 2
    assert summary["bleu2"] == pytest.approx((math.sqrt(4 / 15) + 1) / 2)
    assert summary["rouge_l"] == pytest.approx((4 / 6 + 1) / 2)
    assert summary["length_error"] == 1.5
    assert summary["exact_length"] == 0.5
    assert summary["n_forward"] == 6.5

    write_csv(collect(tmp_path), tmp_path / "all.csv")
    with open(tmp_path / "all.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    keys = ("dataset", "method", "checkpoint", "init_len", "strip_diacritics")
    assert [tuple(row[k] for k in keys) for row in rows] == [
        ("rowiki", "fixed", "base", "8", "False"),
        ("rowiki", "fixed", "base", "16", "False"),
        ("rowiki", "fixed", "base", "8", "True"),
        ("rowiki", "oracle", "sft_ro", "oracle", "False"),
    ]


def test_summary_keeps_the_commit_that_made_the_results(tmp_path: Path):
    path = tmp_path / "rowiki" / "dreamon" / "d16_L8.jsonl"
    path.parent.mkdir(parents=True)
    row = {"reference": " a", "prediction": " a", "true_len": 1, "final_len": 1}
    row |= {"n_forward": 1, "git_commit": "abc123"}
    path.write_text(json.dumps(row) + "\n", encoding="utf-8")
    assert summarize(path)["git_commit"] == "abc123"


def test_empty_results_are_rejected(tmp_path: Path):
    path = tmp_path / "base_L8.jsonl"
    path.write_text("")
    with pytest.raises(ValueError):
        write_summary(path)
