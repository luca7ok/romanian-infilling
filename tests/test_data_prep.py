import csv
import json
import random
from collections import Counter
from pathlib import Path

import pytest

from src.data_prep import (
    DataPrepConfig,
    clean_text,
    filter_examples,
    full_text,
    hide_middle_sentence,
    hide_words,
    is_prose,
    join_review,
    laroseda_examples,
    prepare_laroseda,
    prepare_roc,
    rowiki_examples,
    split_sentences,
    template_key,
)

CEDILLAS = set("şŞţŢ\u0327")
PROCESSED = Path(__file__).parents[1] / "data" / "processed"
PARAGRAPH = (
    "Oraşul a fost fondat în anul 1410. Primul primar a fost dr. Ion Popescu, "
    "născut pe str. Ştefan cel Mare nr. 5. Ţara era atunci în război. "
    "Astăzi are 20.000 de locuitori."
)


def word_count(texts: list[str]) -> list[int]:
    return [len(text.split()) for text in texts]


def test_clean_text_normalizes_diacritics_and_spaces():
    assert clean_text("Ştiinţă şi  ţară\u00a0ŢARĂ\n") == "Știință și țară ȚARĂ"
    assert clean_text("s\u0327i t\u0327ara\u0306") == "și țară"
    assert clean_text("John ()  scriitor la Iași .") == "John scriitor la Iași."


@pytest.mark.parametrize(
    "text, expected",
    [
        ("A venit dr. Popescu. A plecat.", ["A venit dr. Popescu.", "A plecat."]),
        ("Stă pe str. Unirii nr. 5. E bine.", ["Stă pe str. Unirii nr. 5.", "E bine."]),
        ("I. L. Caragiale a scris. Știm.", ["I. L. Caragiale a scris.", "Știm."]),
        ("Are 3.500 de lei. Ce? Da!", ["Are 3.500 de lei.", "Ce?", "Da!"]),
        ("A zis: „Vino.” Apoi a tăcut.", ["A zis: „Vino.”", "Apoi a tăcut."]),
        ("Mere, pere etc. Șase în total.", ["Mere, pere etc.", "Șase în total."]),
        ("S-a oprit... și a plecat.", ["S-a oprit... și a plecat."]),
    ],
)
def test_split_sentences(text: str, expected: list[str]):
    assert split_sentences(text) == expected


def test_hide_middle_sentence_never_hides_first_or_last():
    text = clean_text(PARAGRAPH)
    sentences = split_sentences(text)
    assert len(sentences) == 4
    hidden = set()
    for seed in range(50):
        example = hide_middle_sentence("x", text, random.Random(seed))
        assert full_text(example) == text
        assert example["middle"][0] == example["suffix"][0] == " "
        hidden.add(example["middle"].strip())
    assert hidden == set(sentences[1:-1])


def test_hide_middle_sentence_rejects_wrong_sentence_counts():
    assert hide_middle_sentence("x", "Unu. Doi.", random.Random(0)) is None
    assert hide_middle_sentence("x", "Un om. " * 7, random.Random(0)) is None


def test_hide_words_bounds():
    text = " ".join(f"w{i}" for i in range(20))
    gaps = set()
    for seed in range(500):
        example = hide_words("x", text, 12, random.Random(seed))
        assert full_text(example) == text
        assert example["prefix"] and example["suffix"].strip()
        assert example["middle"][0] == example["suffix"][0] == " "
        gaps.add(len(example["middle"].split()))
    assert gaps == set(range(1, 13))
    assert hide_words("x", "doar două", 12, random.Random(0)) is None


def test_rowiki_examples_match_cleaned_paragraph_and_drop_templates():
    articles = [{"id": str(i), "text": f"Titlu\n\n{PARAGRAPH}"} for i in range(20)]
    dropped = Counter()
    examples = list(rowiki_examples(articles, 42, dropped))
    assert len(examples) == 2
    assert dropped["repeated template"] == 18
    for example in examples:
        assert full_text(example) == clean_text(PARAGRAPH)
        assert not CEDILLAS & set(full_text(example))


def test_template_key_and_prose_filter():
    first = template_key(" A fost descoperit la Socorro, New Mexico, în 1998.")
    assert first == template_key(" A fost descoperit la Kitami, în 2001.")
    assert is_prose(clean_text(PARAGRAPH))
    assert not is_prose("Satul e mic. Majoritatea (%) erau croați. Restul sunt romi.")
    assert is_prose("Satul e mic. Majoritatea (52,3%) erau croați. Restul sunt romi.")


def test_laroseda_examples_match_cleaned_review():
    review = {"index": "7", "title": "Ţeapă", "content": "nu  merge şi nu se încarcă"}
    example = next(laroseda_examples([review], 12, 42))
    assert example["id"] == "laroseda-000007"
    assert full_text(example) == "Țeapă. nu merge și nu se încarcă"
    assert join_review("Super!", "foarte bun") == "Super! foarte bun"
    assert join_review(None, "bun") == "bun"
    assert join_review("Bun!", ". merge") == "Bun!. merge"


def test_filter_examples_counts_drops():
    texts = ["prea scurt", "unu doi trei patru cinci", "Unu doi trei patru cinci"]
    texts.append("cuvânt " * 30)
    examples = [
        {"id": str(i), "prefix": t, "middle": "", "suffix": ""}
        for i, t in enumerate(texts)
    ]
    dropped = Counter()
    cfg = DataPrepConfig(min_words=5, max_tokens=20)
    kept = list(filter_examples(examples, word_count, cfg, dropped, set()))
    assert [e["id"] for e in kept] == ["1"]
    assert dropped == {"too short": 1, "duplicate": 1, "too long": 1}


def test_prepare_laroseda_keeps_splits_apart(tmp_path: Path):
    raw = tmp_path / "laroseda"
    raw.mkdir()
    for split, offset, size in (("train", 0, 30), ("test", 100, 10)):
        reviews = [
            {"index": str(i), "title": "Bun", "content": f"merge foarte bine nota {i}"}
            for i in range(offset, offset + size)
        ]
        payload = json.dumps({"reviews": reviews})
        (raw / f"laroseda_{split}.json").write_text(payload, encoding="utf-8")
    cfg = DataPrepConfig(raw_dir=tmp_path, laroseda_dev=5)
    splits, _ = prepare_laroseda(cfg, word_count)
    assert {k: len(v) for k, v in splits.items()} == {"train": 25, "dev": 5, "test": 10}
    assert all(int(e["id"][-6:]) >= 100 for e in splits["test"])
    assert not {e["id"] for e in splits["train"]} & {e["id"] for e in splits["dev"]}


def test_prepare_laroseda_keeps_the_whole_test_set(tmp_path: Path):
    raw = tmp_path / "laroseda"
    raw.mkdir()
    long = " ".join(["cuvânt"] * 40)
    contents = {
        "test": ["merge foarte bine", "nu merge deloc azi", long, "da"],
        "train": ["merge foarte bine", "nu merge deloc azi bine", long, "e ok"],
    }
    for split, texts in contents.items():
        reviews = [{"index": str(i), "title": "", "content": t} for i, t in enumerate(texts)]
        (raw / f"laroseda_{split}.json").write_text(json.dumps({"reviews": reviews}))
    cfg = DataPrepConfig(raw_dir=tmp_path, laroseda_dev=0, min_words=5, max_tokens=20)
    splits, dropped = prepare_laroseda(cfg, word_count)
    assert [full_text(e) for e in splits["test"]] == contents["test"][:3]
    assert [full_text(e) for e in splits["train"]] == ["nu merge deloc azi bine"]
    assert dropped == {"no room for a gap": 1, "too short": 2, "duplicate": 1}


def test_prepare_roc_hides_third_sentence(tmp_path: Path):
    path = tmp_path / "roc.csv"
    columns = ["storyid", "storytitle"] + [f"sentence{i}" for i in range(1, 6)]
    with open(path, "w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for n in range(20):
            writer.writerow([n, "T"] + [f"Tom did, thing {n} {i}." for i in range(1, 6)])
    cfg = DataPrepConfig(roc_csv=[path], roc_dev=3, roc_test=4)
    splits, _ = prepare_roc(cfg, word_count)
    assert {k: len(v) for k, v in splits.items()} == {"train": 13, "dev": 3, "test": 4}
    for example in splits["train"] + splits["dev"] + splits["test"]:
        n = example["id"].removeprefix("roc-")
        assert example["middle"] == f" Tom did, thing {n} 3."
        expected = " ".join(f"Tom did, thing {n} {i}." for i in range(1, 6))
        assert full_text(example) == expected


@pytest.mark.parametrize("dataset", ["roc", "rowiki", "laroseda"])
def test_processed_files(dataset: str):
    paths = sorted((PROCESSED / dataset).glob("*.jsonl"))
    if not paths:
        pytest.skip(f"{dataset} has not been generated")
    assert [p.stem for p in paths] == ["dev", "test", "train"]
    ids, texts = [], []
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for line in handle:
                example = json.loads(line)
                text = full_text(example)
                assert set(example) == {"id", "prefix", "middle", "suffix"}
                assert text == clean_text(text)
                assert not CEDILLAS & set(text)
                assert example["prefix"].strip() and example["suffix"].strip()
                assert example["middle"][0] == example["suffix"][0] == " "
                ids.append(example["id"])
                texts.append(text.lower())
    assert len(set(ids)) == len(ids)
    assert len(set(texts)) == len(texts)
