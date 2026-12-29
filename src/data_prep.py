import argparse
import csv
import json
import random
import re
import unicodedata
import urllib.request
from collections import Counter
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

Example = dict[str, str]
TokenCounter = Callable[[list[str]], list[int]]

LAROSEDA_URL = (
    "https://raw.githubusercontent.com/ancatache/LaRoSeDa/"
    "{revision}/data_splitted/laroseda_{split}.json"
)

CEDILLA_TO_COMMA = str.maketrans("şŞţŢ", "șȘțȚ")
INVISIBLE = re.compile("[\u200b-\u200f\u2060\ufeff\u00ad]")
EMPTY_PARENS = re.compile(r"\s*\([\s,;:]*\)")
SPACE_BEFORE_PUNCT = re.compile(r"\s+([.,;])(?=\s|$)")
MARKUP = re.compile(r"[{}|<>]|https?://")
MISSING_NUMBER = re.compile(r"(?<![\d.,])\s*%|\b(?:era|avea|erau|aveau) (?:de )?locuitori")
CAPITALIZED_RUN = re.compile(r"\b[^\W\d_a-zăâîșț][\w’'-]*(?:[\s,.]+[^\W\d_a-zăâîșț][\w’'-]*)*")

ABBREVIATIONS = frozenset(
    """
    acad adm al alin ap apr aprox arh art aug av bd bl bld bul ca cap cca cf cit cms col
    com conf coord cpt dec dl dna dr drd ed etj ex feb fig fr gen gh ian ing int iul iun
    jr jud lit lt lect max mih min mr mt mun no nov nr obs oct op pag par pct pl pp pr prof
    pt red reg rev sc sec sept sep sf sft sgt sr st str șos ș.a tab tel trad univ vol vs
    """.split()
)
BOUNDARY = re.compile(r"[.!?…]+[\"”’»)\]]*(?= [\"„“‘«(\[–—-]*[^\W_a-zăâîșț])")
DOTTED = re.compile(r"(?:\w\.)+\w")


@dataclass
class DataPrepConfig:
    datasets: list[str] = field(default_factory=lambda: ["rowiki", "laroseda"])
    out_dir: Path = Path("data/processed")
    raw_dir: Path = Path("data/raw")
    tokenizer: str = "dllm-hub/Qwen3-0.6B-diffusion-mdlm-v0.1"
    seed: int = 42
    min_words: int = 5
    max_tokens: int = 192
    rowiki_config: str = "20231101.ro"
    rowiki_sizes: list[int] = field(default_factory=lambda: [50_000, 2_000, 2_000])
    laroseda_revision: str = "162f4c8f4a10000f7a3b65436512212b3bb629fb"
    laroseda_dev: int = 2_000
    laroseda_max_gap: int = 12
    roc_csv: list[Path] = field(default_factory=list)
    roc_dev: int = 2_000
    roc_test: int = 2_000


def clean_text(text: str) -> str:
    text = unicodedata.normalize("NFC", text).translate(CEDILLA_TO_COMMA)
    text = EMPTY_PARENS.sub("", INVISIBLE.sub("", text))
    return " ".join(SPACE_BEFORE_PUNCT.sub(r"\1", text).split())


def _is_abbreviation(text: str, dot: int) -> bool:
    start = text.rfind(" ", 0, dot) + 1
    word = text[start:dot].lstrip("\"„“‘«([–—-")
    if len(word) == 1 and word.isalpha():
        return True
    if DOTTED.fullmatch(word):
        return True
    return word.lower() in ABBREVIATIONS or word.lower().split("-")[-1] in ABBREVIATIONS


def sentence_starts(text: str) -> list[int]:
    starts = [0]
    for match in BOUNDARY.finditer(text):
        if match.group() == "." and _is_abbreviation(text, match.start()):
            continue
        starts.append(match.end())
    return starts


def split_sentences(text: str) -> list[str]:
    starts = sentence_starts(text)
    return [text[a:b].strip() for a, b in zip(starts, starts[1:] + [len(text)])]


def cut(example_id: str, text: str, start: int, end: int) -> Example:
    return {
        "id": example_id,
        "prefix": text[:start],
        "middle": text[start:end],
        "suffix": text[end:],
    }


def full_text(example: Example) -> str:
    return example["prefix"] + example["middle"] + example["suffix"]


def hide_middle_sentence(
    example_id: str, text: str, rng: random.Random
) -> Example | None:
    starts = sentence_starts(text)
    if not 3 <= len(starts) <= 6:
        return None
    index = rng.randrange(1, len(starts) - 1)
    return cut(example_id, text, starts[index], starts[index + 1])


def hide_words(
    example_id: str, text: str, max_gap: int, rng: random.Random
) -> Example | None:
    spaces = [i for i, char in enumerate(text) if char == " "]
    n_words = len(spaces) + 1
    if n_words < 3:
        return None
    gap = rng.randint(1, min(max_gap, n_words - 2))
    first = rng.randint(1, n_words - 1 - gap)
    return cut(example_id, text, spaces[first - 1], spaces[first - 1 + gap])


def template_key(sentence: str) -> str:
    return re.sub(r"\d+", "0", CAPITALIZED_RUN.sub("X", sentence)).strip()


def is_prose(paragraph: str) -> bool:
    words = paragraph.split()
    return (
        re.match(r"[\"„“«(]?[^\W_a-zăâîșț]", paragraph) is not None
        and re.search(r"[.!?…][\"”’»)]*$", paragraph) is not None
        and MARKUP.search(paragraph) is None
        and MISSING_NUMBER.search(paragraph) is None
        and 2 * sum(word[0].islower() for word in words) >= len(words)
        and all(len(s.split()) >= 3 for s in split_sentences(paragraph))
    )


def join_review(title: str | None, content: str | None) -> str:
    title, content = clean_text(title or ""), clean_text(content or "")
    if not title or not content:
        return title or content
    return clean_text(title + (" " if title[-1] in ".!?…,:;" else ". ") + content)


def filter_examples(
    examples: Iterable[Example],
    count_tokens: TokenCounter,
    cfg: DataPrepConfig,
    dropped: Counter,
    seen: set[str],
    batch_size: int = 1_000,
) -> Iterator[Example]:
    def flush(batch: list[Example]) -> Iterator[Example]:
        pieces = [e[k] for e in batch for k in ("prefix", "middle", "suffix")]
        counts = count_tokens(pieces)
        for i, example in enumerate(batch):
            if sum(counts[3 * i : 3 * i + 3]) > cfg.max_tokens:
                dropped["too long"] += 1
            else:
                yield example

    batch: list[Example] = []
    for example in examples:
        text = full_text(example)
        if len(text.split()) < cfg.min_words:
            dropped["too short"] += 1
        elif text.lower() in seen:
            dropped["duplicate"] += 1
        else:
            seen.add(text.lower())
            batch.append(example)
        if len(batch) == batch_size:
            yield from flush(batch)
            batch = []
    yield from flush(batch)


def keep_gaps(
    examples: Iterable[Example], dropped: Counter, seen: set[str]
) -> Iterator[Example]:
    for example in examples:
        text = full_text(example).lower()
        if not example["middle"]:
            dropped["no room for a gap"] += 1
        elif text in seen:
            dropped["duplicate"] += 1
        else:
            seen.add(text)
            yield example


def rowiki_examples(
    articles: Iterable[dict[str, str]], seed: int, dropped: Counter
) -> Iterator[Example]:
    templates: set[str] = set()
    for article in articles:
        rng = random.Random(f"{seed}-{article['id']}")
        paragraphs = [clean_text(p) for p in article["text"].split("\n")]
        candidates = [
            p for p in paragraphs if 3 <= len(sentence_starts(p)) <= 6 and is_prose(p)
        ]
        if not candidates:
            continue
        example = hide_middle_sentence(article["id"], rng.choice(candidates), rng)
        if example is None:
            continue
        key = template_key(example["middle"])
        if key in templates:
            dropped["repeated template"] += 1
            continue
        templates.add(key)
        yield example


def prepare_rowiki(
    cfg: DataPrepConfig, count_tokens: TokenCounter
) -> tuple[dict[str, list[Example]], Counter]:
    from datasets import load_dataset

    wiki = load_dataset("wikimedia/wikipedia", cfg.rowiki_config, split="train")
    order = list(range(len(wiki)))
    random.Random(cfg.seed).shuffle(order)
    dropped: Counter = Counter()
    kept: list[Example] = []
    needed = sum(cfg.rowiki_sizes)
    stream = rowiki_examples((wiki[i] for i in order), cfg.seed, dropped)
    for example in filter_examples(stream, count_tokens, cfg, dropped, set()):
        kept.append(example | {"id": f"rowiki-{len(kept):06d}"})
        if len(kept) == needed:
            break
    if len(kept) < needed:
        raise ValueError(f"rowiki: only {len(kept)} usable examples, need {needed}")
    n_train, n_dev, _ = cfg.rowiki_sizes
    return {
        "train": kept[:n_train],
        "dev": kept[n_train : n_train + n_dev],
        "test": kept[n_train + n_dev :],
    }, dropped


def laroseda_examples(
    reviews: Iterable[dict[str, str]], max_gap: int, seed: int
) -> Iterator[Example]:
    for review in reviews:
        rng = random.Random(f"{seed}-{review['index']}")
        text = join_review(review["title"], review["content"])
        example_id = f"laroseda-{int(review['index']):06d}"
        example = hide_words(example_id, text, max_gap, rng)
        yield example or cut(example_id, text, len(text), len(text))


def load_laroseda(cfg: DataPrepConfig, split: str) -> list[dict[str, str]]:
    path = cfg.raw_dir / "laroseda" / f"laroseda_{split}.json"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        url = LAROSEDA_URL.format(revision=cfg.laroseda_revision, split=split)
        with urllib.request.urlopen(url, timeout=60) as response:
            path.write_bytes(response.read())
    return json.loads(path.read_text(encoding="utf-8"))["reviews"]


def prepare_laroseda(
    cfg: DataPrepConfig, count_tokens: TokenCounter
) -> tuple[dict[str, list[Example]], Counter]:
    dropped: Counter = Counter()
    seen: set[str] = set()
    stream = laroseda_examples(load_laroseda(cfg, "test"), cfg.laroseda_max_gap, cfg.seed)
    test = list(keep_gaps(stream, dropped, seen))
    stream = laroseda_examples(load_laroseda(cfg, "train"), cfg.laroseda_max_gap, cfg.seed)
    train = list(filter_examples(stream, count_tokens, cfg, dropped, seen))
    random.Random(cfg.seed).shuffle(train)
    return {
        "train": train[cfg.laroseda_dev :],
        "dev": train[: cfg.laroseda_dev],
        "test": test,
    }, dropped


def roc_examples(rows: Iterable[dict[str, str]]) -> Iterator[Example]:
    for row in rows:
        sentences = [clean_text(row[f"sentence{i}"]) for i in range(1, 6)]
        start = len(" ".join(sentences[:2]))
        yield cut(
            f"roc-{row['storyid']}",
            " ".join(sentences),
            start,
            start + 1 + len(sentences[2]),
        )


def prepare_roc(
    cfg: DataPrepConfig, count_tokens: TokenCounter
) -> tuple[dict[str, list[Example]], Counter]:
    if not cfg.roc_csv:
        raise ValueError("roc: pass the official ROCStories CSV files with --roc_csv")
    rows: list[dict[str, str]] = []
    for path in cfg.roc_csv:
        with open(path, encoding="utf-8-sig", newline="") as handle:
            rows.extend(csv.DictReader(handle))
    dropped: Counter = Counter()
    kept = list(
        filter_examples(roc_examples(rows), count_tokens, cfg, dropped, set())
    )
    held_out = cfg.roc_dev + cfg.roc_test
    if len(kept) <= held_out:
        raise ValueError(f"roc: {len(kept)} usable stories, need more than {held_out}")
    random.Random(cfg.seed).shuffle(kept)
    return {
        "train": kept[held_out:],
        "dev": kept[: cfg.roc_dev],
        "test": kept[cfg.roc_dev : held_out],
    }, dropped


PREPARE = {
    "roc": prepare_roc,
    "rowiki": prepare_rowiki,
    "laroseda": prepare_laroseda,
}


def write_jsonl(path: Path, examples: Iterable[Example]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as handle:
        for example in examples:
            handle.write(json.dumps(example, ensure_ascii=False) + "\n")


def make_token_counter(name: str) -> TokenCounter:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(name)

    def count_tokens(texts: list[str]) -> list[int]:
        if not texts:
            return []
        return [len(x) for x in tokenizer(texts, add_special_tokens=False)["input_ids"]]

    return count_tokens


def print_stats(
    name: str, splits: dict[str, list[Example]], count_tokens: TokenCounter
) -> None:
    print(f"{'split':<16}{'count':>8}{'min':>6}{'median':>8}{'p95':>6}{'p99':>6}{'max':>6}")
    for split, examples in splits.items():
        lengths = count_tokens([e["middle"] for e in examples])
        low, median, p95, p99, high = np.percentile(
            lengths, [0, 50, 95, 99, 100], method="higher"
        )
        print(
            f"{name + '/' + split:<16}{len(examples):>8}{low:>6}{median:>8}"
            f"{p95:>6}{p99:>6}{high:>6}"
        )


def parse_args() -> DataPrepConfig:
    d = DataPrepConfig()
    parser = argparse.ArgumentParser()
    parser.add_argument("--datasets", nargs="+", choices=PREPARE, default=d.datasets)
    parser.add_argument("--out_dir", type=Path, default=d.out_dir)
    parser.add_argument("--raw_dir", type=Path, default=d.raw_dir)
    parser.add_argument("--tokenizer", default=d.tokenizer)
    parser.add_argument("--seed", type=int, default=d.seed)
    parser.add_argument("--min_words", type=int, default=d.min_words)
    parser.add_argument("--max_tokens", type=int, default=d.max_tokens)
    parser.add_argument("--rowiki_config", default=d.rowiki_config)
    parser.add_argument("--rowiki_sizes", type=int, nargs=3, default=d.rowiki_sizes)
    parser.add_argument("--laroseda_revision", default=d.laroseda_revision)
    parser.add_argument("--laroseda_dev", type=int, default=d.laroseda_dev)
    parser.add_argument("--laroseda_max_gap", type=int, default=d.laroseda_max_gap)
    parser.add_argument("--roc_csv", type=Path, nargs="+", default=d.roc_csv)
    parser.add_argument("--roc_dev", type=int, default=d.roc_dev)
    parser.add_argument("--roc_test", type=int, default=d.roc_test)
    return DataPrepConfig(**vars(parser.parse_args()))


def main() -> None:
    cfg = parse_args()
    count_tokens = make_token_counter(cfg.tokenizer)
    for name in cfg.datasets:
        splits, dropped = PREPARE[name](cfg, count_tokens)
        for split, examples in splits.items():
            write_jsonl(cfg.out_dir / name / f"{split}.jsonl", examples)
        print(f"\n{name}: dropped {dict(dropped)}; L* in tokens:")
        print_stats(name, splits, count_tokens)


if __name__ == "__main__":
    main()
