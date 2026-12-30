import json
from types import SimpleNamespace

import pytest
import torch

from src.cal.collect import collect_phi
from src.cal.fit_bias import fit_bias, plot_examples
from src.methods.cal import DEFAULT_BIAS, bias_value, fill, load_bias_params, search_length

MASK, EOS, BOS, HE, AND, ATE, COOKED, PASTA, SOUP = range(9)
PREFIX, SUFFIX = [HE], [AND, ATE]

# Table V of docs/nlp_theoretical_report.pdf (L* = 6, L_init = 8, D = 2)
TABLE_V_PHI = {
    1: 0.938, 2: 0.770, 3: 0.710, 4: 0.695, 5: 0.702,
    6: 0.694, 7: 0.646, 8: 0.602, 9: 0.564, 10: 0.547,
}


class FakeTokenizer:
    mask_token_id = MASK
    eos_token_id = EOS
    bos_token_id = BOS
    all_special_ids = [MASK, EOS, BOS]

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [COOKED] * len(text.split())


class PeakFakeModel:
    device = torch.device("cpu")

    def __init__(self, target_len: int, tokens: list[int]):
        self.target_len = target_len
        self.tokens = tokens

    def __call__(self, x: torch.Tensor, attention_mask: torch.Tensor):
        gap_len = x.shape[1] - len(PREFIX) - len(SUFFIX)
        logits = torch.zeros(1, x.shape[1], 9)
        strength = 10.0 if gap_len == self.target_len else 0.5
        for i in range(gap_len):
            tok = self.tokens[i % len(self.tokens)]
            logits[0, len(PREFIX) + i, tok] = strength - 0.1 * i
        return SimpleNamespace(logits=logits)


def test_table_v_calibrated_search_finds_oracle_peak():
    probed = []

    def score_fn(length: int) -> float:
        probed.append(length)
        return TABLE_V_PHI[length] / bias_value(length, DEFAULT_BIAS)

    best_len, n_probes = search_length(score_fn, init_len=8, max_len=10, dstep=2, span=1)
    assert best_len == 6
    assert n_probes == 7
    assert probed == [8, 9, 10, 7, 6, 5, 4]

    raw_best, _ = search_length(lambda L: TABLE_V_PHI[L], init_len=8, max_len=10, dstep=2, span=1)
    assert raw_best == 1


def test_fill_selects_peak_length_and_counts_all_forwards(tmp_path):
    bias_file = tmp_path / "bias.json"
    bias_file.write_text(json.dumps({"a": 0.0, "b": 1.0, "c": 0.0, "d": 1.0, "e": 1.0}))
    assert load_bias_params(str(bias_file)) == (0.0, 1.0, 0.0, 1.0, 1.0)

    tokens = [COOKED, PASTA, SOUP, ATE]
    model = PeakFakeModel(target_len=4, tokens=tokens)
    result = fill(model, FakeTokenizer(), PREFIX, SUFFIX, init_len=6, bias=bias_file, max_len=12, dstep=2)
    # Probes: 6, 7, 8 (up stop), 5, 4 (peak), 3, 2 (down stop) = 7; decode = 4 -> 11 total
    assert result == {"middle_ids": tokens, "n_forward": 11, "final_len": 4}


def test_invalid_init_len_raises():
    with pytest.raises(ValueError):
        fill(PeakFakeModel(4, [COOKED]), FakeTokenizer(), PREFIX, SUFFIX, init_len=0)


def test_fit_bias_excludes_oracle_window_and_plots(tmp_path):
    true_params = (1.0, 1.7, 0.55, 0.06, 0.25)
    records = []
    for i, true_len in enumerate((8, 12, 16, 20, 24)):
        phi = {}
        for L in range(1, 33):
            val = bias_value(L, true_params)
            if abs(L - true_len) <= 4:
                val += 0.5  # strong spike inside oracle exclusion window
            phi[str(L)] = val
        records.append({"id": f"ex-{i}", "true_len": true_len, "phi": phi})

    fitted = fit_bias(records, exclude=4)
    assert fitted["r2"] > 0.999
    params = tuple(fitted[k] for k in ("a", "b", "c", "d", "e"))
    for L in (2, 10, 25):
        assert abs(bias_value(L, params) - bias_value(L, true_params)) < 1e-2

    plot_path = plot_examples(records, fitted, tmp_path / "cal_bias.png", n_plot=5)
    assert plot_path.exists() and plot_path.stat().st_size > 0


def test_collect_phi_probes_all_lengths():
    rows = [{"id": "ex-0", "prefix": "he", "middle": "a b c d", "suffix": "and ate"}]
    records = collect_phi(PeakFakeModel(4, [COOKED, PASTA, SOUP, ATE]), FakeTokenizer(), rows, max_len=6)
    assert len(records) == 1
    assert records[0]["true_len"] == 4
    assert list(records[0]["phi"]) == ["1", "2", "3", "4", "5", "6"]
    assert records[0]["phi"]["4"] > records[0]["phi"]["3"]
