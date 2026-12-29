from src.collect import write_csv
from src.plots import PlotConfig, load_rows, plot_metric


def summary(dataset, method, checkpoint, init_len, rouge_l, stripped=False):
    return {
        "dataset": dataset, "method": method, "checkpoint": checkpoint, "init_len": init_len,
        "strip_diacritics": stripped, "n_examples": 10, "bleu2": 0.1, "rouge_l": rouge_l,
        "length_error": 2.0, "exact_length": 0.1, "n_forward": 20, "git_commit": "abc",
    }


def test_plot_writes_one_figure_per_metric(tmp_path):
    rows = [summary("roc", "fixed", "base", n, 0.1 * i) for i, n in enumerate((8, 16, 32))]
    rows += [summary("roc", "oracle", "base", "oracle", 0.3), summary("roc", "dreamon", "dreamon", 8, 0.2)]
    rows += [summary("roc", "fixed", "base", 8, 0.9, stripped=True), summary("roc", "fixed", "base-dev", 8, 0.9)]
    write_csv(rows, tmp_path / "all.csv")
    cfg = PlotConfig(csv=tmp_path / "all.csv", output_dir=tmp_path / "plots")
    kept = load_rows(cfg)
    assert len(kept) == 5
    paths = plot_metric(cfg, kept, "rouge_l")
    assert [p.name for p in paths] == ["rouge_l.png", "rouge_l.pdf"]
    assert all(p.stat().st_size > 0 for p in paths)
