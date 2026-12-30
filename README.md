# Romanian text infilling

Needs Linux, an NVIDIA GPU and [uv](https://docs.astral.sh/uv/getting-started/installation/).

## 1. Get the code

```bash
git clone https://github.com/luca7ok/romanian-infilling.git
cd romanian-infilling
git clone https://github.com/ZHZisZZ/dllm third_party/dllm
git -C third_party/dllm checkout ca176752
git clone https://github.com/DreamLM/DreamOn third_party/DreamOn
git clone https://github.com/NiuHechang/Calibrated_Adaptive_Length third_party/CAL
```

## 2. Install

```bash
uv venv --python 3.10 --seed .venv
uv pip install --python .venv/bin/python --index-strategy unsafe-best-match -r requirements.txt
source .venv/bin/activate
```

## 3. Make the data

```bash
python src/data_prep.py
```

For `roc`, request ROCStories access from the official site, save the winter 2017 CSV as `data/raw/roc/winter2017.csv`, then:

```bash
python src/data_prep.py --datasets roc --roc_csv data/raw/roc/winter2017.csv
```

## 4. Check that it works

```bash
python -m scripts.smoke_test
python -m pytest -q
```

## Run every experiment

```bash
scripts/train_all.sh
python -m src.run_all --dry_run
python -m src.run_all
python -m src.plots
```

Trained models and finished settings are skipped, so you can stop and restart both. Results go to `results/all.csv` and `results/plots/`.
Training takes about 3.5 hours and `run_all` about 12. If your computer sleeps when idle, start them with `systemd-inhibit --what=idle:sleep` in front.

## Every time you start working

```bash
git pull
source .venv/bin/activate
```

Tasks are in `PLAN.md`, project rules in `CLAUDE.md`.
