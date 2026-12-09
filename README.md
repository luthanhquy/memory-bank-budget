# How Small Can the Memory Bank Be?

Code and per-configuration results for the paper

> Tran Nguyen Thuy Linh, Tran Nguyen Tieu Phung, Lu Thanh Quy.
> *How Small Can the Memory Bank Be? A Budget Map of Patch Nearest-Neighbour Anomaly Detection on a Single Consumer GPU.* Submitted to TAIMMA 2027.

A grid over backbone (WRN-50, MobileNetV3-L, DINOv2-S at 224/448 px), shots, coreset ratio and feature dimension for PatchCore/AnomalyDINO-style memory banks on MVTec AD and VisA, reporting image AUROC, pixel AUROC, AUPRO (up to 30% FPR), bank size and latency.

## Setup
```bash
conda env create -f environment.yml       # creates env "taimma_p3"
conda activate taimma_p3
```
Data (`DATA_ROOT`):
- MVTec AD: download from https://www.mvtec.com/company/research/datasets/mvtec-ad and extract to `DATA_ROOT/mvtec_ad/` (so that `mvtec_ad/bottle/train/good/` exists).
- VisA: `mkdir -p DATA_ROOT/visa && cd DATA_ROOT/visa && wget https://amazon-visual-anomaly.s3.us-west-2.amazonaws.com/VisA_20220922.tar && tar -xf VisA_20220922.tar` (the code reads `split_csv/1cls.csv`).

Backbone weights are downloaded by `timm` on first use.

## Reproduce
```bash
bash run_all.sh /path/to/DATA_ROOT core visa  # MVTec AD (about 1.8 h) and VisA on one RTX 3080
python reduction_std.py                       # Table 4 with std across categories
```
Runs are resumable. Outputs: `results/grid_*.jsonl` (one line per configuration), `results/tables.md`, `results/fig_*.png`.

| Script | Purpose |
|---|---|
| `data.py` | MVTec AD / VisA loaders |
| `patchcore.py` | feature extraction, greedy k-center coreset, nearest-neighbour scoring, AUPRO |
| `run_grid.py` | the configuration grid (presets `core`, `visa`, `full`) |
| `make_tables.py`, `reduction_std.py` | paper tables and figures |

## License
MIT for the code. The datasets keep their own licenses (MVTec AD and VisA: CC BY-NC-SA 4.0).
