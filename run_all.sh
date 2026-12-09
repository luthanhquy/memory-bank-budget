#!/usr/bin/env bash
# Usage: bash run_all.sh [DATA_ROOT]   (default: Taimma/dataTaimma) [preset ...]   (default: core; add "visa" if VisA is downloaded)
# Resumable: finished configurations are skipped when re-run.
set -euo pipefail
DEFAULT_ROOT="$(cd "$(dirname "$0")/../.." && pwd)/dataTaimma"
if [ $# -gt 0 ] && [ -d "$1" ]; then DATA_ROOT="$1"; shift; else DATA_ROOT="$DEFAULT_ROOT"; fi
echo "DATA_ROOT=$DATA_ROOT"
PRESETS="${*:-core}"
cd "$(dirname "$0")"
source "$(conda info --base)/etc/profile.d/conda.sh"
conda env list | grep -q "^taimma_p3 " || conda env create -f environment.yml
conda activate taimma_p3
python -c "import torch,timm;print('torch',torch.__version__,'cuda',torch.cuda.is_available(),'timm',timm.__version__)"
mkdir -p logs
for p in $PRESETS; do
  python run_grid.py --data_root "$DATA_ROOT" --preset "$p" --out results 2>&1 | tee -a logs/grid_$p.log
done
python make_tables.py --out results 2>&1 | tee logs/tables.log
echo "DONE -> results/tables.md, results/fig_*.png"
