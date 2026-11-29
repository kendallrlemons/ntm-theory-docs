#!/usr/bin/env bash
#SBATCH --job-name=fah_lomap_components
#SBATCH --time=08:00:00
#SBATCH --cpus-per-task=8
#SBATCH --mem=24G
#SBATCH --output=fah_lomap_components_%j.out
#SBATCH --error=fah_lomap_components_%j.err

# Submit from the cluster with: sbatch run_fah_lomap_components.sbatch
# Optional environment overrides: FAH_WORKDIR, FAH_CONDA_ENV, FAH_COMPONENTS_CACHE.
set -eo pipefail
export PYTHONNOUSERSITE=1
source ~/.bashrc
conda activate "${FAH_CONDA_ENV:-openfe_growth}"
set -u

cd "${FAH_WORKDIR:-/data1/choderaj/lemonsk/FEC_Sandbox}"
: "${SLURM_JOB_ID:?Submit this script with sbatch}"
: "${SLURM_CPUS_PER_TASK:?Missing SLURM CPU allocation}"

export PYTHONUNBUFFERED=1
# Mapping workers each use one thread. The training code limits its own
# thread pool to four threads within this eight-core allocation.
export OPENBLAS_NUM_THREADS=1
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

for input in fah_lomap_components.py rbfe_artifacts.py; do
    test -f "$input" || { echo "Missing input: $PWD/$input" >&2; exit 1; }
done
for setting in known_reference strict_network; do
    input="fah_benchmark_regen_v1/$setting/edge.csv"
    test -f "$input" || { echo "Missing input: $PWD/$input" >&2; exit 1; }
    for architecture in hypersphere hybrid; do
        input="fah_gnn_results_v1/$setting/$architecture/edge/structure/predictions.csv"
        test -f "$input" || { echo "Missing input: $PWD/$input" >&2; exit 1; }
    done
done

python - <<'PY'
import sys
from importlib.metadata import version
import gufe
import lomap
from lomap.gufe_bindings import scorers
import numpy
import pandas
import scipy
import sklearn
import joblib
import threadpoolctl
print("Python:", sys.executable)
for package in ("lomap2", "gufe", "rdkit", "numpy", "pandas", "scipy", "scikit-learn"):
    print(f"{package}: {version(package)}")
PY

# Reuse a complete cluster mapping cache if supplied. Partial caches are
# rejected, so mappings from different environments are never combined.
cache_args=()
if [[ -n "${FAH_COMPONENTS_CACHE:-}" ]]; then
    cache_args=(--components_cache "$FAH_COMPONENTS_CACHE")
fi
output="$PWD/fah_lomap_components_cluster_${SLURM_JOB_ID}"
if [[ -e "$output" ]]; then
    echo "Output already exists; refusing to overwrite: $output" >&2
    exit 1
fi
echo "Output directory: $output"
python fah_lomap_components.py \
    --benchmark_dir "$PWD/fah_benchmark_regen_v1" \
    --results_root "$PWD" \
    --output_dir "$output" \
    --workers "$SLURM_CPUS_PER_TASK" \
    "${cache_args[@]}"

test -s "$output/results.json"
echo "Completed: $output/results.json"
