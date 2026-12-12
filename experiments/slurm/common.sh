# Sourced by every job script. Edit ENV_ACTIVATE for your cluster.
: "${ENV_ACTIVATE:?set ENV_ACTIVATE to your conda/venv activate script}"
source "$ENV_ACTIVATE"
export PYTHONNOUSERSITE=1
export MPLCONFIGDIR=${TMPDIR:-/tmp}/mpl_${SLURM_JOB_ID:-local}
REPO=${REPO:-$SLURM_SUBMIT_DIR}
