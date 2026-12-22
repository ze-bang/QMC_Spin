# source scripts/env.sh [build dir]   -> python finds qmc_suite and its compiled core from that build
_r=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
_b=${1:-$_r/build/dev}
export PYTHONPATH=$_r/python:${PYTHONPATH:-} QMC_CORE_DIR=$_b/python/qmc_suite QMC_BUILD=$_b
export PATH=$_b:$PATH
