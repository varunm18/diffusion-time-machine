#!/bin/bash
# Run every unit test of the repository, in the two environments the code runs in.
#
#   1. The core environment (.venv: our package, the data pipeline, posing, SEVA, the scripts that need no
#      MVGenMaster). Tests that need MVGenMaster skip themselves here (importorskip of ``my_diffusers``).
#   2. MVGenMaster's environment, from its checkout (external/MVGenMaster/.venv; some tests read the
#      released model's config.yaml relative to it): the method (timemachine.mvgen) and its scripts.
#   3. The 3D-visualization tests (tests/viz, two files of tests/scripts) need trimesh, mini_dust3r and
#      rerun; they skip themselves wherever those are missing (see tests/viz/conftest.py). They run in
#      VIZ_PYTHON, by default external/viz_test_env/.venv/bin/python when it exists (tests/README.md
#      says how to make it: the core environment plus the viz packages).
#
# CPU only, a few minutes. On the cluster, run it as a job rather than on a submission node:
#
#   bash tests/run_all.sh                       # both environments
#   COVERAGE=1 bash tests/run_all.sh            # also line coverage per file (needs pytest-cov)
#   srun --partition=vulcan-cpu --account=vulcan-jbhuang --qos=vulcan-cpu --cpus-per-task=8 --mem=32G \
#        --time=00:40:00 bash tests/run_all.sh
set -uo pipefail
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export PYTHONDONTWRITEBYTECODE=1
OPTS=(-p no:cacheprovider -o addopts= -q -rs -W ignore::DeprecationWarning -W ignore::FutureWarning)
status=0

cov() {   # coverage options for one run (separate data files, combined at the end)
    [[ "${COVERAGE:-0}" == 1 ]] || return 0
    echo "--cov=$REPO/src --cov=$REPO/scripts --cov=$REPO/data_pipeline --cov=$REPO/paper --cov-report= --cov-append"
}
export COVERAGE_FILE="$REPO/.coverage"
[[ "${COVERAGE:-0}" == 1 ]] && rm -f "$COVERAGE_FILE"

echo "== core environment (.venv)"
cd "$REPO" && .venv/bin/python -m pytest "${OPTS[@]}" $(cov) tests || status=1

echo "== MVGenMaster environment (external/MVGenMaster/.venv, from its checkout)"
cd "$REPO/external/MVGenMaster" && .venv/bin/python -m pytest "${OPTS[@]}" $(cov) \
    ../../tests/test_mvgen_*.py ../../tests/test_date_arms.py ../../tests/test_era_encoding.py \
    ../../tests/scripts/test_mvgen_*.py ../../tests/scripts/test_recon_*.py || status=1

VIZ_PYTHON="${VIZ_PYTHON:-}"
[[ -z "$VIZ_PYTHON" && -x "$REPO/external/viz_test_env/.venv/bin/python" ]] && VIZ_PYTHON="$REPO/external/viz_test_env/.venv/bin/python"
if [[ -n "$VIZ_PYTHON" ]]; then
    echo "== 3D visualization ($VIZ_PYTHON)"
    cd "$REPO" && "$VIZ_PYTHON" -m pytest "${OPTS[@]}" $(cov) tests/viz tests/scripts/test_run_3d_pipeline.py \
        tests/scripts/test_splat_mvgen_year.py || status=1
fi

if [[ "${COVERAGE:-0}" == 1 ]]; then
    cd "$REPO" && .venv/bin/python -m coverage report --skip-empty --sort=cover
fi
exit $status
