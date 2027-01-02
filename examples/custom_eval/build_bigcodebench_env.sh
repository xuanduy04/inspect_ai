#!/usr/bin/env bash
# Builds the Python 3.10 environment that runs bigcodebench_instruct's tests:
# BigCodeBench's official evaluation requirements (bigcodebench 0.2.5's
# Requirements/requirements-eval.txt, copied next to this script) and the NLTK
# data its tasks load. Needs internet (PyPI, and GitHub for the Python 3.10
# build) and a C/C++ compiler; run it before the air-gapped run.
#
# Usage: bash examples/custom_eval/build_bigcodebench_env.sh <env_dir>
#
# Then set `bigcodebench_python: <env_dir>/venv/bin/python` in the run config.
# Do not move <env_dir> afterwards: the venv points to the Python inside it.
set -euo pipefail

if [ "$#" -ne 1 ]; then
    echo "usage: bash $0 <env_dir>" >&2
    exit 2
fi
if [ -e "$1" ]; then
    echo "$1 already exists; give a new folder" >&2
    exit 2
fi
mkdir -p "$1"
env_dir=$(cd "$1" && pwd)
here=$(cd "$(dirname "$0")" && pwd)

# uv fetches a standalone Python 3.10 and installs the pinned packages
if command -v uv >/dev/null 2>&1; then
    uv=$(command -v uv)
else
    python3 -m pip install --quiet --target "$env_dir/uv" uv
    uv="$env_dir/uv/bin/uv"
fi

export UV_PYTHON_INSTALL_DIR="$env_dir/python"
"$uv" venv --no-config --python 3.10 --python-preference only-managed "$env_dir/venv"
python="$env_dir/venv/bin/python"
"$uv" pip install --no-config --python "$python" -r "$here/bigcodebench-requirements-eval.txt"
# numba 0.55 imports pkg_resources, which the latest setuptools (pulled in above) lacks
"$uv" pip install --no-config --python "$python" "setuptools<70"

# NLTK looks in <sys.prefix>/nltk_data, so the tasks find these offline
"$python" -m nltk.downloader -d "$env_dir/venv/nltk_data" \
    stopwords punkt words vader_lexicon averaged_perceptron_tagger

"$python" -c "import matplotlib, numpy, pandas, scipy, seaborn, sklearn, tensorflow"
echo
echo "Done. In the run config:"
echo "bigcodebench_python: $python"
