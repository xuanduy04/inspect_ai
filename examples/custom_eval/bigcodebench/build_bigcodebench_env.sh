#!/usr/bin/env bash
# Builds the Python 3.10 environment that runs bigcodebench_instruct's tests: a
# standalone CPython 3.10.16, BigCodeBench's official evaluation requirements
# (bigcodebench 0.2.5's Requirements/requirements-eval.txt, copied next to this
# script) and the NLTK data its tasks load. Only pip uses the network (PyPI):
# the Python and the NLTK data are the six files in bigcodebench-assets/ next to
# this script (listed in the README's "BigCodeBench environment"), checked
# against their sha256. Runs on Linux x86-64 (glibc) with pip 22.3+ on PATH; a
# C/C++ compiler may be needed for scikit-image.
#
# Usage: bash examples/custom_eval/bigcodebench/build_bigcodebench_env.sh <env_dir>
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

assets="$here/bigcodebench-assets"
archive="cpython-3.10.16+20250317-x86_64-unknown-linux-gnu-install_only_stripped.tar.gz"
if [[ ! -f "$assets/$archive" ]]; then archive="python-3.10.16-linux-x86_64.tar.gz"; fi
(cd "$assets" && sha256sum -c - <<EOF
e8d7ed8c6f8c6f85cd083d5051cafd8c6c01d09eca340d1da74d0c00ff1cb897  $archive
48c0e52d8b52546e827f53761fb30300c0ab94f70660d28bd65ba0a86270946b  stopwords.zip
54ed02917d6771dcc3e8141218960d020947f7f2ccfd9ac9b320979349746015  words.zip
51c3078994aeaf650bfc8e028be4fb42b4a0d177d41c012b6a983979653660ec  punkt.zip
e1f13cf2532daadfd6f3bc481a49859f0b8ea6432ccdcd83e6a49a5f19008de9  averaged_perceptron_tagger.zip
8adba4294eef3964d820bf655e37e61bdc3a341994356af59b74fb3b4a36ce5c  vader_lexicon.zip
EOF
)
tar -xzf "$assets/$archive" -C "$env_dir"
"$env_dir/python/bin/python3.10" -m venv "$env_dir/venv"
python="$env_dir/venv/bin/python"
pip --python "$python" install 'setuptools<70' -r "$here/bigcodebench-requirements-eval.txt"

data="$env_dir/venv/nltk_data"
mkdir -p "$data"/{corpora,tokenizers,taggers,sentiment}
for item in corpora/stopwords corpora/words tokenizers/punkt taggers/averaged_perceptron_tagger; do
    "$python" -I -m zipfile -e "$assets/${item#*/}.zip" "$data/${item%/*}"
done
cp "$assets/vader_lexicon.zip" "$data/sentiment/"
"$python" -I - <<'PYTHON'
import nltk, sys
from nltk.corpus import stopwords, words
from nltk.sentiment import SentimentIntensityAnalyzer
nltk.data.path[:] = [sys.prefix + "/nltk_data"]
stopwords.words("english")
words.words()
nltk.pos_tag(nltk.word_tokenize("Quick test."))
SentimentIntensityAnalyzer().polarity_scores("good")
print("All five NLTK resources loaded locally.")
PYTHON

"$python" -c "import matplotlib, numpy, pandas, scipy, seaborn, sklearn, tensorflow"
echo
echo "Done. In the run config:"
echo "bigcodebench_python: $python"
