#!/usr/bin/env bash
# Runs at every Space start: latest code from GitHub, dev questions + images, dev preds from the runs repo, Streamlit.
# Needs the Space secret HF_TOKEN (read access to the team org and to QCRI/MMCQA-SemEval27) and the variable HF_RUNS_REPO.
set -euo pipefail

git clone --depth 1 --branch "${MMCQA_BRANCH:-main}" https://github.com/mohinska/mmculture-qa.git code
cd code
pip install --no-cache-dir --user --no-deps -e .

python scripts/download_data.py dev --task qa
python scripts/hub_sync.py pull "preds/t2_text_dev_*"

exec streamlit run app/streamlit_app.py --server.port 8501 --server.address 0.0.0.0 --server.headless true
