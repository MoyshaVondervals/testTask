#!/usr/bin/env bash
# Downloads the frozen FB checkpoints (F, B, pi_l, single-intention pi_h) into ./checkpoints.
set -euo pipefail
FOLDER_URL="https://drive.google.com/drive/folders/1dKYhaDJH9lUREo-kUV3AwmTLrxvKO7Ek"
mkdir -p checkpoints
cd checkpoints
python -m pip install --quiet gdown
python -m gdown --folder --remaining-ok "$FOLDER_URL"
echo "checkpoints/fb-test/{medium,large,giant,teleport}/params.pkl"
