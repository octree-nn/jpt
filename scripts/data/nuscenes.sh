#!/usr/bin/env bash
set -e

CDPATH= cd -- "$(dirname -- "$0")/../.."

python -m pip install nuscenes-devkit pyquaternion
python pointcept/datasets/preprocessing/nuscenes/preprocess_nuscenes_info.py \
    --dataset_root "$NUSCENES_DIR" \
    --output_root "$PROCESSED_NUSCENES_DIR" \
    --max_sweeps "${MAX_SWEEPS:-10}" \
    --with_camera

ln -sT "$NUSCENES_DIR" "$PROCESSED_NUSCENES_DIR/raw"
ln -sT "$PROCESSED_NUSCENES_DIR" data/nuscenes
