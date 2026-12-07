#!/usr/bin/env bash
set -e

CDPATH= cd -- "$(dirname -- "$0")/../.."

PYTHONPATH=./ python pointcept/datasets/preprocessing/structured3d/preprocess_structured3d.py \
    --dataset_root "$STRUCT3D_DIR" \
    --output_root "$PROCESSED_STRUCT3D_DIR" \
    --num_workers "${NUM_WORKERS:-4}" \
    --grid_size 0.01 \
    --fuse_prsp \
    --fuse_pano
