#!/usr/bin/env bash
set -e

CDPATH= cd -- "$(dirname -- "$0")/../.."

conda create -n waymo python=3.10 pip

conda run -n waymo --no-capture-output python -m pip install \
    waymo-open-dataset-tf-2-12-0==1.6.5 \
    protobuf==3.20.3 \
    tensorflow-metadata==1.13.1 \
    googleapis-common-protos==1.73.0

conda run -n waymo --no-capture-output \
    python pointcept/datasets/preprocessing/waymo/preprocess_waymo.py \
    --dataset_root "$WAYMO_RAW_DIR" \
    --output_root "$PROCESSED_WAYMO_DIR" \
    --splits training validation \
    --num_workers "${NUM_WORKERS:-4}"

ln -sT "$PROCESSED_WAYMO_DIR" data/waymo
