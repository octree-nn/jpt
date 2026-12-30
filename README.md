# Just Point Transformers <!-- omit from toc -->


![Just Point Transformers (JPT)](teaser.jpg)

**How simple can a state-of-the-art point transformer be?**

I kept coming back to this question after creating [OctFormer](https://arxiv.org/abs/2305.03045) and co-authoring [PTv3](https://arxiv.org/abs/2312.10035).
Both models use multiscale backbones and rely on sparse convolutions to encode relative point positions.
PTv3 even switches among four space-filling curves.

[**Just Point Transformers (JPT)**](https://arxiv.org/abs/2612.11389) is my answer.

- No sparse convolutions ([PTv3](https://arxiv.org/abs/2312.10035), [LitePT](https://arxiv.org/abs/2512.13689))
- No sparse CNN teacher ([Volt](https://arxiv.org/abs/2604.19609))
- No multiscale backbone ([PTv3](https://arxiv.org/abs/2312.10035), [LitePT](https://arxiv.org/abs/2512.13689), [OctFormer](https://arxiv.org/abs/2305.03045))
- No switching between space-filling curves ([PTv3](https://arxiv.org/abs/2312.10035), [LitePT](https://arxiv.org/abs/2512.13689))

Even without these components, JPT achieves **state-of-the-art results on Waymo, nuScenes, and Structured3D**.

[Get started with JPT](#1-installation) · [Download trained models and training logs from Hugging Face](https://huggingface.co/wangps/jpt/tree/main)


## Contents <!-- omit from toc -->

- [1. Installation](#1-installation)
- [2. Waymo Segmentation](#2-waymo-segmentation)
- [3. NuScenes Segmentation](#3-nuscenes-segmentation)
- [4. Structured3D Segmentation](#4-structured3d-segmentation)
- [5. ScanNet/ScanNet200 Segmentation](#5-scannetscannet200-segmentation)
- [6. ScanNet Instance Segmentation](#6-scannet-instance-segmentation)
- [7. Acknowledgements](#7-acknowledgements)



## 1. Installation

The code has been tested on Ubuntu 22.04 with Python 3.12 and CUDA 12.8/12.9.
The experiments are conducted on 4 Nvidia RTX 5090 GPUs, each with 32 GB of memory.
Other environments may also work if dependencies and CUDA versions are configured correctly.

In your Python 3.12 environment, run the following commands from the repository root:

```bash
# optional: create an environment first
conda create -n jpt python=3.12 -y
conda activate jpt

# install dependencies
bash scripts/install.sh
```

If you encounter any installation issues, ask your coding agent to consult this script and install the dependencies.


## 2. Waymo Segmentation

### 2.1 Data Preparation
Download [Waymo Perception v1.4.3](https://waymo.com/open/download/) and place the downloaded `.tfrecord` files in `training/`, `validation/` and `testing/` under `WAYMO_RAW_DIR`.

With Conda available, run the following command from the repository root. The script preprocesses the training and validation splits and creates a `data/waymo` link to the output.

```bash
WAYMO_RAW_DIR=/path/to/waymo-raw \
PROCESSED_WAYMO_DIR=/path/to/waymo-processed \
NUM_WORKERS=4 \
bash scripts/data/waymo.sh
```

### 2.2 Experiments

Run the following command to train and evaluate the model on Waymo Segmentation. The script will create an experiment folder in `exp/waymo` and save the training config, log, tensorboard, and checkpoints.

```bash
# train and evaluate JPT-S
bash scripts/train.sh -g 4 -d waymo -c semseg-jpt-v1m1-small -n semseg-jpt-v1m1-small

# train and evaluate JPT-B
bash scripts/train.sh -g 4 -d waymo -c semseg-jpt-v1m1-base -n semseg-jpt-v1m1-base
```

## 3. NuScenes Segmentation

### 3.1 Data Preparation

Download [nuScenes v1.0](https://www.nuscenes.org/nuscenes#download), including the full trainval and test splits and lidarseg annotations. Extract the archives under `NUSCENES_DIR`, with `samples/`, `sweeps/`, `lidarseg/`, `maps/`, `v1.0-trainval/` and `v1.0-test/` at the data root.

Run the following command from the repository root. The script installs preprocessing dependencies, generates information files for the train, val and test splits, and links the raw data and processed information under `data/nuscenes`.

```bash
NUSCENES_DIR=/path/to/nuscenes-raw \
PROCESSED_NUSCENES_DIR=/path/to/nuscenes-processed \
bash scripts/data/nuscenes.sh
```

Alternatively, download the [preprocessed information files](https://huggingface.co/datasets/Pointcept/nuscenes-compressed) after accepting the official dataset license. Place them in `PROCESSED_NUSCENES_DIR/info/`, link the raw data to `PROCESSED_NUSCENES_DIR/raw`, and link the processed directory to `data/nuscenes`.

The resulting directory structure is:

```text
data/nuscenes/
├── info/
│   ├── nuscenes_infos_10sweeps_train.pkl
│   ├── nuscenes_infos_10sweeps_val.pkl
│   └── nuscenes_infos_10sweeps_test.pkl
└── raw/
    ├── samples/
    ├── sweeps/
    ├── lidarseg/
    ├── maps/
    ├── v1.0-trainval/
    └── v1.0-test/
```

### 3.2 Experiments

Run the following commands to train and evaluate the models on nuScenes Segmentation. The script will create an experiment folder in `exp/nuscenes` and save the training config, log, tensorboard, and checkpoints.

```bash
# train and evaluate JPT-S
bash scripts/train.sh -g 4 -d nuscenes -c semseg-jpt-v1m1-small -n semseg-jpt-v1m1-small

# train and evaluate JPT-B
bash scripts/train.sh -g 4 -d nuscenes -c semseg-jpt-v1m1-base -n semseg-jpt-v1m1-base
```


## 4. Structured3D Segmentation

### 4.1 Data Preparation

Download the Structured3D panorama and full perspective ZIP files by completing the [official download form](https://docs.google.com/forms/d/e/1FAIpQLSc0qtvh4vHSoZaW6UvlXYy79MbcGdZfICjh4_t4bYofQIVIdw/viewform?pli=1). Place all downloaded archives in `STRUCT3D_DIR` without extracting them.

Run the following command from the repository root. The script fuses perspective and panorama views and downsamples the point clouds using a 0.01 m grid. Adjust `NUM_WORKERS` according to the available memory.

```bash
STRUCT3D_DIR=/path/to/structured3d-raw \
PROCESSED_STRUCT3D_DIR=/path/to/structured3d-processed \
bash scripts/data/structured3d.sh
```

<!-- Following [Swin3D](https://arxiv.org/abs/2304.06906), we retain 25 of the original 40 categories with frequencies above 0.001. -->

Alternatively, download the [preprocessed dataset](https://huggingface.co/datasets/Pointcept/structured3d-compressed) after accepting the official dataset license. It includes both perspective and panorama views and requires 471.7 GB after extraction. Run the following command from the download directory to extract the archives:

```bash
find . -name '*.tar.gz' -print0 | xargs -0 -P 15 -I {} tar -xzvf {}
```

Finally, run the following commands from the repository root to link the processed dataset to `data/structured3d`:

```bash
PROCESSED_STRUCT3D_DIR=/path/to/structured3d-processed
ln -s "$PROCESSED_STRUCT3D_DIR" data/structured3d
```

### 4.2 Experiments

Run the following commands to train and evaluate the models on Structured3D Segmentation. The script will create an experiment folder in `exp/structured3d` and save the training config, log, tensorboard, and checkpoints.

```bash
# train and evaluate JPT-S
bash scripts/train.sh -g 4 -d structured3d -c semseg-jpt-v1m1-small -n semseg-jpt-v1m1-small

# train and evaluate JPT-B
bash scripts/train.sh -g 4 -d structured3d -c semseg-jpt-v1m1-base -n semseg-jpt-v1m1-base
```

## 5. ScanNet/ScanNet200 Segmentation

### 5.1 Data Preparation

Download the [ScanNet v2 dataset](http://www.scan-net.org/) and place the `scans/` and `scans_test/` directories under `RAW_SCANNET_DIR`.

Run the following commands from the repository root. The script generates point clouds, normals, semantic labels, and instance labels. The same processed dataset is used for both ScanNet20 and ScanNet200. Adjust `--num_workers` according to the available memory.

```bash
RAW_SCANNET_DIR=/path/to/scannet-raw
PROCESSED_SCANNET_DIR=/path/to/scannet-processed
python pointcept/datasets/preprocessing/scannet/preprocess_scannet.py \
    --dataset_root "$RAW_SCANNET_DIR" \
    --output_root "$PROCESSED_SCANNET_DIR" \
    --num_workers 4
```

Alternatively, download the [preprocessed dataset](https://huggingface.co/datasets/Pointcept/scannet-compressed) after accepting the official dataset license and extract it to `PROCESSED_SCANNET_DIR`.

Finally, run the following commands from the repository root to link the processed dataset to `data/scannet`:

```bash
PROCESSED_SCANNET_DIR=/path/to/scannet-processed
ln -s "$PROCESSED_SCANNET_DIR" data/scannet
```

### 5.2 Experiments

Run the following commands to train and evaluate the models on ScanNet20 and ScanNet200 Segmentation. The script will create experiment folders in `exp/scannet` and `exp/scannet200`, respectively, and save the training config, log, tensorboard, and checkpoints.

```bash
# train and evaluate JPT-S on ScanNet20
bash scripts/train.sh -g 4 -d scannet -c semseg-jpt-v1m1-small -n semseg-jpt-v1m1-small

# train and evaluate JPT-B on ScanNet20
bash scripts/train.sh -g 4 -d scannet -c semseg-jpt-v1m1-base -n semseg-jpt-v1m1-base

# train and evaluate JPT-S on ScanNet200
bash scripts/train.sh -g 4 -d scannet200 -c semseg-jpt-v1m1-small -n semseg-jpt-v1m1-small

# train and evaluate JPT-B on ScanNet200
bash scripts/train.sh -g 4 -d scannet200 -c semseg-jpt-v1m1-base -n semseg-jpt-v1m1-base
```

## 6. ScanNet Instance Segmentation

The data preparation for ScanNet Instance Segmentation is the same as for ScanNet Segmentation. Please refer to [5.1 Data Preparation](#51-data-preparation) for instructions.

Run the following commands to train and evaluate the models on ScanNet Instance Segmentation. The script will create an experiment folder in `exp/scannet` and save the training config, log, tensorboard, and checkpoints.

```bash
# train and evaluate JPT-S
bash scripts/train.sh -g 4 -d scannet \
    -c insseg-pointgroup-v1m2-0-jpt-v1m1-small \
    -n insseg-pointgroup-v1m2-0-jpt-v1m1-small

# train and evaluate JPT-B
bash scripts/train.sh -g 4 -d scannet \
    -c insseg-pointgroup-v1m2-0-jpt-v1m1-base \
    -n insseg-pointgroup-v1m2-0-jpt-v1m1-base
```


## 7. Acknowledgements

The code is built on [Pointcept](https://github.com/Pointcept/Pointcept), we thank the authors for their contributions.
