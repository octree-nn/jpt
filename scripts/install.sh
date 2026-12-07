#!/usr/bin/env bash
set -e

cd "$(dirname "$0")/.."
PYTHON="${PYTHON:-python}"
# Build tools installed by pip must come from the selected Python environment.
PYTHON="$("$PYTHON" -c 'import sys; print(sys.executable)')"
export PATH="$(dirname "$PYTHON"):$PATH"
export MAX_JOBS="${MAX_JOBS:-8}"
export PYTHONUNBUFFERED=1

echo "[1/5] Installing Python dependencies (Python: $PYTHON)"
"$PYTHON" -m pip install -r requirements.txt

echo "[2/5] Checking CUDA Toolkit and GPU build targets"
ninja_version="$(ninja --version)"
echo "Using Ninja $ninja_version; MAX_JOBS=$MAX_JOBS"
CUDA_HOME="$("$PYTHON" - <<'PY'
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path
import torch
from torch.utils.cpp_extension import _get_cuda_arch_flags

if not torch.version.cuda:
    raise SystemExit("CUDA-enabled PyTorch is required.")
if not os.environ.get("TORCH_CUDA_ARCH_LIST") and not torch.cuda.device_count():
    raise SystemExit("No GPU is visible. Set TORCH_CUDA_ARCH_LIST for the target GPU (e.g. 12.0 for RTX 5090).")
arch_flags = _get_cuda_arch_flags()
print(f"PyTorch: {torch.__version__} (CUDA {torch.version.cuda})", file=sys.stderr)
print(f"CUDA build targets: {' '.join(arch_flags)}", file=sys.stderr)


def compatible(root):
    nvcc = root / "bin/nvcc"
    if not nvcc.is_file():
        return False
    if not os.access(nvcc, os.X_OK):
        raise SystemExit(f"CUDA compiler is not executable: {nvcc}")
    version = subprocess.check_output([str(nvcc), "--version"], text=True)
    major = re.search(r"release (\d+)\.", version)
    if not major:
        raise SystemExit(f"Cannot determine CUDA version from {nvcc}.")
    if major.group(1) != torch.version.cuda.split(".")[0]:
        return False
    probe = subprocess.run(
        [str(nvcc), "--dryrun", "-x", "cu", "-c", "/dev/null", "-o", "/dev/null", *arch_flags],
        capture_output=True, text=True,
    )
    if probe.returncode and "Unsupported gpu architecture" not in probe.stderr:
        raise SystemExit(probe.stderr.strip())
    return probe.returncode == 0


explicit = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
nvcc = shutil.which("nvcc")
roots = [Path(explicit)] if explicit else [Path(sys.prefix)]
if not explicit:
    if nvcc:
        roots.append(Path(nvcc).resolve().parent.parent)
    roots.append(Path("/usr/local/cuda"))
home = next((root for root in roots if compatible(root)), None)
if home is None:
    home = Path(sys.prefix)
    conda = next((path for path in (os.environ.get("CONDA_EXE"), shutil.which("conda"))
                  if path and os.access(path, os.X_OK)), None)
    if not conda or not (home / "conda-meta").is_dir():
        raise SystemExit("Automatic CUDA Toolkit installation requires Conda and a Conda Python environment.")
    print(f"Installing CUDA Toolkit {torch.version.cuda} into {home}...", file=sys.stderr)
    subprocess.run(
        [conda, "install", "--yes", "--prefix", str(home), "-c", "nvidia",
         f"cuda-toolkit={torch.version.cuda}", "gcc_linux-64=14", "gxx_linux-64=14"],
        stdout=sys.stderr, check=True,
    )
    if not compatible(home):
        raise SystemExit("Installed CUDA Toolkit still cannot compile the requested GPU targets.")
print(home.resolve())
PY
)"
export CUDA_HOME
export PATH="$CUDA_HOME/bin:$PATH"
# Conda keeps nvcc at the environment root, but headers/libraries under targets.
cuda_target="$CUDA_HOME/targets/$(uname -m)-linux"
if [[ -d "$cuda_target/include" ]]; then
    export CPATH="$cuda_target/include${CPATH:+:$CPATH}"
    export LIBRARY_PATH="$cuda_target/lib${LIBRARY_PATH:+:$LIBRARY_PATH}"
fi
# Conda installation does not activate the new host compilers in this shell.
cuda_compiler="$CUDA_HOME/bin/$(uname -m)-conda-linux-gnu"
if [[ -x "$cuda_compiler-cc" ]]; then
    export CC="${CC:-$cuda_compiler-cc}"
fi
if [[ -x "$cuda_compiler-c++" ]]; then
    export CXX="${CXX:-$cuda_compiler-c++}"
fi
echo "Using CUDA_HOME=$CUDA_HOME; MAX_JOBS=$MAX_JOBS"

echo "[3/5] Installing FlashAttention (uses a prebuilt wheel when available)"
# Upstream selects the wheel for this Python, torch and C++ ABI, or builds from source.
# Keep the wheel in temporary storage: upstream uses os.rename, which cannot cross filesystems.
"$PYTHON" -m pip install -v --no-cache-dir --no-build-isolation --no-deps flash-attn==2.8.3
echo "[4/5] Building pointops and pointgroup_ops with $MAX_JOBS parallel jobs; Ninja shows [completed/total] progress"
echo "Override parallelism with MAX_JOBS=<jobs> bash scripts/install.sh"
# Build against the installed torch instead of an isolated environment without it.
"$PYTHON" -m pip install -v --no-build-isolation --no-deps -e ./libs/pointops ./libs/pointgroup_ops
echo "[5/5] Checking CUDA extension imports and training entry point"
"$PYTHON" -c 'import torch; import pointops._C; import flash_attn; from pointgroup_ops import ballquery_batch_p, bfs_cluster'
PYTHONPATH="$(pwd)${PYTHONPATH:+:$PYTHONPATH}" "$PYTHON" tools/train.py --help
echo "Pointcept installation and import checks passed in ${SECONDS}s."
