#!/usr/bin/env bash
# One-time setup on a fresh RunPod pod (PyTorch template), run from anywhere.
# Pins the same transformers/peft versions as uv.lock; keeps the template's CUDA torch.
set -euo pipefail

# The template's system Python (Ubuntu 24.04) is PEP 668 managed and already holds the CUDA torch;
# the container is disposable, so install next to it instead of building a venv.
export PIP_BREAK_SYSTEM_PACKAGES=1

python -c "import torch; print('torch', torch.__version__, 'cuda', torch.version.cuda, torch.cuda.get_device_name(0))"

pip install -q \
    "transformers==5.27.1" \
    "peft==0.22.0" \
    "accelerate==1.16.0" \
    "sacrebleu==2.6.0" \
    "bert-score==0.3.13" \
    pandas papermill ipykernel
pip uninstall -y -q torchao || true
# The template ships the `kernels` package; transformers then fetches hub kernels at run time,
# which hit HTTP 429 retries mid-generation in the sanity run. Notebook 06 loads the model with
# use_kernels=False (transformers 5.27 defaults to True and fails without the package).
pip uninstall -y -q kernels || true

python -c "import transformers, peft, torch; print('transformers', transformers.__version__, 'peft', peft.__version__, 'torch', torch.__version__)"
