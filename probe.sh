#!/usr/bin/env bash
# Environment probe: run this first inside the ModelScope Notebook terminal.
set -u
echo "===== nvidia-smi ====="
nvidia-smi --query-gpu=name,memory.total,memory.used,driver_version --format=csv || echo "nvidia-smi not found"
echo "===== cpu / mem ====="
nproc
free -g | head -2
echo "===== disk (/mnt/workspace) ====="
df -h /mnt/workspace 2>/dev/null || df -h .
echo "===== python / torch ====="
python -c "import sys, torch; print('python', sys.version.split()[0]); print('torch', torch.__version__, 'cuda', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')"
echo "===== numpy / sklearn ====="
python -c "import numpy, sklearn; print('numpy', numpy.__version__, 'sklearn', sklearn.__version__)" 2>&1 || echo "MISSING numpy/sklearn -> pip install -r requirements.txt"
echo "===== workspace content ====="
ls -la /mnt/workspace 2>/dev/null | head -20
