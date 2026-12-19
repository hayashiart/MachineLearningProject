"""LeafScan configuration: paths, device and default hyperparameters."""
from pathlib import Path

import torch

# --- Paths (relative to the project root) ---------------------------------
ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data" / "raw"          # one sub-folder per class
RUNS_DIR = ROOT / "runs"                  # checkpoints, curves, reports
SPLIT_FILE = RUNS_DIR / "split.json"
FIELD_DIR = ROOT / "data" / "field"        # real-world photos: field/train and field/test

# --- Device: NVIDIA GPU, then Apple GPU (MPS), then CPU --------------------
if torch.cuda.is_available():
    DEVICE = torch.device("cuda")
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    DEVICE = torch.device("mps")
else:
    DEVICE = torch.device("cpu")

# --- Data ------------------------------------------------------------------
IMG_SIZE = 224
MEAN = [0.485, 0.456, 0.406]              # ImageNet statistics
STD = [0.229, 0.224, 0.225]
VAL_FRACTION = 0.15
TEST_FRACTION = 0.15
SEED = 42

# --- Training defaults -----------------------------------------------------
MODEL_NAME = "efficientnet_b0"
BATCH_SIZE = 32
NUM_WORKERS = 4
HEAD_EPOCHS = 2                           # phase 1: backbone frozen
FINETUNE_EPOCHS = 10                      # phase 2: all layers
HEAD_LR = 1e-3
FINETUNE_LR = 1e-4
WEIGHT_DECAY = 1e-4
LABEL_SMOOTHING = 0.1

# --- Server ----------------------------------------------------------------
CONFIDENCE_THRESHOLD = 0.6                # below this the result is "uncertain"
