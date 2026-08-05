"""
Training configuration for Fake News Detection using BERT.
"""

from pathlib import Path
import torch

# ==========================================================
# Project Paths
# ==========================================================

PROJECT_ROOT = Path("/content/drive/MyDrive/Fake-News-Detection-BERT")

DATA_PATH = PROJECT_ROOT / "dataset" / "processed" / "news_dataset.csv"

MODEL_DIR = PROJECT_ROOT / "models"

RESULTS_DIR = PROJECT_ROOT / "results"

LOG_DIR = RESULTS_DIR / "logs"

METRICS_DIR = RESULTS_DIR / "metrics"

# Create folders if they don't exist
MODEL_DIR.mkdir(parents=True, exist_ok=True)
LOG_DIR.mkdir(parents=True, exist_ok=True)
METRICS_DIR.mkdir(parents=True, exist_ok=True)

# ==========================================================
# Model Configuration
# ==========================================================

MODEL_NAME = "bert-base-uncased"

MAX_LENGTH = 256

NUM_CLASSES = 2

# ==========================================================
# Training Hyperparameters
# ==========================================================

TRAIN_BATCH_SIZE = 16

VALID_BATCH_SIZE = 16

EPOCHS = 3

LEARNING_RATE = 2e-5

WEIGHT_DECAY = 0.01

# ==========================================================
# Data Split
# ==========================================================

TEST_SIZE = 0.20

RANDOM_STATE = 42

# ==========================================================
# Early Stopping
# ==========================================================

PATIENCE = 2

# ==========================================================
# Device
# ==========================================================

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 50)
print("Training Configuration Loaded")
print("=" * 50)
print(f"Device        : {DEVICE}")
print(f"Model         : {MODEL_NAME}")
print(f"Max Length    : {MAX_LENGTH}")
print(f"Epochs        : {EPOCHS}")
print(f"Learning Rate : {LEARNING_RATE}")
print("=" * 50)