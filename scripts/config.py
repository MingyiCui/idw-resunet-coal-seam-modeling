from pathlib import Path

# -----------------------------
# Paths
# -----------------------------
PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_FILE = PROJECT_ROOT / "example_model_ready_inputs_598.xlsx"
OUTPUT_DIR = PROJECT_ROOT / "outputs"

# -----------------------------
# Boundary polygon (closed)
# -----------------------------
BOUNDARY_XY = [
    (37453990.2394, 3951518.0977),
    (37454233.6467, 3951423.8114),
    (37453734.8823, 3950126.8914),
    (37453491.4750, 3950221.1777),
    (37453990.2394, 3951518.0977),
]

# -----------------------------
# Modeling settings
# -----------------------------
GRID_STEP = 5.0
ANGLE_DEG = 21.0
SEED = 42
HOLDOUT_RATIO = 0.20

# -----------------------------
# QC settings
# -----------------------------
K_LOCAL = 16
Z_TH = 3.5
DELTA_TOPBOT = 1.5
DELTA_TV = 1.0

# sample weights
W_MED = 0.5
W_SOFT = 1.0

# -----------------------------
# Baseline settings
# -----------------------------
IDW_K = 12
IDW_P = 2.0
SMOOTH_SIGMA = 1.0
# -----------------------------
# Training settings
# -----------------------------
EPOCHS = 120
LR = 2e-4
LAMBDA_TV = 0.02
LAMBDA_PHYS = 0.2

# anisotropic kernels
K_STRIKE = 11
K_DIP = 7
