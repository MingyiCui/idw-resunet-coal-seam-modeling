import subprocess
import sys
from pathlib import Path

root = Path(__file__).resolve().parent
scripts = [
    root / "scripts" / "01_preprocess_qc.py",
    root / "scripts" / "02_build_grid_baseline.py",
    root / "scripts" / "03_train_resunet.py",
    root / "scripts" / "04_export_results.py",
]

for script in scripts:
    print(f"Running {script.name} ...")
    subprocess.check_call([sys.executable, str(script)])

print("Pipeline completed.")
