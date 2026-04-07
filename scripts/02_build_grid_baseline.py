import numpy as np
import pandas as pd

from config import ANGLE_DEG, GRID_STEP, IDW_K, IDW_P, OUTPUT_DIR, SMOOTH_SIGMA, BOUNDARY_XY
from common import build_baseline, build_grid, build_input_tensor, ensure_dir

ensure_dir(OUTPUT_DIR / "arrays")
ensure_dir(OUTPUT_DIR / "tables")
ensure_dir(OUTPUT_DIR / "meta")

df_use = pd.read_pickle(OUTPUT_DIR / "tables" / "df_use.pkl")
df_tr = pd.read_pickle(OUTPUT_DIR / "tables" / "df_train.pkl")

grid_meta = build_grid(df_use, BOUNDARY_XY, GRID_STEP, ANGLE_DEG)
zt0s, zb0s, zt0s_out, zb0s_out = build_baseline(df_tr, grid_meta, IDW_K, IDW_P, SMOOTH_SIGMA)
x_full = build_input_tensor(grid_meta, zt0s, zb0s)

np.savez_compressed(
    OUTPUT_DIR / "arrays" / "grid_baseline_data.npz",
    U=grid_meta["U"], V=grid_meta["V"], UU=grid_meta["UU"], VV=grid_meta["VV"],
    mask=grid_meta["mask"], cov=grid_meta["cov"], u_min=grid_meta["u_min"],
    v_min=grid_meta["v_min"], grid_step=grid_meta["grid_step"], ux=grid_meta["ux"],
    uy=grid_meta["uy"], vx=grid_meta["vx"], vy=grid_meta["vy"], x0=grid_meta["x0"],
    y0=grid_meta["y0"], Zt0s=zt0s, Zb0s=zb0s, Zt0s_out=zt0s_out, Zb0s_out=zb0s_out,
    X_full=x_full
)

grid_table = pd.DataFrame({
    "u": grid_meta["UU"].ravel(),
    "v": grid_meta["VV"].ravel(),
    "mask": grid_meta["mask"].ravel().astype(int),
    "coverage_nn_dist": grid_meta["cov"].ravel(),
    "Ztop_baseline": zt0s_out.ravel(),
    "Zbot_baseline": zb0s_out.ravel(),
})
grid_table.to_csv(OUTPUT_DIR / "tables" / "baseline_grid_table.csv", index=False, encoding="utf-8-sig")

print("Saved grid, baseline surfaces, and model inputs to:", OUTPUT_DIR / "arrays")
