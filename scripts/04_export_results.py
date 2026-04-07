from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from config import K_DIP, K_STRIKE, OUTPUT_DIR
from common import (
    acc_curve, bilinear_sample_np, build_resunet, ensure_dir, summarize_errors,
    xy_to_uv_with_meta
)

ensure_dir(OUTPUT_DIR / "results")
ensure_dir(OUTPUT_DIR / "results" / "origin_tables")

data = np.load(OUTPUT_DIR / "arrays" / "grid_baseline_data.npz")
df_tr = pd.read_pickle(OUTPUT_DIR / "tables" / "df_train.pkl")
df_va = pd.read_pickle(OUTPUT_DIR / "tables" / "df_val.pkl")

grid_meta = {k: data[k] for k in ["U", "V", "UU", "VV", "mask", "cov", "u_min", "v_min", "grid_step", "ux", "uy", "vx", "vy", "x0", "y0"]}
x_full = data["X_full"]
zt0s = data["Zt0s"]
zb0s = data["Zb0s"]
zt0s_out = data["Zt0s_out"]
zb0s_out = data["Zb0s_out"]
mask = data["mask"]

model = build_resunet(input_shape=x_full.shape, k1=K_STRIKE, k2=K_DIP)
model.load_weights(OUTPUT_DIR / "models" / "best_model.weights.h5")

res2 = model(tf.convert_to_tensor(x_full[None, ...], dtype=tf.float32), training=False).numpy()[0]
rt = res2[..., 0]
rb = res2[..., 1]

zt_pred = (zt0s + rt).astype(np.float32)
zb_pred = (zb0s + rb).astype(np.float32)

zt_pred_out = zt_pred.copy()
zb_pred_out = zb_pred.copy()
zt_pred_out[mask == 0] = np.nan
zb_pred_out[mask == 0] = np.nan
tv_pred_out = (zt_pred_out - zb_pred_out).astype(np.float32)

def bilinear_sample(Z, u, v):
    return bilinear_sample_np(Z, u, v, float(data["u_min"]), float(data["v_min"]), float(data["grid_step"]))

ut_tr, vt_tr = xy_to_uv_with_meta(df_tr["X-Top"], df_tr["Y-Top"], grid_meta)
ub_tr, vb_tr = xy_to_uv_with_meta(df_tr["X-Bottom"], df_tr["Y-Bottom"], grid_meta)
ut_va, vt_va = xy_to_uv_with_meta(df_va["X-Top"], df_va["Y-Top"], grid_meta)
ub_va, vb_va = xy_to_uv_with_meta(df_va["X-Bottom"], df_va["Y-Bottom"], grid_meta)

zt_tr_hat = bilinear_sample(zt_pred, ut_tr, vt_tr)
zb_tr_hat = bilinear_sample(zb_pred, ub_tr, vb_tr)
tv_tr_hat = zt_tr_hat - zb_tr_hat

zt_va_hat = bilinear_sample(zt_pred, ut_va, vt_va)
zb_va_hat = bilinear_sample(zb_pred, ub_va, vb_va)
tv_va_hat = zt_va_hat - zb_va_hat

train_out = df_tr.copy()
train_out["Ztop_pred"] = zt_tr_hat
train_out["Zbot_pred"] = zb_tr_hat
train_out["Tv_pred"] = tv_tr_hat
train_out["err_top"] = train_out["Ztop_pred"] - train_out["Z-Top"].astype(float)
train_out["err_bot"] = train_out["Zbot_pred"] - train_out["Z-Bottom"].astype(float)
train_out["err_tv"] = train_out["Tv_pred"] - train_out["True Thickness"].astype(float)
for c in ["err_top", "err_bot", "err_tv"]:
    train_out["abs_" + c] = np.abs(train_out[c])

val_out = df_va.copy()
val_out["Ztop_pred"] = zt_va_hat
val_out["Zbot_pred"] = zb_va_hat
val_out["Tv_pred"] = tv_va_hat
val_out["err_top"] = val_out["Ztop_pred"] - val_out["Z-Top"].astype(float)
val_out["err_bot"] = val_out["Zbot_pred"] - val_out["Z-Bottom"].astype(float)
val_out["err_tv"] = val_out["Tv_pred"] - val_out["True Thickness"].astype(float)
for c in ["err_top", "err_bot", "err_tv"]:
    val_out["abs_" + c] = np.abs(val_out[c])

summary_train = summarize_errors(train_out, "Train")
summary_val = summarize_errors(val_out, "Predict")
df_summary = pd.DataFrame({"Train": summary_train, "Predict": summary_val}).reset_index()
df_summary.columns = ["Metric", "Train", "Predict"]

grid_df = pd.DataFrame({
    "u": data["UU"].ravel(),
    "v": data["VV"].ravel(),
    "mask": mask.ravel().astype(int),
    "Ztop_baseline": zt0s_out.ravel(),
    "Zbot_baseline": zb0s_out.ravel(),
    "Ztop_pred": zt_pred_out.ravel(),
    "Zbot_pred": zb_pred_out.ravel(),
    "Tv_pred": tv_pred_out.ravel(),
})
grid_df["Delta_Ztop"] = grid_df["Ztop_pred"] - grid_df["Ztop_baseline"]
grid_df["Delta_Zbot"] = grid_df["Zbot_pred"] - grid_df["Zbot_baseline"]

auc_rows = []
curve_train = pd.DataFrame({"t(m)": np.linspace(0, 3.0, 200)})
curve_val = pd.DataFrame({"t(m)": np.linspace(0, 3.0, 200)})

for name, col in [("Top", "abs_err_top"), ("Bot", "abs_err_bot"), ("Tv", "abs_err_tv")]:
    t, acc, auc, auc_norm = acc_curve(train_out[col], t_max=3.0)
    curve_train[f"Train_Acc_{name}"] = acc
    auc_rows.append({"Set": "Train", "Var": name, "AUC(m)": auc, "AUC_norm": auc_norm})

    t, acc, auc, auc_norm = acc_curve(val_out[col], t_max=3.0)
    curve_val[f"Predict_Acc_{name}"] = acc
    auc_rows.append({"Set": "Predict", "Var": name, "AUC(m)": auc, "AUC_norm": auc_norm})

auc_score = pd.DataFrame(auc_rows)

with pd.ExcelWriter(OUTPUT_DIR / "results" / "final_outputs.xlsx", engine="openpyxl") as writer:
    df_summary.to_excel(writer, sheet_name="metrics_summary", index=False)
    train_out.to_excel(writer, sheet_name="train_point_errors", index=False)
    val_out.to_excel(writer, sheet_name="val_point_errors", index=False)
    auc_score.to_excel(writer, sheet_name="auc_scores", index=False)
    curve_train.to_excel(writer, sheet_name="auc_curve_train", index=False)
    curve_val.to_excel(writer, sheet_name="auc_curve_val", index=False)
    grid_df.to_excel(writer, sheet_name="predicted_grid", index=False)

grid_in = grid_df[grid_df["mask"] == 1].copy()
top_tbl = grid_in[["u", "v", "Ztop_baseline", "Ztop_pred", "Delta_Ztop"]]
bot_tbl = grid_in[["u", "v", "Zbot_baseline", "Zbot_pred", "Delta_Zbot"]]

scatter_train = pd.DataFrame({
    "Set": "Train",
    "Obs_Ztop": train_out["Z-Top"].astype(float),
    "Pred_Ztop": train_out["Ztop_pred"].astype(float),
    "Obs_Zbot": train_out["Z-Bottom"].astype(float),
    "Pred_Zbot": train_out["Zbot_pred"].astype(float),
    "Obs_Tv": train_out["True Thickness"].astype(float),
    "Pred_Tv": train_out["Tv_pred"].astype(float),
})
scatter_val = pd.DataFrame({
    "Set": "Predict",
    "Obs_Ztop": val_out["Z-Top"].astype(float),
    "Pred_Ztop": val_out["Ztop_pred"].astype(float),
    "Obs_Zbot": val_out["Z-Bottom"].astype(float),
    "Pred_Zbot": val_out["Zbot_pred"].astype(float),
    "Obs_Tv": val_out["True Thickness"].astype(float),
    "Pred_Tv": val_out["Tv_pred"].astype(float),
})
scatter_all = pd.concat([scatter_train, scatter_val], ignore_index=True)

vmin = float(np.nanmin(scatter_all[["Obs_Ztop", "Pred_Ztop", "Obs_Zbot", "Pred_Zbot"]].values))
vmax = float(np.nanmax(scatter_all[["Obs_Ztop", "Pred_Ztop", "Obs_Zbot", "Pred_Zbot"]].values))
line11 = pd.DataFrame({"x": [vmin, vmax], "y": [vmin, vmax]})

with pd.ExcelWriter(OUTPUT_DIR / "results" / "origin_tables" / "origin_plot_tables.xlsx", engine="openpyxl") as writer:
    top_tbl.to_excel(writer, sheet_name="top_baseline_pred", index=False)
    bot_tbl.to_excel(writer, sheet_name="bot_baseline_pred", index=False)
    scatter_train.to_excel(writer, sheet_name="scatter_train", index=False)
    scatter_val.to_excel(writer, sheet_name="scatter_predict", index=False)
    line11.to_excel(writer, sheet_name="line_1to1", index=False)

print("Saved exported results to:", OUTPUT_DIR / "results")
