import time

import numpy as np
import pandas as pd
import tensorflow as tf

from config import EPOCHS, K_DIP, K_STRIKE, LAMBDA_PHYS, LAMBDA_TV, LR, OUTPUT_DIR, SEED, W_MED, W_SOFT
from common import (
    bilinear_sample_tf, build_resunet, ensure_dir, point_weight, xy_to_uv_with_meta
)

np.random.seed(SEED)
tf.random.set_seed(SEED)

ensure_dir(OUTPUT_DIR / "models")
ensure_dir(OUTPUT_DIR / "logs")

data = np.load(OUTPUT_DIR / "arrays" / "grid_baseline_data.npz")
df_tr = pd.read_pickle(OUTPUT_DIR / "tables" / "df_train.pkl")
df_va = pd.read_pickle(OUTPUT_DIR / "tables" / "df_val.pkl")

grid_meta = {k: data[k] for k in ["U", "V", "UU", "VV", "mask", "cov", "u_min", "v_min", "grid_step", "ux", "uy", "vx", "vy", "x0", "y0"]}
zt0s = data["Zt0s"]
zb0s = data["Zb0s"]
x_full = data["X_full"]

ut_tr, vt_tr = xy_to_uv_with_meta(df_tr["X-Top"], df_tr["Y-Top"], grid_meta)
ub_tr, vb_tr = xy_to_uv_with_meta(df_tr["X-Bottom"], df_tr["Y-Bottom"], grid_meta)
ut_va, vt_va = xy_to_uv_with_meta(df_va["X-Top"], df_va["Y-Top"], grid_meta)
ub_va, vb_va = xy_to_uv_with_meta(df_va["X-Bottom"], df_va["Y-Bottom"], grid_meta)

w_tr = np.array([point_weight(str(x), w_soft=W_SOFT, w_med=W_MED) for x in df_tr["outlier_level"]], np.float32)
w_va = np.array([point_weight(str(x), w_soft=W_SOFT, w_med=W_MED) for x in df_va["outlier_level"]], np.float32)

to_tf = lambda x: tf.constant(np.asarray(x, dtype=np.float32))

ut_tr_tf, vt_tr_tf = to_tf(ut_tr), to_tf(vt_tr)
ub_tr_tf, vb_tr_tf = to_tf(ub_tr), to_tf(vb_tr)
ut_va_tf, vt_va_tf = to_tf(ut_va), to_tf(vt_va)
ub_va_tf, vb_va_tf = to_tf(ub_va), to_tf(vb_va)

ztt_tr_tf = to_tf(df_tr["Z-Top"])
zbb_tr_tf = to_tf(df_tr["Z-Bottom"])
ztt_va_tf = to_tf(df_va["Z-Top"])
zbb_va_tf = to_tf(df_va["Z-Bottom"])

w_tr_tf, w_va_tf = to_tf(w_tr), to_tf(w_va)
zt0_tf = tf.constant(zt0s[None, ...], tf.float32)
zb0_tf = tf.constant(zb0s[None, ...], tf.float32)
x_full_tf = tf.convert_to_tensor(x_full[None, ...], dtype=tf.float32)
mask_tf = tf.constant(data["mask"][None, ...], tf.float32)
u_min_tf = tf.constant(np.float32(data["u_min"]))
v_min_tf = tf.constant(np.float32(data["v_min"]))
step_tf = tf.constant(np.float32(data["grid_step"]))

model = build_resunet(input_shape=x_full.shape, k1=K_STRIKE, k2=K_DIP)
optimizer = tf.keras.optimizers.Adam(learning_rate=LR)

def total_variation_loss(res2):
    return tf.reduce_mean(tf.image.total_variation(res2))

@tf.function
def compute_losses(res2):
    rt = res2[..., 0]
    rb = res2[..., 1]

    zt_pred_grid = zt0_tf + rt
    zb_pred_grid = zb0_tf + rb

    zt_tr_hat = bilinear_sample_tf(zt_pred_grid, ut_tr_tf, vt_tr_tf, u_min_tf, v_min_tf, step_tf)
    zb_tr_hat = bilinear_sample_tf(zb_pred_grid, ub_tr_tf, vb_tr_tf, u_min_tf, v_min_tf, step_tf)
    zt_va_hat = bilinear_sample_tf(zt_pred_grid, ut_va_tf, vt_va_tf, u_min_tf, v_min_tf, step_tf)
    zb_va_hat = bilinear_sample_tf(zb_pred_grid, ub_va_tf, vb_va_tf, u_min_tf, v_min_tf, step_tf)

    loss_tr = tf.reduce_sum(w_tr_tf * (tf.abs(zt_tr_hat - ztt_tr_tf) + tf.abs(zb_tr_hat - zbb_tr_tf))) / (tf.reduce_sum(w_tr_tf) + 1e-6)
    loss_va = tf.reduce_sum(w_va_tf * (tf.abs(zt_va_hat - ztt_va_tf) + tf.abs(zb_va_hat - zbb_va_tf))) / (tf.reduce_sum(w_va_tf) + 1e-6)

    tv = total_variation_loss(res2)
    thickness = zt_pred_grid - zb_pred_grid
    phys = tf.reduce_sum(tf.nn.relu(-thickness) * mask_tf) / (tf.reduce_sum(mask_tf) + 1e-6)

    total_tr = loss_tr + LAMBDA_TV * tv + LAMBDA_PHYS * phys
    total_va = loss_va + LAMBDA_TV * tv + LAMBDA_PHYS * phys
    return total_tr, total_va, loss_tr, loss_va, tv, phys

@tf.function
def train_step():
    with tf.GradientTape() as tape:
        res2 = model(x_full_tf, training=True)
        total_tr, total_va, loss_tr, loss_va, tv, phys = compute_losses(res2)
    grads = tape.gradient(total_tr, model.trainable_variables)
    optimizer.apply_gradients(zip(grads, model.trainable_variables))
    return total_tr, total_va, loss_tr, loss_va, tv, phys

best_path = OUTPUT_DIR / "models" / "best_model.weights.h5"
best_val = np.inf
log_rows = []

t0 = time.time()
for epoch in range(1, EPOCHS + 1):
    total_tr, total_va, loss_tr, loss_va, tv, phys = train_step()

    res2 = model(x_full_tf, training=False)
    rt = res2[..., 0]
    rb = res2[..., 1]
    zt_grid = zt0_tf + rt
    zb_grid = zb0_tf + rb

    zt_tr_hat = bilinear_sample_tf(zt_grid, ut_tr_tf, vt_tr_tf, u_min_tf, v_min_tf, step_tf)
    zb_tr_hat = bilinear_sample_tf(zb_grid, ub_tr_tf, vb_tr_tf, u_min_tf, v_min_tf, step_tf)
    zt_va_hat = bilinear_sample_tf(zt_grid, ut_va_tf, vt_va_tf, u_min_tf, v_min_tf, step_tf)
    zb_va_hat = bilinear_sample_tf(zb_grid, ub_va_tf, vb_va_tf, u_min_tf, v_min_tf, step_tf)

    mae_tr = 0.5 * (tf.reduce_mean(tf.abs(zt_tr_hat - ztt_tr_tf)) + tf.reduce_mean(tf.abs(zb_tr_hat - zbb_tr_tf)))
    mae_va = 0.5 * (tf.reduce_mean(tf.abs(zt_va_hat - ztt_va_tf)) + tf.reduce_mean(tf.abs(zb_va_hat - zbb_va_tf)))

    row = {
        "epoch": epoch,
        "train_total": float(total_tr.numpy()),
        "val_total": float(total_va.numpy()),
        "train_data": float(loss_tr.numpy()),
        "val_data": float(loss_va.numpy()),
        "tv": float(tv.numpy()),
        "phys": float(phys.numpy()),
        "train_MAE_mean": float(mae_tr.numpy()),
        "val_MAE_mean": float(mae_va.numpy()),
    }
    log_rows.append(row)

    if row["val_MAE_mean"] < best_val:
        best_val = row["val_MAE_mean"]
        model.save_weights(best_path)

    if epoch == 1 or epoch % 10 == 0 or epoch == EPOCHS:
        print(
            f"Epoch {epoch:03d} | train_total={row['train_total']:.4f} "
            f"val_total={row['val_total']:.4f} | trainMAE={row['train_MAE_mean']:.4f} "
            f"valMAE={row['val_MAE_mean']:.4f}"
        )

df_log = pd.DataFrame(log_rows)
df_log.to_csv(OUTPUT_DIR / "logs" / "training_log.csv", index=False, encoding="utf-8-sig")
df_log.to_excel(OUTPUT_DIR / "logs" / "training_log.xlsx", index=False)

print("Best val_MAE_mean:", best_val)
print("Elapsed time (min):", (time.time() - t0) / 60.0)
