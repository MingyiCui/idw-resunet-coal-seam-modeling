import json
import math
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from matplotlib.path import Path as MplPath
from scipy.ndimage import gaussian_filter
from scipy.spatial import cKDTree
from tensorflow.keras import Model, layers


def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)


def kdtree_query(tree, x, k, workers=-1):
    try:
        return tree.query(x, k=k, workers=workers)
    except TypeError:
        return tree.query(x, k=k, n_jobs=workers)


def load_source_table(excel_path):
    df = pd.read_excel(excel_path, sheet_name=0)
    df.columns = [str(c).strip() for c in df.columns]
    required = ["Well", "X-Top", "Y-Top", "Z-Top", "X-Bottom", "Y-Bottom", "Z-Bottom", "True Thickness"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    return df


def apply_boundary_filter(df, boundary_xy):
    df = df.dropna(subset=["X-Top", "Y-Top", "Z-Top", "X-Bottom", "Y-Bottom", "Z-Bottom", "True Thickness"]).copy()
    df["X-mid"] = 0.5 * (df["X-Top"].astype(float) + df["X-Bottom"].astype(float))
    df["Y-mid"] = 0.5 * (df["Y-Top"].astype(float) + df["Y-Bottom"].astype(float))
    poly = MplPath(np.array(boundary_xy, float))
    inside = poly.contains_points(df[["X-mid", "Y-mid"]].to_numpy(float))
    return df.loc[inside].reset_index(drop=True)


def local_jump_flag(xy, v, k=16, z_th=3.5, abs_th=1.0):
    v = np.asarray(v, float)
    tree = cKDTree(np.asarray(xy, float))
    _, idx = kdtree_query(tree, np.asarray(xy, float), k=min(k + 1, len(v)), workers=-1)
    nb = idx[:, 1:]
    nbv = v[nb]
    med = np.nanmedian(nbv, axis=1)
    mad = np.nanmedian(np.abs(nbv - med[:, None]), axis=1)
    scale = 1.4826 * mad + 1e-6
    delta = v - med
    z = delta / scale
    flag = (np.abs(z) > z_th) & (np.abs(delta) > abs_th)
    flag = flag | np.isnan(v)
    return flag


def build_qc_table(df, k_local, z_th, delta_topbot, delta_tv):
    xy_top = df[["X-Top", "Y-Top"]].to_numpy(float)
    xy_bot = df[["X-Bottom", "Y-Bottom"]].to_numpy(float)
    xy_mid = df[["X-mid", "Y-mid"]].to_numpy(float)

    z_top = df["Z-Top"].to_numpy(float)
    z_bot = df["Z-Bottom"].to_numpy(float)
    tv = df["True Thickness"].to_numpy(float)

    flag_tv_nonpos = ~(tv > 0)
    flag_top_le_bot = ~(z_top > z_bot)
    flag_phys = flag_tv_nonpos | flag_top_le_bot

    flag_top = local_jump_flag(xy_top, z_top, k=k_local, z_th=z_th, abs_th=delta_topbot)
    flag_bot = local_jump_flag(xy_bot, z_bot, k=k_local, z_th=z_th, abs_th=delta_topbot)
    flag_tv = local_jump_flag(xy_mid, tv, k=k_local, z_th=z_th, abs_th=delta_tv)

    reasons = []
    for i in range(len(df)):
        r = []
        if flag_tv_nonpos[i]:
            r.append("Tv<=0_or_NaN")
        if flag_top_le_bot[i]:
            r.append("Top<=Bot_or_NaN")
        if flag_top[i]:
            r.append("LocalJump_Top")
        if flag_bot[i]:
            r.append("LocalJump_Bot")
        if flag_tv[i]:
            r.append("LocalJump_Tv")
        reasons.append(";".join(r))

    def level_from_reason(reason):
        if ("Tv<=0" in reason) or ("Top<=Bot" in reason):
            return "HARD"
        if ("LocalJump_Top" in reason) and ("LocalJump_Bot" in reason):
            return "HARD"
        if ("LocalJump_Top" in reason) or ("LocalJump_Bot" in reason):
            return "MEDIUM"
        if "LocalJump_Tv" in reason:
            return "SOFT"
        return "NA"

    out = df.copy()
    out["outlier_reason"] = reasons
    out["outlier_level"] = out["outlier_reason"].apply(level_from_reason)
    out["is_outlier"] = out["outlier_level"] != "NA"
    return out


def split_train_val(df_use, holdout_ratio=0.2, seed=42):
    idx = np.arange(len(df_use))
    rng = np.random.default_rng(seed)
    rng.shuffle(idx)
    n_val = int(round(len(idx) * holdout_ratio))
    val_idx = idx[:n_val]
    trn_idx = idx[n_val:]
    df_tr = df_use.iloc[trn_idx].reset_index(drop=True)
    df_va = df_use.iloc[val_idx].reset_index(drop=True)
    return df_tr, df_va, trn_idx, val_idx


def prepare_uv_transform(boundary_xy, angle_deg):
    phi = math.radians(angle_deg)
    ux, uy = math.sin(phi), math.cos(phi)
    vx, vy = math.sin(phi + math.pi / 2), math.cos(phi + math.pi / 2)
    bx = np.array([p[0] for p in boundary_xy], dtype=np.float32)
    by = np.array([p[1] for p in boundary_xy], dtype=np.float32)
    x0, y0 = float(bx.mean()), float(by.mean())

    def xy_to_uv(x, y):
        x = np.asarray(x, dtype=np.float32) - np.float32(x0)
        y = np.asarray(y, dtype=np.float32) - np.float32(y0)
        u = x * np.float32(ux) + y * np.float32(uy)
        v = x * np.float32(vx) + y * np.float32(vy)
        return u.astype(np.float32), v.astype(np.float32)

    return {
        "ux": ux, "uy": uy, "vx": vx, "vy": vy, "x0": x0, "y0": y0,
        "xy_to_uv": xy_to_uv
    }


def build_grid(df_use, boundary_xy, grid_step, angle_deg):
    trans = prepare_uv_transform(boundary_xy, angle_deg)
    xy_to_uv = trans["xy_to_uv"]

    bx = np.array([p[0] for p in boundary_xy], dtype=np.float32)
    by = np.array([p[1] for p in boundary_xy], dtype=np.float32)
    bu, bv = xy_to_uv(bx, by)
    poly_uv = MplPath(np.c_[bu, bv])

    u_mid, v_mid = xy_to_uv(df_use["X-mid"], df_use["Y-mid"])
    u_min, u_max = float(u_mid.min()), float(u_mid.max())
    v_min, v_max = float(v_mid.min()), float(v_mid.max())

    pad = 2 * grid_step
    u_min -= pad
    u_max += pad
    v_min -= pad
    v_max += pad

    U = np.arange(u_min, u_max + grid_step, grid_step, dtype=np.float32)
    V = np.arange(v_min, v_max + grid_step, grid_step, dtype=np.float32)
    UU, VV = np.meshgrid(U, V)
    UV_grid = np.c_[UU.ravel(), VV.ravel()].astype(np.float32)

    mask = poly_uv.contains_points(UV_grid).astype(np.float32).reshape(len(V), len(U))

    mid_u, mid_v = xy_to_uv(df_use["X-mid"], df_use["Y-mid"])
    tree_mid = cKDTree(np.c_[mid_u, mid_v])
    dist_nn, _ = kdtree_query(tree_mid, UV_grid, k=1, workers=-1)
    cov = dist_nn.reshape(len(V), len(U)).astype(np.float32)

    out = {
        "U": U, "V": V, "UU": UU, "VV": VV, "mask": mask, "cov": cov,
        "u_min": np.float32(u_min), "v_min": np.float32(v_min),
        "grid_step": np.float32(grid_step),
        "ux": np.float32(trans["ux"]), "uy": np.float32(trans["uy"]),
        "vx": np.float32(trans["vx"]), "vy": np.float32(trans["vy"]),
        "x0": np.float32(trans["x0"]), "y0": np.float32(trans["y0"]),
    }
    return out


def xy_to_uv_with_meta(x, y, grid_meta):
    x = np.asarray(x, dtype=np.float32) - grid_meta["x0"]
    y = np.asarray(y, dtype=np.float32) - grid_meta["y0"]
    u = x * grid_meta["ux"] + y * grid_meta["uy"]
    v = x * grid_meta["vx"] + y * grid_meta["vy"]
    return u.astype(np.float32), v.astype(np.float32)


def idw_predict(src_xy, src_v, query_xy, k=12, p=2.0):
    src_xy = np.asarray(src_xy, float)
    src_v = np.asarray(src_v, float)
    tree = cKDTree(src_xy)
    d, idx = kdtree_query(tree, np.asarray(query_xy, float), k=min(k, len(src_xy)), workers=-1)
    d = np.maximum(d, 1e-6)
    w = 1.0 / (d ** p)
    v = src_v[idx]
    return np.sum(w * v, axis=1) / np.sum(w, axis=1)


def build_baseline(df_tr, grid_meta, idw_k, idw_p, smooth_sigma):
    U = grid_meta["U"]
    V = grid_meta["V"]
    UU = grid_meta["UU"]
    VV = grid_meta["VV"]
    mask = grid_meta["mask"]
    uv_grid = np.c_[UU.ravel(), VV.ravel()]

    ut_tr, vt_tr = xy_to_uv_with_meta(df_tr["X-Top"], df_tr["Y-Top"], grid_meta)
    ub_tr, vb_tr = xy_to_uv_with_meta(df_tr["X-Bottom"], df_tr["Y-Bottom"], grid_meta)

    zt0 = idw_predict(np.c_[ut_tr, vt_tr], df_tr["Z-Top"].to_numpy(float), uv_grid, k=idw_k, p=idw_p).reshape(len(V), len(U))
    zb0 = idw_predict(np.c_[ub_tr, vb_tr], df_tr["Z-Bottom"].to_numpy(float), uv_grid, k=idw_k, p=idw_p).reshape(len(V), len(U))

    zt0[mask == 0] = np.nan
    zb0[mask == 0] = np.nan

    zt_tmp = zt0.copy()
    zb_tmp = zb0.copy()
    zt_tmp[np.isnan(zt_tmp)] = np.nanmean(zt_tmp[mask > 0])
    zb_tmp[np.isnan(zb_tmp)] = np.nanmean(zb_tmp[mask > 0])

    zt0s = gaussian_filter(zt_tmp, sigma=smooth_sigma).astype(np.float32)
    zb0s = gaussian_filter(zb_tmp, sigma=smooth_sigma).astype(np.float32)

    zt0s_out = zt0s.copy()
    zb0s_out = zb0s.copy()
    zt0s_out[mask == 0] = np.nan
    zb0s_out[mask == 0] = np.nan
    return zt0s, zb0s, zt0s_out, zb0s_out


def norm01(a, mask=None):
    a = np.asarray(a, np.float32)
    if mask is None:
        mn, mx = np.nanmin(a), np.nanmax(a)
    else:
        m = (mask > 0) & np.isfinite(a)
        mn, mx = float(np.min(a[m])), float(np.max(a[m]))
    return (a - mn) / (mx - mn + 1e-6), (mn, mx)


def build_input_tensor(grid_meta, zt0s, zb0s):
    mask = grid_meta["mask"]
    u_norm, _ = norm01(grid_meta["UU"], mask)
    v_norm, _ = norm01(grid_meta["VV"], mask)
    zt_norm, _ = norm01(zt0s, mask)
    zb_norm, _ = norm01(zb0s, mask)
    cov_norm, _ = norm01(grid_meta["cov"], mask)
    x_full = np.stack([u_norm, v_norm, zt_norm, zb_norm, cov_norm, mask.astype(np.float32)], axis=-1).astype(np.float32)
    return x_full


def bilinear_sample_np(Z, u, v, u_min, v_min, step):
    Z = np.asarray(Z, float)
    x = (np.asarray(u, float) - u_min) / step
    y = (np.asarray(v, float) - v_min) / step
    x0 = np.floor(x).astype(int)
    y0 = np.floor(y).astype(int)
    x1 = x0 + 1
    y1 = y0 + 1
    x0 = np.clip(x0, 0, Z.shape[1] - 1)
    x1 = np.clip(x1, 0, Z.shape[1] - 1)
    y0 = np.clip(y0, 0, Z.shape[0] - 1)
    y1 = np.clip(y1, 0, Z.shape[0] - 1)
    Ia = Z[y0, x0]
    Ib = Z[y1, x0]
    Ic = Z[y0, x1]
    Id = Z[y1, x1]
    wa = (x1 - x) * (y1 - y)
    wb = (x1 - x) * (y - y0)
    wc = (x - x0) * (y1 - y)
    wd = (x - x0) * (y - y0)
    return wa * Ia + wb * Ib + wc * Ic + wd * Id


@tf.function
def bilinear_sample_tf(Z, u, v, u_min, v_min, step):
    if tf.rank(Z) == 4:
        Z = Z[..., 0]
    x = (u - u_min) / step
    y = (v - v_min) / step
    x0 = tf.cast(tf.floor(x), tf.int32)
    y0 = tf.cast(tf.floor(y), tf.int32)
    x1 = x0 + 1
    y1 = y0 + 1
    ny = tf.shape(Z)[1]
    nx = tf.shape(Z)[2]
    x0 = tf.clip_by_value(x0, 0, nx - 1)
    x1 = tf.clip_by_value(x1, 0, nx - 1)
    y0 = tf.clip_by_value(y0, 0, ny - 1)
    y1 = tf.clip_by_value(y1, 0, ny - 1)

    def gather(y_idx, x_idx):
        idx = tf.stack([tf.zeros_like(x_idx), y_idx, x_idx], axis=1)
        return tf.gather_nd(Z, idx)

    Ia = gather(y0, x0)
    Ib = gather(y1, x0)
    Ic = gather(y0, x1)
    Id = gather(y1, x1)

    wa = (tf.cast(x1, tf.float32) - x) * (tf.cast(y1, tf.float32) - y)
    wb = (tf.cast(x1, tf.float32) - x) * (y - tf.cast(y0, tf.float32))
    wc = (x - tf.cast(x0, tf.float32)) * (tf.cast(y1, tf.float32) - y)
    wd = (x - tf.cast(x0, tf.float32)) * (y - tf.cast(y0, tf.float32))
    return wa * Ia + wb * Ib + wc * Ic + wd * Id


def point_weight(level, w_soft=1.0, w_med=0.5):
    if level == "NA":
        return 1.0
    if level == "SOFT":
        return float(w_soft)
    if level == "MEDIUM":
        return float(w_med)
    return 0.0


def aniso_block(x, k1=11, k2=7, name="aniso"):
    b1 = layers.Conv2D(32, (1, k1), padding="same", activation="relu", name=f"{name}_1xk")(x)
    b2 = layers.Conv2D(32, (k2, 1), padding="same", activation="relu", name=f"{name}_kx1")(x)
    b3 = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name=f"{name}_3x3")(x)
    y = layers.Concatenate(name=f"{name}_cat")([b1, b2, b3])
    y = layers.Conv2D(int(x.shape[-1]), (1, 1), padding="same", name=f"{name}_1x1")(y)
    y = layers.Add(name=f"{name}_add")([x, y])
    return layers.Activation("relu", name=f"{name}_relu")(y)


def conv_block(x, filters, name):
    y = layers.Conv2D(filters, (3, 3), padding="same", activation="relu", name=f"{name}_c1")(x)
    y = layers.Conv2D(filters, (3, 3), padding="same", activation="relu", name=f"{name}_c2")(y)
    return y


def match_hw_like(inputs):
    x, ref = inputs
    ref_h = tf.shape(ref)[1]
    ref_w = tf.shape(ref)[2]
    return tf.image.resize_with_crop_or_pad(x, ref_h, ref_w)


def build_resunet(input_shape, k1=11, k2=7):
    inp = layers.Input(shape=input_shape)
    x0 = layers.Conv2D(32, (3, 3), padding="same", activation="relu", name="stem")(inp)
    x0 = aniso_block(x0, k1=k1, k2=k2, name="enc1_aniso")
    p1 = layers.MaxPool2D((2, 2), name="pool1")(x0)

    x1 = conv_block(p1, 64, "enc2")
    x1 = aniso_block(x1, k1=k1, k2=k2, name="enc2_aniso")
    p2 = layers.MaxPool2D((2, 2), name="pool2")(x1)

    x2 = conv_block(p2, 128, "bottleneck")

    u2 = layers.UpSampling2D((2, 2), name="up2")(x2)
    u2 = layers.Lambda(match_hw_like, name="align2")([u2, x1])
    u2 = layers.Concatenate(name="cat2")([u2, x1])
    d2 = conv_block(u2, 64, "dec2")

    u1 = layers.UpSampling2D((2, 2), name="up1")(d2)
    u1 = layers.Lambda(match_hw_like, name="align1")([u1, x0])
    u1 = layers.Concatenate(name="cat1")([u1, x0])
    d1 = conv_block(u1, 32, "dec1")

    out = layers.Conv2D(2, (1, 1), padding="same", name="residual_out")(d1)
    return Model(inp, out, name="ResUNet_Residual")


def summarize_errors(df_pts, tag):
    out = {}
    for nm in ["top", "bot", "tv"]:
        e = df_pts[f"err_{nm}"].to_numpy(float)
        e = e[np.isfinite(e)]
        out[f"{tag}_MAE_{nm}(m)"] = float(np.mean(np.abs(e)))
        out[f"{tag}_P95_{nm}(m)"] = float(np.quantile(np.abs(e), 0.95))
    out[f"{tag}_MAE_mean(m)"] = 0.5 * (out[f"{tag}_MAE_top(m)"] + out[f"{tag}_MAE_bot(m)"])
    return out


def acc_curve(abs_err, t_max=3.0, n=200):
    t = np.linspace(0, t_max, n)
    abs_err = np.asarray(abs_err, float)
    abs_err = abs_err[np.isfinite(abs_err)]
    acc = np.array([(abs_err <= ti).mean() for ti in t], float)
    auc = np.trapz(acc, t)
    return t, acc, float(auc), float(auc / t_max)


def save_json(path, obj):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)


def load_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)
