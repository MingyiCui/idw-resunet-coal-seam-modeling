from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf

from config import (
    BOUNDARY_XY, DATA_FILE, HOLDOUT_RATIO, K_LOCAL, OUTPUT_DIR, SEED, Z_TH,
    DELTA_TOPBOT, DELTA_TV
)
from common import (
    apply_boundary_filter, build_qc_table, ensure_dir, load_source_table, save_json,
    split_train_val
)

tf.random.set_seed(SEED)
np.random.seed(SEED)

ensure_dir(OUTPUT_DIR)
ensure_dir(OUTPUT_DIR / "tables")
ensure_dir(OUTPUT_DIR / "meta")

df = load_source_table(DATA_FILE)
df = apply_boundary_filter(df, BOUNDARY_XY)
df_qc = build_qc_table(df, K_LOCAL, Z_TH, DELTA_TOPBOT, DELTA_TV)

df_use = df_qc[df_qc["outlier_level"] != "HARD"].reset_index(drop=True)
df_tr, df_va, trn_idx, val_idx = split_train_val(df_use, holdout_ratio=HOLDOUT_RATIO, seed=SEED)

df_qc.to_pickle(OUTPUT_DIR / "tables" / "df_qc.pkl")
df_use.to_pickle(OUTPUT_DIR / "tables" / "df_use.pkl")
df_tr.to_pickle(OUTPUT_DIR / "tables" / "df_train.pkl")
df_va.to_pickle(OUTPUT_DIR / "tables" / "df_val.pkl")

pd.DataFrame({"train_index": trn_idx}).to_csv(OUTPUT_DIR / "tables" / "train_index.csv", index=False, encoding="utf-8-sig")
pd.DataFrame({"val_index": val_idx}).to_csv(OUTPUT_DIR / "tables" / "val_index.csv", index=False, encoding="utf-8-sig")

qc_summary = {
    "n_total": int(len(df_qc)),
    "n_use_after_hard_drop": int(len(df_use)),
    "n_hard": int((df_qc["outlier_level"] == "HARD").sum()),
    "n_medium": int((df_qc["outlier_level"] == "MEDIUM").sum()),
    "n_soft": int((df_qc["outlier_level"] == "SOFT").sum()),
    "n_train": int(len(df_tr)),
    "n_val": int(len(df_va)),
}
save_json(OUTPUT_DIR / "meta" / "qc_summary.json", qc_summary)

with pd.ExcelWriter(OUTPUT_DIR / "tables" / "qc_results.xlsx", engine="openpyxl") as writer:
    df_qc.to_excel(writer, sheet_name="all_labeled", index=False)
    df_qc[df_qc["outlier_level"] == "NA"].to_excel(writer, sheet_name="normal", index=False)
    df_qc[df_qc["outlier_level"] == "MEDIUM"].to_excel(writer, sheet_name="medium", index=False)
    df_qc[df_qc["outlier_level"] == "SOFT"].to_excel(writer, sheet_name="soft", index=False)
    df_qc[df_qc["outlier_level"] == "HARD"].to_excel(writer, sheet_name="hard", index=False)

print("Saved preprocessing and QC outputs to:", OUTPUT_DIR)
