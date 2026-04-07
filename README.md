# Minimum raw borehole dataset and code for 3D coal seam modeling

## Overview

This repository provides the **minimum supporting dataset** and the **code framework** for the study on high-precision 3D coal seam modeling using dense gas drainage boreholes.

The repository contains:

- a **minimum raw borehole dataset** used to document the basic drilling records,
- a **model-ready example input table** for quick testing of the computational workflow,
- a structured Python code framework for preprocessing, baseline-surface construction, model training, and result export.

The repository is intended to provide a **minimal runnable example** for transparency and reproducibility.

---

## Repository contents

- `minimum_reproducible_borehole_dataset_598.xlsx`  
  Minimum raw borehole dataset used to document the drilling records supporting the study.

- `example_model_ready_inputs_598.xlsx`  
  Model-ready example input table for quick testing of the code workflow.  
  This file contains the formatted inputs required by the scripts:  
  `Well, X-Top, Y-Top, Z-Top, X-Bottom, Y-Bottom, Z-Bottom, True Thickness`.

- `run_all.py`  
  Main entry script for sequential execution of the workflow.

- `requirements.txt`  
  Python package requirements.

- `scripts/`  
  Folder containing the core scripts:
  - `01_preprocess_qc.py`
  - `02_build_grid_baseline.py`
  - `03_train_resunet.py`
  - `04_export_results.py`
  - `common.py`
  - `config.py`

- `outputs/`  
  Output folder generated after running the workflow.

---

## Quick test

The repository includes a **model-ready example input table** for quick testing.

To run the full workflow:

```bash
python run_all.py
```

The script will sequentially execute:

1. preprocessing and quality control,
2. baseline-surface construction,
3. residual-learning model training,
4. result export.

---

## Tested environment

The workflow has been tested under the following environment:

- Python 3.9
- TensorFlow 2.10.0
- NumPy
- Pandas
- Matplotlib
- SciPy
- OpenPyXL

Package installation can be performed with:

```bash
pip install -r requirements.txt
```

---

## Input data description

### 1. Minimum raw dataset

`minimum_reproducible_borehole_dataset_598.xlsx` stores the minimum raw drilling records used to support the study.

These raw records include basic borehole registration, drilling measurement, and coal seam parameter information.

### 2. Model-ready example input table

`example_model_ready_inputs_598.xlsx` is a formatted example input table prepared for direct execution of the code workflow.

The required columns are:

- `Well`
- `X-Top`
- `Y-Top`
- `Z-Top`
- `X-Bottom`
- `Y-Bottom`
- `Z-Bottom`
- `True Thickness`

This table is provided to ensure that the repository contains a **directly runnable example**.

---

## Workflow description

The code framework includes the following main stages:

### Step 1. Preprocessing and quality control
`01_preprocess_qc.py`

This script:
- loads the model-ready input table,
- applies boundary filtering,
- performs anomaly identification and quality control,
- splits the usable data into training and validation subsets,
- exports QC results.

### Step 2. Baseline-surface construction
`02_build_grid_baseline.py`

This script:
- builds the modeling grid,
- constructs roof and floor baseline surfaces using IDW,
- generates the input tensor for the neural network.

### Step 3. Model training
`03_train_resunet.py`

This script:
- builds the residual-learning Res-UNet model,
- trains the model using the prepared data,
- saves training logs and best model weights.

### Step 4. Result export
`04_export_results.py`

This script:
- loads the trained model,
- predicts roof and floor surfaces,
- exports point-level and grid-level results,
- writes summary tables for analysis and plotting.

---

## Expected outputs

After successful execution, the main output files include:

- `outputs/tables/qc_results.xlsx`
- `outputs/arrays/grid_baseline_data.npz`
- `outputs/logs/training_log.xlsx`
- `outputs/results/final_outputs.xlsx`

Additional intermediate and plotting tables are also exported to the `outputs/` folder.

---

## Notes on reproducibility

This repository provides a **minimum reproducible example** of the computational workflow.

The shared raw dataset is intended to document the original drilling records, while the model-ready example table is provided to ensure that the repository can be executed directly.

The repository therefore serves two purposes:

1. to improve transparency regarding the source data basis of the study,
2. to provide a runnable code example for workflow verification.

---

## Data availability

The **full engineering dataset** used in the original project is **not publicly available** because of confidentiality restrictions associated with the engineering project.

To improve transparency, this repository provides:

- a minimum raw dataset,
- a model-ready example input table,
- and the associated code framework.

Additional project data may be available from the corresponding author upon reasonable request and with permission from the project owner.

---

## Contact

For questions regarding the dataset or code, please contact the corresponding author:

**Mingyi Cui**  
Email: `cmy990401@126.com`

---

## Citation

If you use this repository, please cite the associated article and dataset repository as appropriate.
