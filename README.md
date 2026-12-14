# Reproducibility Instructions

This repository contains the official implementation and experiment scripts accompanying our AAAI submission. The experiments are organized by model, dataset, and missing rate. For each model, a Python launcher automatically schedules all selected experiments, while dataset-specific shell files store the corresponding command-line arguments.

Throughout this document, `<ModelName>` denotes the name of a model directory (for example, `MIND`), and `<Dataset>` denotes a dataset name.

## 1. Repository Structure

The experiment-related files follow the structure below:

```text
.
├── dataset/
│   ├── data_del_py-auto.py          # Automated missing-data generation
│   ├── missing_params.json          # Parameters found by binary search
│   └── ...                          # Original and generated datasets
├── scripts/
│   └── <ModelName>/
│       ├── run_<ModelName>-auto.py  # Main launcher for automated experiments
│       ├── <Dataset>.sh             # Dataset-specific argument configuration
│       └── *.json                   # Experiment progress database
└── README.md
```

The files in each model directory have distinct roles:

- `run_<ModelName>-auto.py` is the only entry point required for automated execution. It selects datasets and missing rates, constructs the corresponding commands, launches the experiments, and updates their progress.
- `<Dataset>.sh` stores the command-line arguments for a particular dataset, such as the data path, input length, prediction length, number of variables, batch size, and optimization settings. These files are configuration files only and are not intended to be executed directly.
- The JSON file in the same directory is used as a lightweight progress database. It records the progress of the experiment queue so that the launcher can track previously processed configurations and continue an interrupted experiment batch.

The Python launcher, dataset configuration files, and progress JSON file must remain in the same model directory unless their paths are also updated in the launcher.

## 2. Data Preprocessing

Missing datasets are generated automatically from the original complete data by:

```text
dataset/data_del_py-auto.py
```

The input to this program is a three-dimensional time-series array

```text
X: (B, T, C)
```

where `B` is the number of samples or windows, `T` is the sequence length, and `C` is the number of variables. According to the datasets and missing rates configured in the program, the script introduces the corresponding missing observations and saves the generated incomplete data for subsequent experiments.

Run the preprocessing program from the repository root:

```bash
python dataset/data_del_py-auto.py
```

During preprocessing, the program uses binary search to determine the parameters required to obtain the target missing rates. The resulting parameters are automatically stored in:

```text
dataset/missing_params.json
```

This JSON file is the parameter record for data generation. It should remain in the same directory as `data_del_py-auto.py` and should be retained together with the generated datasets to ensure that the missing-data construction can be reproduced. Do not manually edit this file while the preprocessing program is running.

After preprocessing, verify that each `<Dataset>.sh` file points to the corresponding generated dataset and contains parameters consistent with that dataset, including its number of variables and forecasting horizon.

## 3. Selecting Experiments

Before execution, open:

```text
scripts/<ModelName>/run_<ModelName>-auto.py
```

and set the dataset list and missing-rate list to the configurations to be evaluated. For example, the launcher may be configured conceptually as follows:

```python
datasets = ["ETTh1", "ETTh2", "ETTm1", "ETTm2"]
missing_rates = [0.1, 0.3, 0.5, 0.7]
```

The exact variable names are defined in the supplied launcher. No modification to the model implementation is required when only the dataset subset or missing rates are changed.

## 4. Running the Experiments

From the repository root, run:

```bash
python scripts/<ModelName>/run_<ModelName>-auto.py
```

For example:

```bash
python scripts/MIND/run_MIND-auto.py
```

The launcher automatically reads the relevant `<Dataset>.sh` configuration, executes every selected dataset--missing-rate combination, and records progress in the JSON database located in the same directory.

Only one launcher should update a given progress JSON file at a time. Running multiple launchers against the same JSON file may cause conflicting progress records. Independent parallel runs should use separate model directories or separate progress-database files.

## 5. Progress Tracking and Resuming

The progress JSON file is maintained automatically by `run_<ModelName>-auto.py`. In normal use, it should not be edited manually while an experiment is running.

If an experiment batch is interrupted, run the same command again:

```bash
python scripts/<ModelName>/run_<ModelName>-auto.py
```

The launcher reads the existing progress database and continues according to the recorded state. To preserve reproducibility, keep the selected datasets, missing rates, dataset configuration files, and progress JSON unchanged when resuming the same batch.

To start a logically separate experiment batch, use a new progress JSON file as supported by the launcher, rather than overwriting the record of an existing batch.

## 6. Dataset-Specific Configurations

Each `<Dataset>.sh` file contains the arguments used for that dataset. A configuration typically specifies items such as:

- dataset root and data filename;
- model and experiment identifiers;
- input and prediction lengths;
- input/output variable dimensions;
- batch size, learning rate, and early-stopping patience;
- random seed and GPU index;
- missing-data-related options.

These files serve only as parameter containers for the automated launcher. The recommended and reproducible execution procedure is always:

```bash
python scripts/<ModelName>/run_<ModelName>-auto.py
```

rather than:

```bash
bash scripts/<ModelName>/<Dataset>.sh
```

## 7. Reproducibility Notes

- Use the random seeds provided in the released configuration files.
- Keep the original data, dataset split, preprocessing settings, and `missing_params.json` unchanged.
- Use `dataset/data_del_py-auto.py` to generate missing datasets from the original `(B, T, C)` data.
- Confirm that each dataset path in `<Dataset>.sh` is valid before starting the launcher.
- Do not modify the progress JSON while the launcher is active.
- Use a separate progress database for independent or concurrent experiment batches.
- GPU type, CUDA/cuDNN implementation, and nondeterministic GPU operations may introduce minor numerical differences.

## 8. Minimal Reproduction Procedure

The complete workflow can be summarized as follows:

```bash
# 1. Generate missing datasets from the original data
python dataset/data_del_py-auto.py

# 2. Verify the generated dataset paths and parameters
#    scripts/<ModelName>/<Dataset>.sh

# 3. Select datasets and missing rates
#    scripts/<ModelName>/run_<ModelName>-auto.py

# 4. Launch or resume the complete experiment queue
python scripts/<ModelName>/run_<ModelName>-auto.py
```

This launcher-based procedure is the intended interface for reproducing the experimental results reported in the paper.
