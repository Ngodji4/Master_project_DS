# Treating Ordinal Data as Continuous: What Could Possibly Go Wrong?

This repository contains the code used to compare several ways of modeling ordinal image labels. The project studies when it is reasonable to treat ordinal targets as continuous and when ordinal-specific losses provide a better fit.

## Scope

The final experiments use two datasets:

- `DR`: diabetic retinopathy severity grading with five ordered classes.
- `AVA-10k`: a stratified 10k subset of the AVA aesthetic dataset, converted into five ordinal classes from mean score distributions.

The following modeling approaches are implemented:

- `CE`: standard multiclass cross-entropy
- `MSE`: scalar regression with rounded predictions
- `CORAL`: cumulative ordinal regression
- `CDW-CE`: class-distance weighted cross-entropy
- `Weighted Kappa`: differentiable weighted kappa loss

## Repository Layout

```text
.
|-- config.py
|-- paths.py
|-- main.py
|-- src/
|   |-- data/
|   |-- models/
|   |-- losses/
|   |-- training/
|   |-- evaluation/
|   `-- analysis/
|-- report_assets/
|   |-- figures/
|   `-- tables/
`-- outputs/
```

## Environment

Install dependencies with:

```bash
pip install -r requirements.txt
```

Main libraries:

- `torch`, `torchvision`
- `pandas`, `numpy`, `scikit-learn`
- `matplotlib`, `seaborn`
- `umap-learn`
- `Pillow`, `tqdm`

## Data Preparation

Raw datasets are not included in this repository.

### Diabetic Retinopathy

Prepare a clean metadata file:

```bash
python main.py --task prepare_dr --csv-path "PATH/TO/train.csv" --images-root "PATH/TO/gaussian_filtered_images"
```

Create stratified train/validation/test splits:

```bash
python main.py --task split_dr
```

### AVA

Prepare the metadata file:

```bash
python main.py --task prepare_ava --metadata-path "PATH/TO/ground_truth_dataset.csv" --images-dir "PATH/TO/image_ava"
```

Create ordinal labels and splits:

```bash
python main.py --task label_processing
```

For the smaller AVA subset used in the report:

```bash
python main.py --task label_processing --sample-size 10000
```

## Training

By default, the training scripts use:

- `ResNet-18`
- input size `224 x 224`
- batch size `32`
- learning rate `1e-4`
- weight decay `1e-4`
- early stopping based on validation `QWK`

Example runs on DR:

```bash
python main.py --task train_ce --run-name dr_ce
python main.py --task train_mse --run-name dr_mse
python main.py --task train_coral --run-name dr_coral
python main.py --task train_cdw_ce --run-name dr_cdw_ce
python main.py --task train_weighted_kappa --run-name dr_weighted_kappa
```

Example runs on AVA-10k:

```bash
python main.py --task train_ce --run-name ava10k_ce --train-csv "data/processed/ava_train.csv" --val-csv "data/processed/ava_val.csv"
python main.py --task train_mse --run-name ava10k_mse --train-csv "data/processed/ava_train.csv" --val-csv "data/processed/ava_val.csv"
python main.py --task train_coral --run-name ava10k_coral --train-csv "data/processed/ava_train.csv" --val-csv "data/processed/ava_val.csv"
python main.py --task train_cdw_ce --run-name ava10k_cdw_ce --train-csv "data/processed/ava_train.csv" --val-csv "data/processed/ava_val.csv"
python main.py --task train_weighted_kappa --run-name ava10k_weighted_kappa --train-csv "data/processed/ava_train.csv" --val-csv "data/processed/ava_val.csv"
```

## Evaluation

Evaluate a trained model on a given split:

```bash
python main.py --task evaluate --model-type ce --checkpoint-path "outputs/checkpoints/dr_ce_best.pt" --split test --output-prefix dr_ce_test
```

The evaluation pipeline saves:

- prediction CSVs
- metric JSON files
- confusion matrices
- error-distance plots

## Analysis

Additional scripts support:

- aggregation of final metrics across models and datasets
- qualitative disagreement analysis
- Grad-CAM and prediction-only comparison figures
- embedding extraction
- UMAP projection
- silhouette analysis

The consolidated summary table used in the report is stored in:

- `report_assets/tables/final_metrics_table.csv`
- `report_assets/tables/final_metrics_table.md`

## Reproducibility Notes

- Raw datasets are excluded from version control.
- Processed CSV files with machine-specific absolute paths are also excluded.
- Model checkpoints are excluded because of size.

To reproduce the full pipeline, prepare the raw datasets locally, run the preprocessing commands above, then launch the desired training and evaluation scripts.
