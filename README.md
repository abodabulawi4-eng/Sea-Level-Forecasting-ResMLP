# Sea Level ResMLP Forecasting Project

## Overview
Sea Level ResMLP Forecasting Project is a deep learning time-series forecasting system designed to predict and correct sea-level or tide-related measurements. The project separates data loading, validation, feature engineering, scaling, window building, training, evaluation, and inference into a structured machine learning pipeline.

The project is AI-focused because its main purpose is to train neural network models on time-series sea-level data and generate future predictions using learned temporal patterns.

## AI Focus
The uploaded project includes a complete AI forecasting pipeline:

- Time-series preprocessing.
- Feature engineering.
- Sliding-window generation.
- Scaler management for input/output data.
- Neural network model based on Conv1D + BiGRU + Attention-style forecasting.
- Bagging ensemble training with multiple seeds.
- Keras model artifacts saved as `.keras` files.
- Evaluation against baselines.
- Inference pipeline for predictions.

Although the folder name references ResMLP, the current model metadata shows an architecture named **conv_bigru_attention**.

## Problem
Sea-level and tide data are noisy and time-dependent. Simple statistical models may fail to capture nonlinear temporal relationships, long-term dependencies, and complex correction patterns.

The project solves this using a neural forecasting approach that learns from historical sea-level windows and predicts a future horizon.

## Dataset
The project includes raw and processed sea-level data:

```text
data/raw/NP_Data_30min.csv
data/processed/np_clean.csv
data/processed/np_features.csv
```

The metadata indicates:

```text
train_windows: 20075
val_windows: 6691
test_windows: 6691
total_windows: 33457
```

## Forecasting Setup
From the model metadata:

```text
input_steps: 1344
num_features: 10
horizon_steps: 336
architecture: conv_bigru_attention
```

This means the model receives a long historical sequence with 10 engineered features and predicts a future sequence of 336 steps.

## Model Architecture
The saved ensemble metadata describes the architecture as:

- Conv1D feature extraction
- Residual convolutional blocks
- Bidirectional GRU sequence modeling
- Dense forecasting head
- Dropout regularization
- L2 regularization
- MSE loss

Main model configuration:

```text
conv_filters: 64
conv_kernel_size: 5
conv_blocks: 3
gru_units: 96
dense_units: 256
dropout_rate: 0.25
learning_rate: 0.0003
loss: mse
trainable_parameters: 383,524
```

## Ensemble Learning
The project trains a bagging ensemble of five neural models:

```text
tide_correction_bagging_001.keras
tide_correction_bagging_002.keras
tide_correction_bagging_003.keras
tide_correction_bagging_004.keras
tide_correction_bagging_005.keras
```

Each model uses a different seed and is trained separately. The final prediction can combine outputs from the ensemble to reduce variance and improve stability.

## AI Results / Model Performance
This is a forecasting/regression project, so Accuracy, Precision, Recall, and F1-score do not apply. The available results are training and validation loss/MAE values from the saved ensemble training histories.

### Dataset and Windowing Results
| Item | Value |
|---|---:|
| Dataset name | **NP** |
| Time range | **2019-01-01 00:00:00 to 2021-01-01 23:30:00** |
| Raw rows | **35,136** |
| Clean processed rows | **35,136** |
| Feature matrix | **35,136 × 10** |
| Total windows | **33,457** |
| Train windows | **20,075** |
| Validation windows | **6,691** |
| Test windows | **6,691** |
| Approximate split | **60% train / 20% validation / 20% test** |

### Forecasting Setup
| Item | Value |
|---|---:|
| Input steps | **1,344** |
| Forecast horizon | **336** |
| Data frequency | **30 minutes** |
| Input window duration | **28 days** |
| Forecast horizon duration | **7 days** |
| Number of features | **10** |
| Trainable parameters per model | **383,524** |

### Ensemble Training Results
| Ensemble Model | Epochs Completed | Final Train Loss | Final Train MAE | Final Val Loss | Final Val MAE |
|---|---:|---:|---:|---:|---:|
| `tide_correction_bagging_001` | 14 | 0.7079185 | 0.6032708 | 0.5921690 | 0.5832280 |
| `tide_correction_bagging_002` | 16 | 0.6781498 | 0.5909001 | 0.5540308 | 0.5658071 |
| `tide_correction_bagging_003` | 19 | 0.6940646 | 0.5971631 | 0.6385306 | 0.6105989 |
| `tide_correction_bagging_004` | 22 | 0.6824020 | 0.5954061 | 0.5748590 | 0.5790680 |
| `tide_correction_bagging_005` | 15 | 0.6440517 | 0.5771831 | 0.5511112 | 0.5613260 |

### Benchmark / Baseline
Baseline code exists for persistence, train-mean, tide-only, and tide + last residual baselines. However, no generated baseline result files were included, so baseline RMSE/MAE/R² values are not available in the submitted project.

## Main Pipeline
1. **Load raw data**
2. **Validate schema**
3. **Clean missing or invalid rows**
4. **Generate features**
5. **Scale X and y**
6. **Build sliding windows**
7. **Train neural models**
8. **Save models and metadata**
9. **Evaluate against baselines**
10. **Run prediction/inference**

## Technology Stack
- Python
- TensorFlow / Keras
- NumPy
- Pandas
- Scikit-learn
- Joblib
- YAML configuration
- Time-series forecasting
- Deep learning ensembles

## Project Structure
```text
SeaLevel_ResMLP_Project/
├── artifacts/
│   ├── metadata/
│   ├── models/
│   └── scalers/
├── configs/
├── data/
│   ├── raw/
│   └── processed/
├── src/
│   ├── data/
│   ├── evaluation/
│   ├── inference/
│   └── models/
├── process.py
├── train.py
├── evaluate.py
├── predict.py
└── requirements.txt
```

## Running the Pipeline
Install requirements:

```bash
pip install -r requirements.txt
```

Process data:

```bash
python process.py
```

Train model or ensemble:

```bash
python train.py
```

Evaluate:

```bash
python evaluate.py
```

Predict:

```bash
python predict.py
```

## Strengths
- Real deep learning project with saved model artifacts.
- Organized production-style pipeline.
- Uses ensemble learning instead of one model only.
- Saves metadata, scalers, and training history.
- Handles data processing separately from training and inference.

## Limitations
- README in uploaded project is very short and does not explain the full system.
- Model name and folder name are not perfectly aligned: the folder says ResMLP, while metadata says ConvBiGRU-style architecture.
- More experiment metrics should be documented clearly.
- Deployment API is not included.

## Future Improvements
- Add FastAPI prediction endpoint.
- Add dashboard for sea-level forecast visualization.
- Add model comparison table.
- Add uncertainty estimation from ensemble variance.
- Add MLflow or Weights & Biases tracking.
- Add explainability for feature importance.

## Summary
This is a strong AI time-series forecasting project. It demonstrates data engineering, deep learning model building, ensemble training, evaluation, and inference for environmental forecasting.
