# Predicting Stock Reactions from Earnings Calls (MAEC)

Can the **text of an earnings conference call**, alone or combined with **market data**, predict how a stock reacts afterwards? This project builds an end-to-end pipeline on the [MAEC dataset](https://github.com/Earnings21/MAEC-A-Multimodal-Aligned-Earnings-Conference-Call-Dataset-for-Financial-Risk-Prediction) (Multimodal Aligned Earnings Conference Call dataset). It turns transcripts into embeddings with several language models, computes abnormal stock returns from market data, and compares classical ML and deep models on **text-only**, **finance-only** and **fusion** feature sets.

Built for the *Applied Time Series Analysis* course project.

![Python](https://img.shields.io/badge/Python-3.10+-blue) ![Transformers](https://img.shields.io/badge/HuggingFace-Transformers-yellow) ![scikit-learn](https://img.shields.io/badge/scikit--learn-XGBoost-orange)

---

## Pipeline

```
MAEC call folders ─► event metadata (ticker, date) ─► transcript text
                                   │                          │
                       yfinance prices + S&P 500       transformer embeddings
                                   │                          │
                        CAR[0,+1] + finance features          │
                                   └────────────┬─────────────┘
                                         final_dataset.csv
                                                │
                  time-based 80/20 split ─► regression + classification
                                                │
                    Text-only  vs  Finance-only  vs  Fusion comparison
```

1. **Parse events.** Each MAEC folder is named `YYYYMMDD_TICKER`. Of 3,443 call folders, 3,419 had a usable transcript.
2. **Compute abnormal returns.** For each event, daily prices for the stock and the S&P 500 (`^GSPC`) are downloaded with `yfinance`. A market model is fitted on an estimation window of days [-35, -5], and the **Cumulative Abnormal Return over [0, +1] (CAR)** is computed. Events whose price data could not be retrieved (for example delisted tickers) are dropped, leaving about 2,500 events.
3. **Finance features.** Returns for days -5 to +5 around the call, pre-event volatility, volume ratio, market return and 20-day momentum.
4. **Text embeddings.** Transcripts are embedded with one of the encoders below. Models limited to 512 tokens read the call in overlapping 512-token chunks (50-token overlap) and average the chunk embeddings.
5. **Targets.** Regression target: `CAR`. Classification target: `CAR > 0`.
6. **Evaluation.** A **chronological 80/20 split** (train on earlier calls, test on later ones) avoids look-ahead bias between train and test.

## Notebooks

| Notebook | Text encoder | Embedding | Notes |
|---|---|---|---|
| `MAEC_e5.ipynb` | [`intfloat/e5-large-v2`](https://huggingface.co/intfloat/e5-large-v2) | 1024-d | 2,509 events (2,007 train / 502 test); adds a DNN and a leakage-free "CLEAN" experiment |
| `MAEC_DISTILBERT_Pipeline.ipynb` | [`distilbert-base-uncased`](https://huggingface.co/distilbert-base-uncased) | 768-d | 2,507 events; widest model set (Elastic Net, SVM/SVR, KNN, RF, XGBoost, MLP) |
| `MAEC_FinBERT_Pipeline.ipynb` | [`ProsusAI/finbert`](https://huggingface.co/ProsusAI/finbert) | 768-d | Finance-domain encoder; small run of 178 events (36 test); includes CAR-window sensitivity analysis |
| `MAEC_Longformer.ipynb` | [`allenai/longformer-base-4096`](https://huggingface.co/allenai/longformer-base-4096) | 768-d | Reads up to 4,096 tokens in one pass instead of chunking; small run of 177 events; adds a TabTransformer and PCA (768 → 50) |

Models compared: Linear/Ridge/Lasso (regression), Logistic/Ridge Logistic (classification), Random Forest, XGBoost, MLP and a PyTorch DNN, depending on the notebook.

## Results

### Classification (`CAR > 0`), best ROC-AUC per feature set

| Encoder | Text-only | Finance-only* | Fusion* |
|---|---|---|---|
| e5-large-v2 (n = 502 test) | 0.567 | 0.9998 | 0.998 |
| DistilBERT | 0.538 | 0.9999 | 0.998 |
| FinBERT (n = 36 test) | 0.563 | 0.991 | 0.972 |

Text-only models hover around chance (accuracy about 0.50–0.61, ROC-AUC about 0.50–0.57).

### Regression (CAR), leakage-free "CLEAN" features (e5)

Only information available **before** the call (returns for days -5 to -1, pre-event volatility, momentum) is used alongside the text embeddings.

| Feature set | Best R² | Best MAE |
|---|---|---|
| Text-only | -0.006 (XGBoost) | 0.056 |
| Finance-only | -0.006 (Lasso) | 0.055 |
| Fusion | -0.001 (XGBoost) | 0.056 |

### Important: target leakage in the finance features (*)

The original finance feature set includes returns for days **0 to +5**. Because the target is CAR over days [0, +1], those columns contain the answer, which explains the near-perfect scores (for example R² = 1.0 for Linear Regression on finance-only features). The `CLEAN` experiment above removes post-event and same-day features, and performance collapses to R² ≈ 0. The classification tables marked with * come from the original feature set and should be read as leakage, not as predictive skill.

### Takeaway

On this dataset and setup, **embeddings of earnings-call transcripts did not show reliable predictive power for short-window abnormal returns**, and the apparent strong results came from look-ahead features. Stock reaction to earnings is noisy and largely priced in quickly, and generic text embeddings with a few thousand events are a weak signal.

## Repository contents

```
.
├── MAEC_e5.ipynb
├── MAEC_DISTILBERT_Pipeline.ipynb
├── MAEC_FinBERT_Pipeline.ipynb
├── MAEC_Longformer.ipynb
├── outputs_e5.zip          # events, embeddings, final dataset, result CSVs and plots (e5)
├── outputs_DistilBert.zip  # same for DistilBERT (an additional copy is included)
└── outputs_Finbert.zip     # same for FinBERT
```

Each output archive contains the intermediate CSVs (`events_raw`, `events_with_finance`, `final_dataset`), cached embeddings (`.npy`), result tables (`classification_results*.csv`, `regression_results*.csv`) and figures (`car_distribution.png`, `model_comparison*.png`).

## Reproducing

```bash
git clone https://github.com/Indraneel-Pothuri/MAEC-Multimodal-Prediction.git
cd MAEC-Multimodal-Prediction

pip install torch transformers yfinance scikit-learn xgboost pandas numpy matplotlib seaborn tqdm jupyter
```

1. Download the MAEC dataset and set `MAEC_ROOT` (the folder containing `MAEC_Dataset/`) and `OUTPUT_DIR` in the config cell of a notebook.
2. Run the notebook top to bottom. A GPU is strongly recommended for embedding extraction (about 14 minutes for 2,509 transcripts with e5-large on a CUDA GPU).
3. Price data comes from Yahoo Finance via `yfinance`, so some tickers may fail or change over time and results can differ slightly.

## Limitations

- Only the transcript **text** is used. Despite the dataset being multimodal (aligned audio is available), no audio features are modelled here.
- Roughly a quarter of events lose price data, and the FinBERT and Longformer runs use fewer than 200 events, so their metrics are high-variance.
- The leakage-free evaluation was run for regression only.
- Notebook paths are absolute local paths and must be edited.

## Tech stack

Python, PyTorch, Hugging Face Transformers, scikit-learn, XGBoost, yfinance, pandas, NumPy, Matplotlib, Seaborn

## Author

**Indraneel Pothuri** ([@Indraneel-Pothuri](https://github.com/Indraneel-Pothuri))
