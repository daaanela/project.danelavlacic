## Student Information
- Danela Vlacic
- Student id: 22312128

# Market Regime Classification using Supervised Learning

This project classifies daily financial market regimes into two classed :
- 0 - Calm market
- 1 - Stress market

using supervised machine learning on rolling volatility and correlation features computed from multiple assets.

The code is written in Python and follows the structure and tools from the  
Data Science and Advanced Programming course (UNIL).



## 1. Problem & Motivation

Financial markets alternate between relatively quiet periods and episodes of stress
(high volatility, strong comovements, drawdowns).  
Being able to detect stress regimes is useful for:

- Risk management and portfolio hedging
- Position sizing and de-risking
- Monitoring when diversification may fail

Goal:  
Given historical price data for a small set of liquid assets,  
build a model that classifies each day as calm or stress, based on:

- Rolling volatility (30-day, 60-day windows)
- Rolling correlations between assets and the equity benchmark


## 2. Data

We use daily prices downloaded from Yahoo Finance for:

- `^GSPC` – S&P 500 Index (equity benchmark)
- `AAPL` – Apple
- `MSFT` – Microsoft
- `GLD` – Gold ETF
- `XLE` – Energy sector ETF
- `TLT` – Long-term US Treasury ETF

Date range (approx.): 2010-01-01 to 2024-12-31.

Files are stored under `data/`:

- `data/raw/` – one CSV per ticker (directly download from Yahoo Finance)
- `data/processed/returns.parquet` – daily log-returns
- `data/processed/features.parquet` – feature matrix (volatilities and correlations)
- `data/processed/ml_dataset.parquet` – final ML dataset with `regime` label

## Dependencies
All required Python packages are listed in `requirements.txt`.  



## 3. Methods & Pipeline

The project is organised as a modular pipeline:

1. **Data download (`src/data_loader.py`)**
   - Downloads adjusted close prices from Yahoo Finance.
   - Saves one CSV per ticker into `data/raw/`.
   - Convenience function: `download_price_data(tickers, start_date, end_date)`.

2. **Return computation (`src/features.py`)**
   - Computes **daily log-returns** for each asset.
   - Saves to `data/processed/returns.parquet`.

3. **Feature engineering (`src/features.py`)**
   - Rolling volatility over 30 and 60 trading days (e.g. `vol30_AAPL`, `vol60_^GSPC`).
   - Rolling correlations between each asset and the S&P 500 over 30 or 60 days  
     (e.g. `corr30_AAPL`, `corr60_GLD`, …).
   - All features stored in `data/processed/features.parquet`.

4. **Regime labeling (`src/labeling.py`)**
   - Defines a stress regime when the rolling volatility of `^GSPC` exceeds a threshold
     (ex : top percentile of its historical volatility).
   - Produces a binary label `regime` ∈ {0, 1}.
   - Merges features and label into `data/processed/ml_dataset.parquet`.

5. **Model training & evaluation (`src/models.py`)**
   - Builds an ML dataset from `ml_dataset.parquet`.
   - **Time-based split**:
     - Train: early period (ex : 2010–2018)
     - Test: later period (ex : 2019–2024)
   - Trains two supervised models:
     - **Logistic Regression**
     - **Random Forest Classifier**
   - Evaluates on the test set:
     - Accuracy, precision, recall, F1, ROC–AUC
     - Confusion matrix
   - Main entrypoint: `run_baseline_models()`.

6. **Visualisation (`src/visualization.py`)**
   - Confusion matrix heatmap (Random Forest).
   - ROC curves for both models.
   - Top feature importances (Random Forest).
   - Figures saved under: `results/figures/`.

7. **Testing (`tests/`)**
   - `test_data_pipeline.py`: checks data download & structure of `returns.parquet`.
   - `test_features.py`: checks that feature ranges are sensible (volatility > 0, correlations in [-1, 1], etc).
   - `test_models.py`: checks that `run_baseline_models()` runs end-to-end, returns the right keys, and produces valid probabilities.

### 8. COVID regime analysis (`src/covid_analysis.py`)
- Extracts and summarizes market regimes during the COVID crisis (2020).
- Compares regime frequencies with a calm reference period (2017).
- Outputs regime tables to `results/covid/`.

### 9. COVID correlation and volatility analysis (`src/covid_return_corr.py`)
- Compares asset correlations and volatilities during COVID versus a calm period.
- Focuses in particular on changes in correlations with the S&P 500 and the behavior of gold as a potential safe-haven asset.
- Results are saved under `results/covid/`.

## 4. Repository Structure

PROJECT/
├── main.py                       # Main entry point (runs the full pipeline)
│
├── src/
│   ├── __init__.py               # Marks src as a Python package
│   ├── data_loader.py            # Download price data from Yahoo Finance
│   ├── features.py               # Return computation and feature engineering
│   ├── labeling.py               # Market regime labeling logic
│   ├── models.py                 # Model training and prediction (Logistic & RF)
│   ├── evaluate.py               # Metrics computation and result tables
│   ├── visualization.py          # Plots and figures (ROC, confusion matrix, etc.)
│   ├── covid_analysis.py         # COVID regime case-study (stress vs calm)
│   └── covid_return_corr.py      # COVID return, correlation, and volatility analysis
│
├── data/
│   ├── raw/                      # Raw price data (CSV files per asset)
│   └── processed/                # Processed datasets (Parquet format)
│
├── results/
│   ├── tables/                   # CSV result tables (metrics, previews)
│   ├── figures/                  # Plots and visual outputs
│   └── covid/                    # COVID case-study outputs
│
├── notebooks/                    
├── tests/                        # Unit and pipeline tests
│
├── requirements.txt              # Python dependencies
├── README.md                     # Project documentation
└── PROPOSAL.md                   # Project proposal

