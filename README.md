# Laptop Price Prediction

A complete Python, Scikit-learn, XGBoost, and Streamlit project for estimating laptop base MSRP in Indian Rupees from hardware specifications.

**Disclaimer:** Prices depend on tariffs, inflation, currency rates, regional pricing, and sales. This model predicts base MSRP and should not be treated as a real-time market quote.

## Dataset

Download one or more laptop price datasets and save the CSV files in `data/raw_sources/`. If that folder is empty, the pipeline falls back to `data/raw_laptops.csv`.

Recommended source: [Laptop Price Dataset on Kaggle](https://www.kaggle.com/datasets/ironwolf437/laptop-price-dataset)

The code supports common Kaggle laptop-price schemas with columns such as `Company`, `TypeName`, `Inches`, `ScreenResolution`, `Cpu`, `Ram`, `Memory`, `Gpu`, `OpSys`, `Weight`, and `Price_euros`. It also handles INR `Price (Rs)`, Euro price columns, USD `$` prices, split CPU/GPU columns, and description-style rows.

USD-like prices are converted using `USD_TO_INR=83`. Euro prices are converted using `EUR_TO_INR=90`. INR/Rupee prices are kept as-is.

## Installation

Use Python 3.9 through 3.11 with the pinned dependency versions in this project.

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Train The Model

```powershell
python train_model.py
```

Training performs preprocessing, feature engineering, hyperparameter tuning, model comparison, metric export, and chart generation. It saves model artifacts under `models/`.

## Run The App

```powershell
streamlit run app.py
```

## Project Structure

```text
laptop_price_prediction/
├── app.py
├── train_model.py
├── data_preprocessing.py
├── requirements.txt
├── .env
├── .gitignore
├── README.md
├── models/
│   └── laptop_model.pkl
├── data/
│   ├── raw_laptops.csv
│   └── cleaned_laptops.csv
└── utils/
    ├── loading.py
    └── preprocessing.py
```

## What The Pipeline Builds

- Cleans missing values and normalizes common laptop dataset column names.
- Extracts RAM, storage capacity, storage type, CPU brand, CPU tier, CPU generation, GPU brand, dedicated GPU flag, resolution, PPI, screen area, and log features.
- Converts USD-like prices using `USD_TO_INR=83` and Euro-like prices using `EUR_TO_INR=90`.
- Splits data into 80% train and 20% test.
- Uses a `ColumnTransformer` with `OneHotEncoder` for categorical variables and `StandardScaler` for numeric variables.
- Trains Random Forest, Gradient Boosting, XGBoost, and Linear Regression models.
- Runs `RandomizedSearchCV` with 50 iterations for tuned models.
- Saves RMSE, MAE, R², feature importances, feature importance chart, and actual-vs-predicted chart.

## App Features

- Interactive filters for brand, display, RAM, storage, CPU, GPU, OS, weight, price range, resolution, touch screen, and IPS panel.
- Predicted price in INR with a ±15% expected range.
- Prominent warning about tariffs, inflation, currency movement, regional pricing, and sales.
- Dataset statistics and filtered laptop table.
- Download button for filtered CSV data.
- Model performance metrics and feature importance chart.

## Limitations

- Price volatility is not captured in real time.
- Regional pricing differences, tariffs, and import duties can materially change actual prices.
- Seasonal sales, exchange offers, card discounts, and marketplace-specific deals are not included.
- Launch timing, stock availability, and local demand can move retail prices away from base MSRP.
- Historical datasets can underrepresent new CPUs, GPUs, and premium configurations.

## Future Improvements

- Add real-time API integration or compliant price collection for Flipkart and Amazon India.
- Add a live currency converter.
- Add seasonal adjustment factors for sale periods.
- Track launch dates and product lifecycle stage.
- Train separate regional models for India, US, EU, and other markets.
