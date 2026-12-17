# Stock Price Prediction: Can ML Beat "Tomorrow = Today"?

Predicting the next-day close of the Dow Jones Industrial Average with Decision Tree and
Random Forest regressors (scikit-learn), and testing them against the simplest possible benchmark:
a naive persistence forecast that says tomorrow's close will equal today's.

**Main result:** Random Forest reaches a test R² of 0.90, but **neither model beats the naive
baseline** (R² 0.92). With price levels as inputs, almost all the predictive power sits in the
latest close, and the models add noise rather than signal. That is why the benchmark matters.

| Model (test, Apr 2022 – Apr 2023) | MAE ↓ | RMSE ↓ | R² ↑ |
|---|---|---|---|
| **Naive baseline (tomorrow = today)** | **289.0** | **381.9** | **0.919** |
| Random Forest | 322.8 | 420.1 | 0.902 |
| Decision Tree | 359.4 | 463.3 | 0.880 |

![Test predictions](figures/test_predictions.png)

## Data and setup
- Daily Dow Jones data (Open, High, Low, Close, Adj Close, Volume), May 2018 – Apr 2023,
  1,257 trading days ([Kaggle: Yahoo Finance Dataset 2018–2023](https://www.kaggle.com/datasets/suruchiarora/yahoo-finance-dataset-2018-2023)).
- Features: today's OHLCV. Target: next day's adjusted close.
- Chronological 80/20 split with no shuffling: train May 2018 – Apr 2022, test Apr 2022 – Apr 2023.
- Both models use `max_depth=5`; Random Forest uses 100 trees.

## Run it locally (Python 3.10+)
```bash
git clone https://github.com/JesusHigueraSKY/Stock-Price-Prediction
cd Stock-Price-Prediction
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt

python demo.py                      # prediction for the latest date in the data
python demo.py --fecha 2022-09-13   # prediction for any trading day
python evaluate.py                  # reproduces the table and the figures
```
Example for 13 Sep 2022 (the day of a hot CPI print): the baseline missed the next close by
30 points, Random Forest by 241 and the Decision Tree by 318.

## Repository
| File | What it does |
|---|---|
| `Stock_Price_Prediction.ipynb` | Full analysis (in Spanish): data checks, models, baseline, comparison |
| `modelo.py` | Data loading, features and the two models |
| `demo.py` | Prediction for any date from the command line |
| `evaluate.py` | Test metrics and figures |
| `yahoo_data.xlsx` | Daily Dow Jones data |

## Takeaways and next steps
- A strong naive benchmark is essential: an R² of 0.90 looks impressive until "tomorrow = today" scores 0.92.
- Tree models cannot extrapolate beyond price levels seen in training, which hurts on trending prices.
- Next step: predict returns or volatility instead of price levels, and evaluate with walk-forward splits.

## Team
Built for a machine learning course at Tecnológico de Monterrey with Diego Zermeño Viramontes,
Luis Alejandro Ruiz Trejo and Ximena González González.
