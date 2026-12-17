"""Data loading and models. Same procedure as the notebook."""
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

DATA = "yahoo_data.xlsx"
FEATURES = ["Open", "High", "Low", "Close", "Volume"]
TRAIN_FRAC = 0.80


def load():
    """Daily Dow Jones data with the next-day target, oldest first."""
    df = pd.read_excel(DATA)
    df.columns = ["Date", "Open", "High", "Low", "Close", "Adj_Close", "Volume"]
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values("Date").reset_index(drop=True)
    df["Target"] = df["Adj_Close"].shift(-1)        # next-day adjusted close
    return df


def split_index(df):
    """Chronological 80/20 split on the rows that have a target."""
    return int(df["Target"].notna().sum() * TRAIN_FRAC)


def train(df):
    """Fit both models on the training period (first 80%, May 2018 - Apr 2022)."""
    s = split_index(df)
    X, y = df[FEATURES].iloc[:s], df["Target"].iloc[:s]
    dt = DecisionTreeRegressor(max_depth=5, random_state=42).fit(X, y)
    rf = RandomForestRegressor(n_estimators=100, max_depth=5, random_state=42).fit(X, y)
    return dt, rf


def metrics(true, pred):
    err = np.asarray(true) - np.asarray(pred)
    return dict(MAE=np.mean(np.abs(err)),
                RMSE=np.sqrt(np.mean(err**2)),
                R2=1 - np.sum(err**2) / np.sum((true - np.mean(true))**2))
