"""Reproduces the main result: test metrics and figures (saved in figures/)."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
from modelo import load, train, split_index, metrics, FEATURES

df = load()
data = df.dropna(subset=["Target"]).reset_index(drop=True)
s = split_index(df)
dt, rf = train(df)
test = data.iloc[s:]
X, y = test[FEATURES], test["Target"]

preds = {"Naive baseline (tomorrow = today)": test["Adj_Close"].values,
         "Decision Tree": dt.predict(X),
         "Random Forest": rf.predict(X)}
table = pd.DataFrame({k: metrics(y.values, p) for k, p in preds.items()}).T
print(f"Test period: {test.Date.iloc[0].date()} to {test.Date.iloc[-1].date()} ({len(test)} days)\n")
print(table.round(3).to_string())

os.makedirs("figures", exist_ok=True)
plt.figure(figsize=(12, 4.5))
plt.plot(test.Date, y, color="black", lw=1.6, label="Actual")
plt.plot(test.Date, preds["Naive baseline (tomorrow = today)"], color="gray", lw=1.2, ls=":", label="Naive baseline")
plt.plot(test.Date, preds["Decision Tree"], color="tab:blue", lw=1.2, ls="--", label="Decision Tree")
plt.plot(test.Date, preds["Random Forest"], color="tab:green", lw=1.2, ls="--", label="Random Forest")
plt.title("Dow Jones next-day close: actual vs. predictions (test set)")
plt.ylabel("Points"); plt.legend(); plt.grid(alpha=0.3); plt.tight_layout()
plt.savefig("figures/test_predictions.png", dpi=150)

imp = pd.Series(rf.feature_importances_, index=FEATURES).sort_values()
plt.figure(figsize=(6, 3.5))
imp.plot(kind="barh", color="tab:green")
plt.title("Random Forest feature importance"); plt.tight_layout()
plt.savefig("figures/feature_importance.png", dpi=150)
print("\nFigures saved in figures/")
