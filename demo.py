"""Demo: pick a date and get each model's prediction for the next trading day's close.

Usage:
    python demo.py                      # latest date in the data
    python demo.py --fecha 2022-09-13   # any trading day (YYYY-MM-DD)

If the date is a weekend or holiday, the last trading day before it is used.
Models are trained only on May 2018 - Apr 2022; dates after that are out of sample.
"""
import argparse
import numpy as np
import pandas as pd
from modelo import load, train, split_index, FEATURES

ap = argparse.ArgumentParser(description="Dow Jones next-day close prediction")
ap.add_argument("--fecha", help="Date, YYYY-MM-DD")
args = ap.parse_args()

df = load()
first, last = df.Date.iloc[0].date(), df.Date.iloc[-1].date()

if args.fecha:
    try:
        f = pd.Timestamp(args.fecha)
    except ValueError:
        raise SystemExit("Invalid date. Use the format YYYY-MM-DD, e.g. 2022-09-13.")
    hit = np.flatnonzero(df.Date <= f)
    if len(hit) == 0:
        raise SystemExit(f"Use a date from {first} to {last}.")
    i = int(hit[-1])
    if df.Date.iloc[i] != f:
        print(f"{f.date()} is not a trading day; using {df.Date.iloc[i].date()} instead.")
else:
    i = len(df) - 1

dt, rf = train(df)
row = df.iloc[[i]]
x = row[FEATURES]
today = float(row.Adj_Close.iloc[0])
actual = row.Target.iloc[0]
sample = "out of sample" if i >= split_index(df) else "in the training period"

print(f"\nINPUT: Dow Jones on {row.Date.iloc[0].date()} ({sample})")
print(row[["Date", "Open", "High", "Low", "Close", "Volume"]].to_string(index=False))
print("\nOUTPUT: predicted close for the next trading day")
for name, p in [("Naive baseline", today), ("Decision Tree", dt.predict(x)[0]), ("Random Forest", rf.predict(x)[0])]:
    err = "" if np.isnan(actual) else f"   (error {p - actual:+,.0f})"
    print(f"  {name:<15} {p:>10,.2f}{err}")
print(f"  {'Actual':<15} {'not available' if np.isnan(actual) else f'{actual:>10,.2f}'}")
