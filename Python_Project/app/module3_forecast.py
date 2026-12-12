"""Module 3: Time-series forecasting, rolling-origin backtesting, and category budgets."""

from __future__ import annotations

from typing import Callable, Iterable

import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

from app.module2_analysis import add_categories


def f_naive(y: Iterable[float]) -> float:
    """Naive forecast: repeat the most recent observation."""
    arr = np.asarray(list(y), dtype=float)
    if arr.size == 0:
        return 0.0
    return float(arr[-1])


def f_mavg(y: Iterable[float], k: int = 3) -> float:
    """k-period trailing moving average forecast."""
    arr = np.asarray(list(y), dtype=float)
    if arr.size == 0:
        return 0.0
    window = arr[-k:] if k > 0 else arr
    return float(np.mean(window))


def f_linear(y: Iterable[float]) -> float:
    """One-step-ahead ordinary least squares linear trend forecast."""
    arr = np.asarray(list(y), dtype=float)
    if arr.size == 0:
        return 0.0
    if arr.size == 1:
        return float(arr[0])

    x = np.arange(arr.size, dtype=float).reshape(-1, 1)
    model = LinearRegression()
    model.fit(x, arr)
    pred = float(model.predict(np.array([[float(arr.size)]]))[0])
    return max(0.0, pred)


def backtest(series: Iterable[float], min_train: int = 3) -> pd.DataFrame:
    """Evaluate Naive, 3-Month Moving Average, and Linear Trend via rolling-origin backtesting."""
    arr = np.asarray(list(series), dtype=float)
    models: list[tuple[str, Callable[[np.ndarray], float]]] = [
        ("Naive", f_naive),
        ("3-Month Moving Average", lambda train: f_mavg(train, k=3)),
        ("Linear Trend", f_linear),
    ]

    if arr.size <= min_train:
        rows = [
            {"model": name, "mae": 0.0, "mape": 0.0, "is_best": name == "3-Month Moving Average"}
            for name, _ in models
        ]
        return pd.DataFrame(rows)

    results: list[dict[str, float | str | bool]] = []
    for name, fn in models:
        abs_errors: list[float] = []
        apes: list[float] = []
        for idx in range(min_train, arr.size):
            train = arr[:idx]
            actual = float(arr[idx])
            pred = float(fn(train))
            err = abs(actual - pred)
            abs_errors.append(err)
            apes.append((err / actual) * 100.0 if actual != 0 else 0.0)

        results.append(
            {
                "model": name,
                "mae": round(float(np.mean(abs_errors)), 2),
                "mape": round(float(np.mean(apes)), 2),
                "is_best": False,
            }
        )

    df_res = pd.DataFrame(results)
    best_idx = int(df_res["mae"].idxmin())
    df_res.loc[best_idx, "is_best"] = True
    return df_res


def category_budget(df: pd.DataFrame, k: int = 3) -> dict[str, int]:
    """Compute mean of the last k months per expense category, rounded to whole rupees."""
    work = df if "category" in df.columns else add_categories(df)
    if "month" not in work.columns:
        work = work.copy()
        work["month"] = pd.to_datetime(work["date"]).dt.strftime("%Y-%m")

    expenses = work.loc[work["type"] == "expense"]
    if expenses.empty:
        return {}

    pivot = (
        expenses.pivot_table(
            index="month",
            columns="category",
            values="amount",
            aggfunc="sum",
            fill_value=0,
        )
        .sort_index()
    )
    tail = pivot.tail(k) if k > 0 else pivot
    means = tail.mean(axis=0).round(0).astype(int)
    sorted_items = sorted(means.items(), key=lambda item: (-int(item[1]), str(item[0])))
    return {str(cat): int(val) for cat, val in sorted_items}
