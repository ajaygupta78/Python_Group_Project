"""Module 2: Whole-word regex categorization, monthly aggregation, and category share."""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

CATEGORY_KEYWORDS: dict[str, set[str]] = {
    "Housing": {
        "rent",
        "housing",
        "apartment",
        "lease",
        "mortgage",
        "maintenance",
        "property",
        "society",
        "flat",
    },
    "Food": {
        "food",
        "grocery",
        "groceries",
        "supermarket",
        "restaurant",
        "cafe",
        "coffee",
        "lunch",
        "dinner",
        "breakfast",
        "swiggy",
        "zomato",
        "bakery",
        "vegetables",
        "dairy",
        "meal",
        "snack",
        "dining",
    },
    "Transport": {
        "bus",
        "metro",
        "train",
        "uber",
        "ola",
        "taxi",
        "cab",
        "fuel",
        "petrol",
        "diesel",
        "transit",
        "commute",
        "flight",
        "parking",
        "toll",
        "auto",
        "rickshaw",
    },
    "Utilities": {
        "electricity",
        "power",
        "water",
        "gas",
        "internet",
        "broadband",
        "fiber",
        "wifi",
        "mobile",
        "phone",
        "recharge",
        "bill",
        "utility",
    },
    "Education": {
        "education",
        "tuition",
        "course",
        "udemy",
        "coursera",
        "book",
        "books",
        "school",
        "college",
        "exam",
        "workshop",
        "seminar",
        "training",
    },
    "Entertainment": {
        "entertainment",
        "movie",
        "cinema",
        "netflix",
        "spotify",
        "streaming",
        "concert",
        "game",
        "gaming",
        "music",
        "park",
        "show",
        "theater",
    },
    "Health": {
        "health",
        "medical",
        "pharmacy",
        "medicine",
        "doctor",
        "clinic",
        "hospital",
        "dental",
        "checkup",
        "gym",
        "fitness",
        "lab",
        "diagnostic",
    },
}

EXPENSE_CATEGORIES: list[str] = list(CATEGORY_KEYWORDS.keys()) + ["Other"]


def categorize_transaction(description: str, tx_type: str = "expense") -> str:
    """Categorize a single transaction using whole-word regex matching."""
    if str(tx_type).strip().lower() == "income":
        return "Income"

    tokens = set(re.findall(r"[a-z]+", str(description).lower()))
    for category, keywords in CATEGORY_KEYWORDS.items():
        if tokens & keywords:
            return category
    return "Other"


def add_categories(df: pd.DataFrame) -> pd.DataFrame:
    """Return a copy of df with a derived 'category' column."""
    work = df.copy()
    work["category"] = [
        categorize_transaction(desc, tx_type)
        for desc, tx_type in zip(work["description"], work["type"])
    ]
    return work


def monthly_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Compute monthly income, expense, savings, savings_rate_pct, and expense_change_pct."""
    work = df.copy()
    if "month" not in work.columns:
        work["month"] = pd.to_datetime(work["date"]).dt.strftime("%Y-%m")

    if work.empty:
        return pd.DataFrame(
            columns=[
                "month",
                "income",
                "expense",
                "savings",
                "savings_rate_pct",
                "expense_change_pct",
            ]
        )

    pivot = (
        work.pivot_table(
            index="month",
            columns="type",
            values="amount",
            aggfunc="sum",
            fill_value=0,
        )
        .sort_index()
    )
    income = pivot["income"] if "income" in pivot.columns else pd.Series(0.0, index=pivot.index)
    expense = pivot["expense"] if "expense" in pivot.columns else pd.Series(0.0, index=pivot.index)
    savings = income - expense

    savings_rate = np.where(income > 0, (savings / income) * 100.0, 0.0)
    exp_change = expense.pct_change().replace([np.inf, -np.inf], np.nan) * 100.0

    summary = pd.DataFrame(
        {
            "month": pivot.index.astype(str),
            "income": income.round(2).to_numpy(),
            "expense": expense.round(2).to_numpy(),
            "savings": savings.round(2).to_numpy(),
            "savings_rate_pct": np.round(savings_rate, 2),
            "expense_change_pct": np.round(exp_change.to_numpy(), 2),
        }
    )
    return summary.reset_index(drop=True)


def category_share(df: pd.DataFrame) -> pd.DataFrame:
    """Compute total amount and share_pct per expense category, sorted descending."""
    work = df if "category" in df.columns else add_categories(df)
    expenses = work.loc[work["type"] == "expense"]

    if expenses.empty:
        return pd.DataFrame(columns=["category", "amount", "share_pct"])

    grouped = (
        expenses.groupby("category", as_index=False)["amount"]
        .sum()
        .sort_values("amount", ascending=False)
        .reset_index(drop=True)
    )
    total_expense = float(grouped["amount"].sum())
    grouped["amount"] = grouped["amount"].round(2)
    grouped["share_pct"] = (
        (grouped["amount"] / total_expense * 100.0).round(2)
        if total_expense > 0
        else 0.0
    )
    return grouped
