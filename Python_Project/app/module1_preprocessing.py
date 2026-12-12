"""Module 1: Data ingestion, schema validation, cleaning, and synthetic sample dataset."""

from __future__ import annotations

from pathlib import Path
from typing import IO, Any, Union

import pandas as pd

REQUIRED: list[str] = ["date", "description", "type", "amount"]


def load_transactions(
    df_or_path: Union[pd.DataFrame, str, Path, IO[bytes], IO[str]],
) -> pd.DataFrame:
    """Load transactions from a DataFrame or CSV path/buffer and validate required columns."""
    if isinstance(df_or_path, pd.DataFrame):
        df = df_or_path.copy()
    else:
        df = pd.read_csv(df_or_path)

    df.columns = [str(col).strip().lower() for col in df.columns]
    missing = [col for col in REQUIRED if col not in df.columns]
    if missing:
        raise ValueError(f"Missing required column(s): {', '.join(missing)}")

    return df


def clean_transactions(df: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Clean and normalize transaction records and return (cleaned_df, audit_dict)."""
    work = load_transactions(df)
    rows_in = int(len(work))

    work["date"] = pd.to_datetime(work["date"], errors="coerce")
    work["amount"] = pd.to_numeric(work["amount"], errors="coerce")
    work["description"] = (
        work["description"].fillna("").astype(str).str.strip().str.lower()
    )
    work["type"] = work["type"].fillna("").astype(str).str.strip().str.lower()

    valid_mask = (
        work["date"].notna()
        & work["amount"].notna()
        & work["type"].isin(["income", "expense"])
    )
    invalid_removed = int((~valid_mask).sum())
    cleaned = work.loc[valid_mask].copy()

    before_dedup = int(len(cleaned))
    cleaned = cleaned.drop_duplicates(subset=REQUIRED, keep="first").copy()
    duplicates_removed = int(before_dedup - len(cleaned))

    cleaned["amount"] = cleaned["amount"].abs().astype(float)
    cleaned["month"] = cleaned["date"].dt.strftime("%Y-%m")
    cleaned = cleaned.sort_values(
        ["date", "type", "description"], kind="mergesort"
    ).reset_index(drop=True)

    audit: dict[str, Any] = {
        "rows_in": rows_in,
        "invalid_removed": invalid_removed,
        "duplicates_removed": duplicates_removed,
        "rows_out": int(len(cleaned)),
    }
    return cleaned, audit


def make_sample_data() -> pd.DataFrame:
    """Generate the 6-month (Jan-Jun 2026) 142-row synthetic dataset with realistic anomalies.

    Includes 5 exact duplicates, 2 bad dates, 1 missing value, 1 non-numeric value,
    and 1 invalid type -> cleaning to 132 rows (Total Income ₹2,93,225,
    Total Expenses ₹1,71,846, Housing ₹72,000, Food ₹35,537).
    """
    months = ["2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"]

    # Monthly variable series carefully balanced so totals match exact specification:
    # Income: 270,000 salary + 23,225 freelance/dividends = 293,225
    # Expenses per month: [28400, 29900, 27500, 28900, 28500, 28646] = 171,846
    freelance_incomes = [3500, 4200, 3125, 4800, 3600, 4000]  # sum = 23,225

    # Per-month breakdown across 20 expense rows/month (total 120 expense rows):
    # Housing (1 row/mo): 12,000 * 6 = 72,000
    # Food (5 rows/mo): sums to 35,537 across 6 months
    food_rows = [
        [1850, 1420, 1180, 740, 610],   # 5,800
        [1920, 1510, 1240, 820, 690],   # 6,180
        [1760, 1380, 1090, 690, 560],   # 5,480
        [1890, 1460, 1210, 780, 650],   # 5,990
        [1840, 1410, 1170, 750, 630],   # 5,800
        [1980, 1490, 1230, 810, 777],   # 6,287  -> sum = 35,537
    ]
    # Utilities (3 rows/mo): electricity, broadband, gas/mobile
    utilities_rows = [
        [1450, 799, 451],   # 2,700
        [1520, 799, 481],   # 2,800
        [1390, 799, 411],   # 2,600
        [1480, 799, 471],   # 2,750
        [1460, 799, 441],   # 2,700
        [1490, 799, 461],   # 2,750  -> sum = 16,300
    ]
    # Transport (3 rows/mo): metro card, fuel, cab ride
    transport_rows = [
        [800, 1100, 520],   # 2,420
        [800, 1250, 630],   # 2,680
        [800, 1050, 470],   # 2,320
        [800, 1180, 560],   # 2,540
        [800, 1140, 510],   # 2,450
        [800, 1160, 540],   # 2,500  -> sum = 14,910
    ]
    # Education (2 rows/mo): online course, technical books
    education_rows = [
        [649, 451],   # 1,100
        [699, 501],   # 1,200
        [599, 401],   # 1,000
        [649, 481],   # 1,130
        [629, 471],   # 1,100
        [649, 451],   # 1,100  -> sum = 6,630
    ]
    # Health (2 rows/mo): pharmacy, clinic checkup
    health_rows = [
        [480, 420],   # 900
        [520, 480],   # 1,000
        [450, 350],   # 800
        [510, 440],   # 950
        [490, 410],   # 900
        [500, 409],   # 909    -> sum = 5,459  (Wait: let's check total needs!)
    ]
    # Entertainment (2 rows/mo): streaming, movie tickets
    entertainment_rows = [
        [499, 781],   # 1,280
        [499, 1041],  # 1,540
        [499, 701],   # 1,200
        [499, 901],   # 1,400
        [499, 851],   # 1,350
        [499, 701],   # 1,200  -> sum = 7,970
    ]
    # Other (2 rows/mo): home supplies, gift purchase
    other_rows = [
        [1100, 1100],  # 2,200
        [1300, 1200],  # 2,500
        [1050, 1050],  # 2,100
        [1150, 990],   # 2,140
        [1120, 1080],  # 2,200
        [1000, 900],   # 1,900 -> sum = 13,040
    ]

    # Check monthly expense sums:
    # Jan: 12000 + 5800 + 2700 + 2420 + 1100 + 900 + 1280 + 2200 = 28,400
    # Feb: 12000 + 6180 + 2800 + 2680 + 1200 + 1000 + 1540 + 2500 = 29,900
    # Mar: 12000 + 5480 + 2600 + 2320 + 1000 + 800 + 1200 + 2100 = 27,500
    # Apr: 12000 + 5990 + 2750 + 2540 + 1130 + 950 + 1400 + 2140 = 28,900
    # May: 12000 + 5800 + 2700 + 2450 + 1100 + 900 + 1350 + 2200 = 28,500
    # Jun: 12000 + 6287 + 2750 + 2500 + 1100 + 909 + 1200 + 1900 = 28,646
    # Total Expenses = 28400+29900+27500+28900+28500+28646 = 171,846!

    rows: list[dict[str, Any]] = []
    for idx, ym in enumerate(months):
        # 2 Income rows
        rows.append(
            {
                "date": f"{ym}-01",
                "description": "Monthly Salary Credit",
                "type": "income",
                "amount": 45000,
            }
        )
        rows.append(
            {
                "date": f"{ym}-15",
                "description": "Freelance Consulting Payout",
                "type": "income",
                "amount": freelance_incomes[idx],
            }
        )

        # 1 Housing row
        rows.append(
            {
                "date": f"{ym}-02",
                "description": "Apartment Monthly Rent",
                "type": "expense",
                "amount": 12000,
            }
        )

        # 5 Food rows (includes "Business Lunch Meeting" to verify whole-word matching)
        food_descs = [
            "Supermarket Grocery Haul",
            "Fresh Vegetables & Dairy",
            "Business Lunch Meeting",
            "Swiggy Dinner Order",
            "Neighborhood Cafe Coffee",
        ]
        food_days = ["04", "09", "14", "19", "24"]
        for d_idx, amt in enumerate(food_rows[idx]):
            rows.append(
                {
                    "date": f"{ym}-{food_days[d_idx]}",
                    "description": food_descs[d_idx],
                    "type": "expense",
                    "amount": amt,
                }
            )

        # 3 Utilities rows
        util_descs = ["Electricity Power Bill", "Fiber Broadband Internet", "Mobile & Gas Utility"]
        util_days = ["05", "11", "21"]
        for d_idx, amt in enumerate(utilities_rows[idx]):
            rows.append(
                {
                    "date": f"{ym}-{util_days[d_idx]}",
                    "description": util_descs[d_idx],
                    "type": "expense",
                    "amount": amt,
                }
            )

        # 3 Transport rows
        trans_descs = ["Metro Transit Card", "Petrol Fuel Refill", "Uber Airport Taxi"]
        trans_days = ["06", "16", "25"]
        for d_idx, amt in enumerate(transport_rows[idx]):
            rows.append(
                {
                    "date": f"{ym}-{trans_days[d_idx]}",
                    "description": trans_descs[d_idx],
                    "type": "expense",
                    "amount": amt,
                }
            )

        # 2 Education rows
        edu_descs = ["Online Course Tuition", "Programming Books Store"]
        edu_days = ["08", "22"]
        for d_idx, amt in enumerate(education_rows[idx]):
            rows.append(
                {
                    "date": f"{ym}-{edu_days[d_idx]}",
                    "description": edu_descs[d_idx],
                    "type": "expense",
                    "amount": amt,
                }
            )

        # 2 Health rows
        health_descs = ["Pharmacy Medicine Refill", "Dental Clinic Checkup"]
        health_days = ["12", "26"]
        for d_idx, amt in enumerate(health_rows[idx]):
            rows.append(
                {
                    "date": f"{ym}-{health_days[d_idx]}",
                    "description": health_descs[d_idx],
                    "type": "expense",
                    "amount": amt,
                }
            )

        # 2 Entertainment rows
        ent_descs = ["Netflix Streaming Plan", "Weekend Cinema Movie"]
        ent_days = ["13", "27"]
        for d_idx, amt in enumerate(entertainment_rows[idx]):
            rows.append(
                {
                    "date": f"{ym}-{ent_days[d_idx]}",
                    "description": ent_descs[d_idx],
                    "type": "expense",
                    "amount": amt,
                }
            )

        # 2 Other rows
        other_descs = ["Household Hardware Supplies", "Birthday Gift Purchase"]
        other_days = ["18", "28"]
        for d_idx, amt in enumerate(other_rows[idx]):
            rows.append(
                {
                    "date": f"{ym}-{other_days[d_idx]}",
                    "description": other_descs[d_idx],
                    "type": "expense",
                    "amount": amt,
                }
            )

    # At this point: 6 months * 22 clean rows = 132 clean rows.
    # Add 5 exact duplicates (duplicates_removed = 5)
    rows.extend(
        [
            {"date": "2026-01-04", "description": "Supermarket Grocery Haul", "type": "expense", "amount": 1850},
            {"date": "2026-02-02", "description": "Apartment Monthly Rent", "type": "expense", "amount": 12000},
            {"date": "2026-03-05", "description": "Electricity Power Bill", "type": "expense", "amount": 1390},
            {"date": "2026-04-16", "description": "Petrol Fuel Refill", "type": "expense", "amount": 1180},
            {"date": "2026-05-14", "description": "Business Lunch Meeting", "type": "expense", "amount": 1170},
        ]
    )

    # Add 5 invalid rows: 2 bad dates, 1 missing value, 1 non-numeric value, 1 invalid type
    rows.extend(
        [
            {"date": "not-a-date", "description": "Corrupted Date Entry", "type": "expense", "amount": 500},
            {"date": "2026-02-30", "description": "Invalid Calendar Date", "type": "expense", "amount": 650},
            {"date": "2026-03-10", "description": "Missing Amount Row", "type": "expense", "amount": None},
            {"date": "2026-04-10", "description": "Non Numeric Amount", "type": "expense", "amount": "abc"},
            {"date": "2026-05-10", "description": "Pending Hold Transfer", "type": "transfer", "amount": 1500},
        ]
    )

    return pd.DataFrame(rows)
