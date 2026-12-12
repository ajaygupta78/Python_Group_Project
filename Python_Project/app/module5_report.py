"""Module 5: End-to-end pipeline orchestration and standalone HTML report export."""

from __future__ import annotations

import html
from pathlib import Path
from typing import IO, Any, Optional, Union

import pandas as pd

from app.module1_preprocessing import clean_transactions, load_transactions, make_sample_data
from app.module2_analysis import add_categories, category_share, monthly_summary
from app.module3_forecast import backtest, category_budget, f_mavg
from app.module4_advice import compute_findings, generate_advice


def format_inr(value: float | int) -> str:
    """Format a numeric rupee amount with Indian digit grouping (e.g., ₹2,93,225)."""
    amount = round(float(value))
    sign = "-" if amount < 0 else ""
    digits = str(abs(amount))
    if len(digits) <= 3:
        return f"{sign}₹{digits}"
    last3 = digits[-3:]
    rest = digits[:-3]
    groups: list[str] = []
    while len(rest) > 2:
        groups.append(rest[-2:])
        rest = rest[:-2]
    if rest:
        groups.append(rest)
    formatted = ",".join(reversed(groups)) + "," + last3
    return f"{sign}₹{formatted}"


def render_html_report(result: dict[str, Any]) -> str:
    """Render a standalone, printable HTML report with all 5 required sections."""
    audit = result["audit"]
    findings = result["findings"]
    monthly_rows = result["monthly_summary"]
    category_rows = result["category_share"]
    cat_budget = result["category_budget"]
    backtest_rows = result["backtest"]
    advice = result["advice"]

    def _fmt_mom(val: Optional[float]) -> str:
        return "—" if val is None else f"{val:+.2f}%"

    monthly_trs = "\n".join(
        f"<tr>"
        f"<td>{html.escape(str(r['month']))}</td>"
        f"<td class='num'>{format_inr(r['income'])}</td>"
        f"<td class='num'>{format_inr(r['expense'])}</td>"
        f"<td class='num'>{format_inr(r['savings'])}</td>"
        f"<td class='num'>{r['savings_rate_pct']:.2f}%</td>"
        f"<td class='num'>{_fmt_mom(r['expense_change_pct'])}</td>"
        f"</tr>"
        for r in monthly_rows
    )

    cat_trs = "\n".join(
        f"<tr>"
        f"<td>{html.escape(str(r['category']))}</td>"
        f"<td class='num'>{format_inr(r['amount'])}</td>"
        f"<td class='num'>{r['share_pct']:.2f}%</td>"
        f"</tr>"
        for r in category_rows
    )

    budget_trs = "\n".join(
        f"<tr><td>{html.escape(str(cat))}</td><td class='num'>{format_inr(amt)}</td></tr>"
        for cat, amt in cat_budget.items()
    )

    backtest_trs = "\n".join(
        f"<tr>"
        f"<td>{html.escape(str(r['model']))}{' (Best)' if r['is_best'] else ''}</td>"
        f"<td class='num'>{format_inr(r['mae'])}</td>"
        f"<td class='num'>{r['mape']:.2f}%</td>"
        f"</tr>"
        for r in backtest_rows
    )

    advice_items = "\n".join(
        f"<li>{html.escape(pt)}</li>" for pt in advice.get("advice_points", [])
    )
    disclaimer_html = html.escape(advice.get("disclaimer", ""))

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>AI-Based Financial Budget Planner Report</title>
  <style>
    body {{ font-family: 'Segoe UI', system-ui, sans-serif; color: #0f172a; background: #f8fafc; margin: 0; padding: 32px; }}
    .container {{ max-width: 960px; margin: 0 auto; background: #ffffff; border: 1px solid #e2e8f0; border-radius: 16px; padding: 32px; box-shadow: 0 4px 20px rgba(15, 23, 42, 0.06); }}
    h1 {{ margin: 0 0 6px; font-size: 26px; color: #1e1b4b; }}
    .subtitle {{ color: #64748b; margin-bottom: 24px; font-size: 14px; }}
    h2 {{ margin-top: 28px; margin-bottom: 12px; font-size: 18px; color: #312e81; border-bottom: 2px solid #e0e7ff; padding-bottom: 6px; }}
    .grid {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; margin-bottom: 16px; }}
    .card {{ background: #f8fafc; border: 1px solid #e2e8f0; border-radius: 12px; padding: 14px; }}
    .card .label {{ font-size: 12px; color: #64748b; margin-bottom: 4px; }}
    .card .value {{ font-size: 20px; font-weight: 700; font-variant-numeric: tabular-nums; }}
    table {{ width: 100%; border-collapse: collapse; margin-top: 8px; font-size: 14px; }}
    th, td {{ padding: 10px 12px; border-bottom: 1px solid #e2e8f0; text-align: left; }}
    th {{ background: #f1f5f9; font-weight: 600; color: #334155; }}
    .num {{ text-align: right; font-variant-numeric: tabular-nums; }}
    .badge {{ display: inline-block; padding: 4px 10px; border-radius: 999px; font-size: 12px; font-weight: 600; background: #dcfce7; color: #166534; }}
    .audit {{ font-size: 13px; color: #475569; background: #eef2ff; padding: 10px 14px; border-radius: 10px; margin-bottom: 20px; }}
    ul.advice {{ padding-left: 18px; line-height: 1.65; }}
    .disclaimer {{ margin-top: 12px; padding: 10px 14px; background: #fffbeb; border: 1px solid #fde68a; border-radius: 10px; font-size: 13px; color: #92400e; }}
  </style>
</head>
<body>
  <div class="container">
    <h1>AI-Based Financial Budget Planner</h1>
    <div class="subtitle">Automated Cash-Flow Analytics, Forecasting &amp; Zero-Hallucination Advice Report</div>

    <div class="audit">
      <strong>Data Audit:</strong> {audit['rows_in']} rows in &rarr; {audit['invalid_removed']} invalid removed,
      {audit['duplicates_removed']} duplicates removed &rarr; <strong>{audit['rows_out']} clean rows processed</strong>
    </div>

    <h2>1. Overview</h2>
    <div class="grid">
      <div class="card"><div class="label">Total Income</div><div class="value">{format_inr(findings['total_income'])}</div></div>
      <div class="card"><div class="label">Total Expenses</div><div class="value">{format_inr(findings['total_expense'])}</div></div>
      <div class="card"><div class="label">Net Savings</div><div class="value">{format_inr(findings['net_savings'])}</div></div>
      <div class="card"><div class="label">Next-Month Budget</div><div class="value">{format_inr(findings['next_month_budget'])}</div></div>
    </div>
    <p>
      <strong>50/30/20 Breakdown:</strong>
      Needs {findings['needs_pct']:.2f}% ({format_inr(findings['needs_amount'])}) &bull;
      Wants {findings['wants_pct']:.2f}% ({format_inr(findings['wants_amount'])}) &bull;
      Savings {findings['savings_pct']:.2f}% ({format_inr(findings['net_savings'])})
    </p>

    <h2>2. Monthly summary</h2>
    <table>
      <thead>
        <tr><th>Month</th><th class="num">Income</th><th class="num">Expenses</th><th class="num">Savings</th><th class="num">Savings Rate</th><th class="num">Expense MoM</th></tr>
      </thead>
      <tbody>{monthly_trs}</tbody>
    </table>

    <h2>3. Expenses by category</h2>
    <table>
      <thead>
        <tr><th>Category</th><th class="num">Amount</th><th class="num">Share</th></tr>
      </thead>
      <tbody>{cat_trs}</tbody>
    </table>

    <h2>4. Next-month budget</h2>
    <p>Forecasted via 3-Month Moving Average: <strong>{format_inr(findings['next_month_budget'])}</strong> (Category sum: <strong>{format_inr(sum(cat_budget.values()))}</strong>)</p>
    <table>
      <thead>
        <tr><th>Category</th><th class="num">Allocated Budget</th></tr>
      </thead>
      <tbody>{budget_trs}</tbody>
    </table>
    <h3 style="margin-top:18px;font-size:15px;color:#334155;">Rolling-Origin Back-Test Comparison</h3>
    <table>
      <thead>
        <tr><th>Model</th><th class="num">MAE</th><th class="num">MAPE</th></tr>
      </thead>
      <tbody>{backtest_trs}</tbody>
    </table>

    <h2>5. Advice</h2>
    <p><span class="badge">{"100% Number-Verified (Zero Hallucination)" if advice['verified'] else "Validation Flagged"}</span></p>
    <ul class="advice">{advice_items}</ul>
    <div class="disclaimer">{disclaimer_html}</div>
  </div>
</body>
</html>"""


def run_pipeline(
    df_or_path: Optional[Union[pd.DataFrame, str, Path, IO[bytes], IO[str]]] = None,
    api_key: Optional[str] = None,
    output_html_path: Optional[Union[str, Path]] = None,
) -> dict[str, Any]:
    """Run Modules 1-5 end-to-end and generate standalone budget_report.html."""
    raw_df = make_sample_data() if df_or_path is None else load_transactions(df_or_path)
    cleaned_df, audit = clean_transactions(raw_df)
    categorized_df = add_categories(cleaned_df)

    m_summary = monthly_summary(categorized_df)
    cat_share_df = category_share(categorized_df)

    expense_series = m_summary["expense"].tolist() if not m_summary.empty else []
    forecast_next = round(f_mavg(expense_series, k=3), 2)
    bt_df = backtest(expense_series, min_train=3)
    cat_budget = category_budget(categorized_df, k=3)

    findings = compute_findings(
        categorized_df,
        monthly_df=m_summary,
        cat_df=cat_share_df,
        next_month_budget=forecast_next,
    )
    advice = generate_advice(findings, next_budget=cat_budget, api_key=api_key)

    monthly_records = [
        {
            "month": str(row["month"]),
            "income": float(row["income"]),
            "expense": float(row["expense"]),
            "savings": float(row["savings"]),
            "savings_rate_pct": float(row["savings_rate_pct"]),
            "expense_change_pct": (
                None if pd.isna(row["expense_change_pct"]) else float(row["expense_change_pct"])
            ),
        }
        for _, row in m_summary.iterrows()
    ]

    category_records = [
        {
            "category": str(row["category"]),
            "amount": float(row["amount"]),
            "share_pct": float(row["share_pct"]),
        }
        for _, row in cat_share_df.iterrows()
    ]

    backtest_records = [
        {
            "model": str(row["model"]),
            "mae": float(row["mae"]),
            "mape": float(row["mape"]),
            "is_best": bool(row["is_best"]),
        }
        for _, row in bt_df.iterrows()
    ]

    transactions_records = [
        {
            "date": row["date"].strftime("%Y-%m-%d"),
            "description": str(row["description"]),
            "category": str(row["category"]),
            "type": str(row["type"]),
            "amount": round(float(row["amount"]), 2),
            "month": str(row["month"]),
        }
        for _, row in categorized_df.iterrows()
    ]

    result: dict[str, Any] = {
        "audit": audit,
        "findings": findings,
        "monthly_summary": monthly_records,
        "category_share": category_records,
        "category_budget": cat_budget,
        "category_budget_total": int(sum(cat_budget.values())),
        "forecast_next_month": forecast_next,
        "backtest": backtest_records,
        "advice": advice,
        "transactions": transactions_records,
    }

    report_html = render_html_report(result)
    result["report_html"] = report_html

    target_path = Path(output_html_path) if output_html_path is not None else Path("budget_report.html")
    target_path.write_text(report_html, encoding="utf-8")
    result["report_path"] = str(target_path)
    return result
