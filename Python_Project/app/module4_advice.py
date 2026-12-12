"""Module 4: 50/30/20 analysis, prompt engineering, hallucination guard, and AI coach."""

from __future__ import annotations

import re
from typing import Any, Mapping, Optional

import pandas as pd

from app.module2_analysis import add_categories, category_share

NEEDS: list[str] = ["Housing", "Food", "Utilities", "Transport", "Education", "Health"]


def _fmt_num(val: float) -> str:
    """Format a number cleanly without commas so regex validation matches exact digits."""
    rounded = round(float(val), 2)
    if rounded.is_integer():
        return str(int(rounded))
    return f"{rounded:.2f}".rstrip("0").rstrip(".")


def compute_findings(
    df: pd.DataFrame,
    monthly_df: Optional[pd.DataFrame] = None,
    cat_df: Optional[pd.DataFrame] = None,
    next_month_budget: float = 0.0,
) -> dict[str, Any]:
    """Compute 50/30/20 allocation percentages, savings metrics, and top expense category."""
    work = df if "category" in df.columns else add_categories(df)
    total_income = float(work.loc[work["type"] == "income", "amount"].sum())
    expenses = work.loc[work["type"] == "expense"]
    total_expense = float(expenses["amount"].sum())
    net_savings = total_income - total_expense

    needs_amount = float(expenses.loc[expenses["category"].isin(NEEDS), "amount"].sum())
    wants_amount = float(expenses.loc[~expenses["category"].isin(NEEDS), "amount"].sum())

    if total_income > 0:
        needs_pct = round((needs_amount / total_income) * 100.0, 2)
        wants_pct = round((wants_amount / total_income) * 100.0, 2)
        savings_pct = round((net_savings / total_income) * 100.0, 2)
    else:
        needs_pct = 0.0
        wants_pct = 0.0
        savings_pct = 0.0

    cats = cat_df if cat_df is not None else category_share(work)
    if not cats.empty:
        top_row = cats.iloc[0]
        top_category = str(top_row["category"])
        top_category_amount = round(float(top_row["amount"]), 2)
        top_category_pct = round(float(top_row["share_pct"]), 2)
    else:
        top_category = "None"
        top_category_amount = 0.0
        top_category_pct = 0.0

    months_count = int(work["month"].nunique()) if "month" in work.columns else 0
    avg_savings_rate = (
        round(float(monthly_df["savings_rate_pct"].mean()), 2)
        if monthly_df is not None and not monthly_df.empty
        else savings_pct
    )

    return {
        "months_count": months_count,
        "total_income": round(total_income, 2),
        "total_expense": round(total_expense, 2),
        "net_savings": round(net_savings, 2),
        "needs_amount": round(needs_amount, 2),
        "wants_amount": round(wants_amount, 2),
        "needs_pct": needs_pct,
        "wants_pct": wants_pct,
        "savings_pct": savings_pct,
        "avg_savings_rate_pct": avg_savings_rate,
        "top_category": top_category,
        "top_category_amount": top_category_amount,
        "top_category_pct": top_category_pct,
        "next_month_budget": round(float(next_month_budget), 2),
    }


def build_prompt(
    findings: Mapping[str, Any],
    next_budget: Mapping[str, int | float] | float | int | None = None,
) -> str:
    """Build a structured 6-section prompt grounding every numeric fact in verified data."""
    if isinstance(next_budget, Mapping):
        budget_lines = "\n".join(
            f"- {cat}: Rs. {_fmt_num(amt)}" for cat, amt in next_budget.items()
        )
        budget_total = sum(float(v) for v in next_budget.values())
    elif next_budget is not None:
        budget_total = float(next_budget)
        budget_lines = f"- Total Recommended Budget: Rs. {_fmt_num(budget_total)}"
    else:
        budget_total = float(findings.get("next_month_budget", 0.0))
        budget_lines = f"- Total Recommended Budget: Rs. {_fmt_num(budget_total)}"

    forecast_val = float(findings.get("next_month_budget", budget_total))

    prompt = (
        "ROLE:\n"
        "You are an explainable personal finance coach helping a user review verified "
        "household cash flow and budget forecasts.\n\n"
        "DATA:\n"
        f"- Period Analyzed: {_fmt_num(findings.get('months_count', 0))} months\n"
        f"- Total Income: Rs. {_fmt_num(findings.get('total_income', 0))}\n"
        f"- Total Expenses: Rs. {_fmt_num(findings.get('total_expense', 0))}\n"
        f"- Net Savings: Rs. {_fmt_num(findings.get('net_savings', 0))}\n"
        f"- Needs Allocation: {_fmt_num(findings.get('needs_pct', 0))}% "
        f"(Rs. {_fmt_num(findings.get('needs_amount', 0))})\n"
        f"- Wants Allocation: {_fmt_num(findings.get('wants_pct', 0))}% "
        f"(Rs. {_fmt_num(findings.get('wants_amount', 0))})\n"
        f"- Savings Rate: {_fmt_num(findings.get('savings_pct', 0))}% "
        f"(Average Monthly Savings Rate: {_fmt_num(findings.get('avg_savings_rate_pct', 0))}%)\n"
        f"- Top Expense Category: {findings.get('top_category', 'None')} "
        f"(Rs. {_fmt_num(findings.get('top_category_amount', 0))}, "
        f"{_fmt_num(findings.get('top_category_pct', 0))}% of total expenses)\n"
        f"- Next-Month Predicted Budget: Rs. {_fmt_num(forecast_val)}\n"
        f"- Next-Month Category Budgets (Sum Rs. {_fmt_num(budget_total)}):\n"
        f"{budget_lines}\n\n"
        "GUIDELINE:\n"
        "Apply the 50/30/20 personal budgeting benchmark: Needs <= 50%, Wants <= 30%, "
        "and Savings >= 20% of total income.\n\n"
        "RULES:\n"
        "- Use ONLY numbers explicitly present in the DATA or GUIDELINE sections above.\n"
        "- Do NOT invent, estimate, or extrapolate any new percentages, rupee amounts, or dates.\n"
        "- Keep advice concise, supportive, and grounded in the user's top expense category "
        "and 50/30/20 ratios.\n\n"
        "STRUCTURE:\n"
        "Provide exactly 3 numbered advice points (1., 2., 3.) followed by 1 short "
        "warning/disclaimer line.\n\n"
        "EXAMPLE:\n"
        "1. Your Needs spending is <NEEDS_PCT>% against the 50% guideline; review <TOP_CATEGORY> "
        "(Rs. <TOP_AMOUNT>) to keep fixed costs predictable.\n"
        "2. Your Wants spending is <WANTS_PCT>% within the 30% cap, leaving room for "
        "discretionary flexibility.\n"
        "3. Your Savings rate stands at <SAVINGS_PCT>% versus the 20% target; keep next month's "
        "total spending near Rs. <NEXT_BUDGET>.\n"
        "Disclaimer: Educational budget guidance only, not certified financial advice."
    )
    return prompt


def extract_numbers(text: str) -> list[str]:
    """Extract all numeric tokens matching \\d+(?:\\.\\d+)? from text."""
    return re.findall(r"\d+(?:\.\d+)?", text or "")


def find_hallucinated_numbers(text: str, prompt: str) -> list[str]:
    """Return numeric tokens present in text that are absent from prompt."""
    allowed = set(extract_numbers(prompt))
    found = extract_numbers(text)
    seen: set[str] = set()
    invalid: list[str] = []
    for num in found:
        if num not in allowed and num not in seen:
            seen.add(num)
            invalid.append(num)
    return invalid


def validate_advice(text: str, prompt: str) -> bool:
    """Reject advice text if any number in text does not appear in prompt."""
    if not text or not text.strip():
        return False
    return len(find_hallucinated_numbers(text, prompt)) == 0


def make_offline_llm(findings: Mapping[str, Any]) -> str:
    """Deterministic rule-based advisor producing 3 grounded points + 1 disclaimer line."""
    needs_pct = _fmt_num(findings.get("needs_pct", 0))
    wants_pct = _fmt_num(findings.get("wants_pct", 0))
    savings_pct = _fmt_num(findings.get("savings_pct", 0))
    top_cat = str(findings.get("top_category", "Other"))
    top_amt = _fmt_num(findings.get("top_category_amount", 0))
    top_pct = _fmt_num(findings.get("top_category_pct", 0))
    next_budget = _fmt_num(findings.get("next_month_budget", 0))
    net_savings = _fmt_num(findings.get("net_savings", 0))

    needs_status = (
        "within the 50% benchmark"
        if float(findings.get("needs_pct", 0)) <= 50.0
        else "above the 50% benchmark"
    )
    wants_status = (
        "comfortably below the 30% cap"
        if float(findings.get("wants_pct", 0)) <= 30.0
        else "exceeding the 30% cap"
    )
    savings_status = (
        "exceeding the 20% minimum target"
        if float(findings.get("savings_pct", 0)) >= 20.0
        else "below the 20% minimum target"
    )

    lines = [
        (
            f"1. Needs & Top Driver: Your essential Needs absorb {needs_pct}% of income "
            f"({needs_status}), led by {top_cat} at Rs. {top_amt} ({top_pct}% of total expenses). "
            f"Keep next month's total spending capped near the Rs. {next_budget} forecast."
        ),
        (
            f"2. Wants Discipline: Discretionary Wants account for {wants_pct}% of income "
            f"({wants_status}), helping preserve surplus cash flow without squeezing essentials."
        ),
        (
            f"3. Savings Momentum: You achieved a {savings_pct}% savings rate with Rs. {net_savings} "
            f"in net savings ({savings_status}); consider automating surplus transfers right after "
            f"monthly income credits."
        ),
        (
            "Warning / Disclaimer: This AI-assisted breakdown uses historical cash flows for "
            "educational budgeting only and does not constitute certified financial advice."
        ),
    ]
    return "\n".join(lines)


def generate_advice(
    findings: Mapping[str, Any],
    next_budget: Mapping[str, int | float] | float | int | None = None,
    api_key: Optional[str] = None,
) -> dict[str, Any]:
    """Generate grounded financial advice, validating any optional external LLM output."""
    prompt = build_prompt(findings, next_budget)
    source = "offline_deterministic"
    hallucination_blocked = False
    blocked_numbers: list[str] = []
    text = ""

    if api_key and api_key.strip():
        try:
            from google import genai  # type: ignore

            client = genai.Client(api_key=api_key.strip())
            response = client.models.generate_content(
                model="gemini-2.5-flash",
                contents=prompt,
            )
            candidate = (response.text or "").strip()
            invalid_nums = find_hallucinated_numbers(candidate, prompt)
            if candidate and not invalid_nums:
                text = candidate
                source = "external_llm_verified"
            else:
                hallucination_blocked = True
                blocked_numbers = invalid_nums
        except Exception:
            # Fall back seamlessly to deterministic rule-based advisor
            source = "offline_deterministic"

    if not text:
        text = make_offline_llm(findings)

    verified = validate_advice(text, prompt)
    raw_lines = [line.strip() for line in text.splitlines() if line.strip()]
    advice_points = [line for line in raw_lines if re.match(r"^[123]\.", line)]
    disclaimer = next(
        (
            line
            for line in raw_lines
            if "disclaimer" in line.lower() or "warning" in line.lower()
        ),
        raw_lines[-1] if raw_lines else "",
    )

    return {
        "prompt": prompt,
        "advice_text": text,
        "advice_points": advice_points,
        "disclaimer": disclaimer,
        "verified": verified,
        "source": source,
        "hallucination_blocked": hallucination_blocked,
        "blocked_numbers": blocked_numbers,
    }
