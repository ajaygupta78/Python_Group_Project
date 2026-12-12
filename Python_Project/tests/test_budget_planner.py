"""Complete 16-test unit and integration suite for AI-Based Financial Budget Planner."""

from __future__ import annotations

import io
import tempfile
import unittest
from pathlib import Path

import pandas as pd
from fastapi.testclient import TestClient

from app.main import app
from app.module1_preprocessing import REQUIRED, clean_transactions, load_transactions, make_sample_data
from app.module2_analysis import add_categories, categorize_transaction, category_share, monthly_summary
from app.module3_forecast import backtest, category_budget, f_linear, f_mavg, f_naive
from app.module4_advice import (
    NEEDS,
    build_prompt,
    compute_findings,
    generate_advice,
    make_offline_llm,
    validate_advice,
)
from app.module5_report import run_pipeline


class TestBudgetPlanner(unittest.TestCase):
    """All 16 specification tests covering Modules 1-5 and FastAPI endpoints."""

    def test_01_load_transactions_normalizes_and_validates(self) -> None:
        raw = pd.DataFrame(
            {
                " Date ": ["2026-01-01"],
                "DESCRIPTION": ["Salary"],
                "Type": ["Income"],
                " Amount ": [50000],
            }
        )
        loaded = load_transactions(raw)
        self.assertEqual(list(loaded.columns), REQUIRED)

        bad = pd.DataFrame({"date": ["2026-01-01"], "description": ["Rent"], "amount": [1000]})
        with self.assertRaises(ValueError):
            load_transactions(bad)

    def test_02_clean_transactions_removes_invalid_and_duplicates(self) -> None:
        raw = pd.DataFrame(
            [
                {"date": "2026-02-05", "description": "  Rent  ", "type": " EXPENSE ", "amount": -12000},
                {"date": "2026-02-05", "description": "rent", "type": "expense", "amount": -12000},
                {"date": "2026-01-01", "description": "Salary", "type": "income", "amount": 45000},
                {"date": "bad-date", "description": "Broken", "type": "expense", "amount": 500},
                {"date": "2026-01-03", "description": "Broken", "type": "expense", "amount": "oops"},
                {"date": "2026-01-04", "description": "Broken", "type": "transfer", "amount": 500},
            ]
        )
        cleaned, audit = clean_transactions(raw)
        self.assertEqual(audit["rows_in"], 6)
        self.assertEqual(audit["invalid_removed"], 3)
        self.assertEqual(audit["duplicates_removed"], 1)
        self.assertEqual(audit["rows_out"], 2)
        self.assertEqual(cleaned["amount"].tolist(), [45000.0, 12000.0])
        self.assertEqual(cleaned["month"].tolist(), ["2026-01", "2026-02"])

    def test_03_make_sample_data_exact_counts_and_totals(self) -> None:
        raw = make_sample_data()
        self.assertEqual(len(raw), 142)
        cleaned, audit = clean_transactions(raw)
        self.assertEqual(audit["rows_in"], 142)
        self.assertEqual(audit["invalid_removed"], 5)
        self.assertEqual(audit["duplicates_removed"], 5)
        self.assertEqual(audit["rows_out"], 132)

        categorized = add_categories(cleaned)
        total_income = categorized.loc[categorized["type"] == "income", "amount"].sum()
        total_expense = categorized.loc[categorized["type"] == "expense", "amount"].sum()
        housing = categorized.loc[categorized["category"] == "Housing", "amount"].sum()
        food = categorized.loc[categorized["category"] == "Food", "amount"].sum()

        self.assertEqual(total_income, 293225.0)
        self.assertEqual(total_expense, 171846.0)
        self.assertEqual(housing, 72000.0)
        self.assertEqual(food, 35537.0)

    def test_04_whole_word_regex_categorization(self) -> None:
        # "bus" substring inside "business" must NOT trigger Transport
        self.assertEqual(categorize_transaction("business lunch meeting", "expense"), "Food")
        self.assertEqual(categorize_transaction("business conference trip", "expense"), "Other")
        self.assertEqual(categorize_transaction("city bus pass", "expense"), "Transport")
        self.assertEqual(categorize_transaction("monthly apartment rent", "expense"), "Housing")
        self.assertEqual(categorize_transaction("electricity power bill", "expense"), "Utilities")
        self.assertEqual(categorize_transaction("online course tuition", "expense"), "Education")
        self.assertEqual(categorize_transaction("weekend cinema movie", "expense"), "Entertainment")
        self.assertEqual(categorize_transaction("pharmacy medicine refill", "expense"), "Health")
        self.assertEqual(categorize_transaction("monthly salary credit", "income"), "Income")

    def test_05_monthly_summary_calculations(self) -> None:
        raw = pd.DataFrame(
            [
                {"date": "2026-01-01", "description": "Salary", "type": "income", "amount": 1000},
                {"date": "2026-01-05", "description": "Rent", "type": "expense", "amount": 400},
                {"date": "2026-02-01", "description": "Salary", "type": "income", "amount": 1000},
                {"date": "2026-02-05", "description": "Rent", "type": "expense", "amount": 500},
            ]
        )
        cleaned, _ = clean_transactions(raw)
        summary = monthly_summary(cleaned)
        self.assertEqual(len(summary), 2)
        self.assertEqual(summary.loc[0, "savings"], 600.0)
        self.assertEqual(summary.loc[0, "savings_rate_pct"], 60.0)
        self.assertTrue(pd.isna(summary.loc[0, "expense_change_pct"]))
        self.assertEqual(summary.loc[1, "savings"], 500.0)
        self.assertEqual(summary.loc[1, "savings_rate_pct"], 50.0)
        self.assertEqual(summary.loc[1, "expense_change_pct"], 25.0)

    def test_06_category_share_descending_and_sum(self) -> None:
        cleaned, _ = clean_transactions(make_sample_data())
        shares = category_share(add_categories(cleaned))
        amounts = shares["amount"].tolist()
        self.assertEqual(amounts, sorted(amounts, reverse=True))
        self.assertAlmostEqual(shares["share_pct"].sum(), 100.0, places=1)
        self.assertEqual(shares.iloc[0]["category"], "Housing")

    def test_07_forecast_naive_mavg_linear(self) -> None:
        series = [100.0, 200.0, 300.0, 400.0]
        self.assertEqual(f_naive(series), 400.0)
        self.assertEqual(f_mavg(series, k=3), 300.0)
        self.assertAlmostEqual(f_linear(series), 500.0, places=4)

    def test_08_backtest_rolling_origin_mae_mape(self) -> None:
        cleaned, _ = clean_transactions(make_sample_data())
        summary = monthly_summary(add_categories(cleaned))
        bt = backtest(summary["expense"].tolist(), min_train=3)
        self.assertEqual(set(bt["model"]), {"Naive", "3-Month Moving Average", "Linear Trend"})
        best_models = bt.loc[bt["is_best"], "model"].tolist()
        self.assertEqual(best_models, ["3-Month Moving Average"])
        self.assertTrue((bt["mae"] > 0).all())
        self.assertTrue((bt["mape"] > 0).all())

    def test_09_category_budget_last_3_months_rounded_sorted(self) -> None:
        cleaned, _ = clean_transactions(make_sample_data())
        budget = category_budget(add_categories(cleaned), k=3)
        self.assertEqual(budget["Housing"], 12000)
        self.assertEqual(budget["Food"], 6026)
        values = list(budget.values())
        self.assertEqual(values, sorted(values, reverse=True))
        self.assertTrue(all(isinstance(v, int) for v in values))

    def test_10_compute_findings_50_30_20_and_top_category(self) -> None:
        self.assertEqual(NEEDS, ["Housing", "Food", "Utilities", "Transport", "Education", "Health"])
        cleaned, _ = clean_transactions(make_sample_data())
        categorized = add_categories(cleaned)
        summary = monthly_summary(categorized)
        cats = category_share(categorized)
        findings = compute_findings(categorized, summary, cats, next_month_budget=28682.0)

        self.assertEqual(findings["top_category"], "Housing")
        self.assertEqual(findings["top_category_amount"], 72000.0)
        self.assertAlmostEqual(findings["needs_pct"] + findings["wants_pct"] + findings["savings_pct"], 100.0, delta=0.05)

    def test_11_build_prompt_contains_all_six_sections(self) -> None:
        cleaned, _ = clean_transactions(make_sample_data())
        categorized = add_categories(cleaned)
        findings = compute_findings(categorized, next_month_budget=28682.0)
        budget = category_budget(categorized, k=3)
        prompt = build_prompt(findings, budget)

        for section in ["ROLE:", "DATA:", "GUIDELINE:", "RULES:", "STRUCTURE:", "EXAMPLE:"]:
            self.assertIn(section, prompt)
        self.assertIn("293225", prompt)
        self.assertIn("171846", prompt)

    def test_12_validate_advice_accepts_grounded_and_rejects_hallucination(self) -> None:
        cleaned, _ = clean_transactions(make_sample_data())
        categorized = add_categories(cleaned)
        findings = compute_findings(categorized, next_month_budget=28682.0)
        budget = category_budget(categorized, k=3)
        prompt = build_prompt(findings, budget)

        grounded = make_offline_llm(findings)
        self.assertTrue(validate_advice(grounded, prompt))
        self.assertFalse(validate_advice("1. Save Rs. 999999 next month for a 77.7% return.", prompt))
        self.assertFalse(validate_advice("   ", prompt))

    def test_13_generate_advice_offline_fallback_structure(self) -> None:
        cleaned, _ = clean_transactions(make_sample_data())
        categorized = add_categories(cleaned)
        findings = compute_findings(categorized, next_month_budget=28682.0)
        budget = category_budget(categorized, k=3)
        advice = generate_advice(findings, budget, api_key=None)

        self.assertTrue(advice["verified"])
        self.assertEqual(len(advice["advice_points"]), 3)
        self.assertTrue(bool(advice["disclaimer"]))
        self.assertEqual(advice["source"], "offline_deterministic")

    def test_14_run_pipeline_orchestrates_and_writes_html_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            report_file = Path(tmpdir) / "budget_report.html"
            result = run_pipeline(output_html_path=report_file)
            self.assertTrue(report_file.exists())
            html_text = report_file.read_text(encoding="utf-8")
            for heading in [
                "Overview",
                "Monthly summary",
                "Expenses by category",
                "Next-month budget",
                "Advice",
            ]:
                self.assertIn(heading, html_text)
            self.assertEqual(result["audit"]["rows_out"], 132)

    def test_15_fastapi_sample_upload_and_report_endpoints(self) -> None:
        client = TestClient(app)

        home_resp = client.get("/")
        self.assertEqual(home_resp.status_code, 200)
        self.assertIn("AI-Based Financial Budget Planner", home_resp.text)

        sample_resp = client.get("/api/sample")
        self.assertEqual(sample_resp.status_code, 200)
        sample_json = sample_resp.json()
        self.assertEqual(sample_json["findings"]["total_income"], 293225.0)
        self.assertEqual(sample_json["findings"]["total_expense"], 171846.0)

        csv_bytes = (
            "date,description,type,amount\n"
            "2026-01-01,Monthly Salary,income,50000\n"
            "2026-01-02,Apartment Rent,expense,15000\n"
            "2026-02-01,Monthly Salary,income,50000\n"
            "2026-02-05,Grocery Supermarket,expense,6000\n"
            "2026-03-01,Monthly Salary,income,50000\n"
            "2026-03-05,Metro Card,expense,1500\n"
        ).encode("utf-8")
        upload_resp = client.post(
            "/api/upload",
            files={"file": ("custom.csv", io.BytesIO(csv_bytes), "text/csv")},
        )
        self.assertEqual(upload_resp.status_code, 200)
        self.assertEqual(upload_resp.json()["audit"]["rows_out"], 6)

        bad_csv = b"wrong_col1,wrong_col2\n1,2\n"
        bad_resp = client.post(
            "/api/upload",
            files={"file": ("bad.csv", io.BytesIO(bad_csv), "text/csv")},
        )
        self.assertEqual(bad_resp.status_code, 400)

        report_resp = client.get("/api/report")
        self.assertEqual(report_resp.status_code, 200)
        self.assertIn("budget_report.html", report_resp.headers.get("content-disposition", ""))

    def test_16_fastapi_hallucination_guard_endpoint(self) -> None:
        client = TestClient(app)
        sample_resp = client.get("/api/sample")
        prompt = sample_resp.json()["advice"]["prompt"]
        grounded_text = sample_resp.json()["advice"]["advice_text"]

        fail_resp = client.post(
            "/api/test-hallucination",
            json={"text": "You wasted Rs. 88888 on dining.", "prompt": prompt},
        )
        self.assertEqual(fail_resp.status_code, 200)
        fail_data = fail_resp.json()
        self.assertFalse(fail_data["valid"])
        self.assertIn("88888", fail_data["hallucinated_numbers"])
        self.assertTrue(bool(fail_data["fallback_advice"]))

        pass_resp = client.post(
            "/api/test-hallucination",
            json={"text": grounded_text, "prompt": prompt},
        )
        self.assertEqual(pass_resp.status_code, 200)
        self.assertTrue(pass_resp.json()["valid"])


if __name__ == "__main__":
    unittest.main()
