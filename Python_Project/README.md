# AI-Based Financial Budget Planner (Problem Statement 18)

A production-grade, end-to-end personal finance analytics, ML forecasting, and explainable AI coaching web application built with **FastAPI**, **pandas**, **numpy**, **scikit-learn**, and a modern responsive **Tailwind CSS + Chart.js** Fintech dashboard.

## Project Structure

```text
.
├── app/
│   ├── __init__.py
│   ├── main.py                  # FastAPI server & REST API endpoints
│   ├── module1_preprocessing.py # Schema validation, cleaning, audit stats & 6-mo sample data
│   ├── module2_analysis.py      # Whole-word regex categorization & monthly/category analytics
│   ├── module3_forecast.py      # Naive, 3-Month Moving Avg, Linear Trend & rolling-origin backtest
│   ├── module4_advice.py        # 50/30/20 rule, structured prompt & zero-hallucination validator
│   └── module5_report.py        # Full pipeline orchestration & standalone budget_report.html
├── static/
│   └── index.html               # Interactive Fintech Dashboard UI (Light/Dark mode)
├── tests/
│   ├── __init__.py
│   └── test_budget_planner.py   # 16 unit & integration tests
├── requirements.txt
└── README.md
```

## Quick Start

1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Run the 16-test verification suite:
   ```bash
   python -m unittest discover -s tests -v
   ```
3. Start the FastAPI server:
   ```bash
   uvicorn app.main:app --reload
   ```
4. Open `http://127.0.0.1:8000` in your browser.
