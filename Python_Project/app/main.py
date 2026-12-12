"""FastAPI web server for the AI-Based Financial Budget Planner."""

from __future__ import annotations

import io
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from app.module4_advice import extract_numbers, find_hallucinated_numbers, validate_advice
from app.module5_report import run_pipeline

BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"

app = FastAPI(
    title="AI-Based Financial Budget Planner",
    description="Problem Statement 18: Cash-flow analytics, ML forecasting, and zero-hallucination AI coaching.",
    version="1.0.0",
)

if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

_LATEST_STATE: dict[str, Any] = {}


def _public_payload(result: dict[str, Any]) -> dict[str, Any]:
    """Strip heavy HTML blob from JSON API payload while preserving all analytics."""
    return {
        "audit": result["audit"],
        "findings": result["findings"],
        "monthly_summary": result["monthly_summary"],
        "category_share": result["category_share"],
        "category_budget": result["category_budget"],
        "category_budget_total": result["category_budget_total"],
        "forecast_next_month": result["forecast_next_month"],
        "backtest": result["backtest"],
        "advice": result["advice"],
        "transactions": result["transactions"],
    }


class SampleRequest(BaseModel):
    api_key: Optional[str] = None


class HallucinationTestRequest(BaseModel):
    text: str
    prompt: Optional[str] = None


@app.get("/api/health")
def health() -> dict[str, str]:
    """Health check endpoint."""
    return {"status": "ok"}


@app.get("/", response_class=FileResponse)
def index() -> FileResponse:
    """Serve the main single-page Fintech dashboard."""
    index_path = STATIC_DIR / "index.html"
    if not index_path.exists():
        raise HTTPException(status_code=404, detail="Frontend static/index.html not found.")
    return FileResponse(str(index_path))


@app.get("/api/sample")
def get_sample_data() -> dict[str, Any]:
    """Run the full pipeline on the 6-month synthetic dataset."""
    result = run_pipeline(output_html_path=BASE_DIR / "budget_report.html")
    _LATEST_STATE.clear()
    _LATEST_STATE.update(result)
    return _public_payload(result)


@app.post("/api/sample")
def post_sample_data(payload: SampleRequest) -> dict[str, Any]:
    """Run the full pipeline on the sample dataset with optional LLM API key."""
    result = run_pipeline(
        api_key=payload.api_key,
        output_html_path=BASE_DIR / "budget_report.html",
    )
    _LATEST_STATE.clear()
    _LATEST_STATE.update(result)
    return _public_payload(result)


@app.post("/api/upload")
async def upload_csv(
    file: UploadFile = File(...),
    api_key: Optional[str] = Form(default=None),
) -> dict[str, Any]:
    """Upload a transaction CSV and execute Modules 1-5."""
    if not file.filename or not file.filename.lower().endswith(".csv"):
        raise HTTPException(status_code=400, detail="Please upload a valid .csv file.")

    raw_bytes = await file.read()
    if not raw_bytes:
        raise HTTPException(status_code=400, detail="Uploaded CSV file is empty.")

    try:
        result = run_pipeline(
            df_or_path=io.BytesIO(raw_bytes),
            api_key=api_key,
            output_html_path=BASE_DIR / "budget_report.html",
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Failed to parse CSV file: {exc}",
        ) from exc

    if result["audit"]["rows_out"] == 0:
        raise HTTPException(
            status_code=400,
            detail="No valid income or expense transactions remained after cleaning.",
        )

    _LATEST_STATE.clear()
    _LATEST_STATE.update(result)
    return _public_payload(result)


@app.post("/api/test-hallucination")
def test_hallucination(payload: HallucinationTestRequest) -> dict[str, Any]:
    """Validate candidate AI text against the active grounded prompt."""
    if not _LATEST_STATE:
        _LATEST_STATE.update(run_pipeline(output_html_path=BASE_DIR / "budget_report.html"))

    prompt = payload.prompt or _LATEST_STATE["advice"]["prompt"]
    extracted = extract_numbers(payload.text)
    invalid = find_hallucinated_numbers(payload.text, prompt)
    is_valid = validate_advice(payload.text, prompt)
    fallback_text = _LATEST_STATE["advice"]["advice_text"]

    if is_valid:
        message = "Validation PASSED: Every number in the candidate text is grounded in the DATA/GUIDELINE prompt."
    else:
        message = (
            f"Validation REJECTED (Hallucination Blocked): Found ungrounded number(s) "
            f"{', '.join(invalid)} not present in the prompt. Falling back to verified deterministic coach."
        )

    return {
        "valid": is_valid,
        "extracted_numbers": extracted,
        "hallucinated_numbers": invalid,
        "fallback_advice": fallback_text if not is_valid else None,
        "message": message,
    }


@app.get("/api/report")
def download_report() -> Response:
    """Download standalone budget_report.html for the active dataset."""
    if not _LATEST_STATE:
        _LATEST_STATE.update(run_pipeline(output_html_path=BASE_DIR / "budget_report.html"))

    html_content = _LATEST_STATE.get("report_html", "")
    if not html_content:
        raise HTTPException(status_code=500, detail="Report HTML could not be generated.")

    return HTMLResponse(
        content=html_content,
        headers={"Content-Disposition": 'attachment; filename="budget_report.html"'},
    )
