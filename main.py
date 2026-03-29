from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import StreamingResponse
from openai import OpenAI
import pandas as pd
import io
import json
from analyst import analyse
from dotenv import load_dotenv
import os
load_dotenv()

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"]
)

client = OpenAI()

from fastapi.responses import HTMLResponse
import os

@app.get("/")
async def serve_frontend():
    with open(os.path.join(os.path.dirname(__file__), "index.html")) as f:
        return HTMLResponse(f.read())

@app.post("/analyse")
async def analyse_csv(
    file: UploadFile = File(...),
    target_col: str = Form(default=None)
):
    contents = await file.read()
    df = pd.read_csv(io.BytesIO(contents))
    summary, plots = analyse(df, target_col=target_col)

    correlation_plot = next(
        (p for p in plots if p["type"] == "correlation"), None
    )
    hypothesis_plot = next(
        (p for p in plots if p["type"] == "hypothesis"), None
    )
    vif_plot = next(
        (p for p in plots if p["type"] == "vif"), None
    )

    return {
        "summary": summary,
        "plots": plots,
        "has_correlation": correlation_plot is not None
    }


@app.post("/narrative")
async def generate_narrative(request: dict):
    summary = request.get("summary", {})
    correlation_image = request.get("correlation_image", None)
    hypothesis_image = request.get("hypothesis_image", None)

    def stream():
        messages = [
            {
                "role": "system",
                "content": """You are a senior data analyst writing an executive summary report.
Your tone is clear, confident and concise — like a real analyst presenting findings to stakeholders.
Structure your response exactly like this:

## Dataset Overview
Brief description of what the data contains and its shape.

## Key Findings
The 3-5 most important insights from the data. Be specific — use actual numbers.

## Relationships & Correlations
What variables are most strongly related and what does that mean?

## Data Quality Issues
Missing values, outliers, skewness, multicollinearity — flag what needs attention.

## Recommendations
What should someone do next with this data? Feature engineering? Clean certain columns? 
What would make a good target variable for a model?

Be direct. No filler sentences. Use the statistics provided."""
            },
            {
                "role": "user",
                "content": []
            }
        ]

        text_content = f"""Here is the data profile. Write an analyst report based on this.

DATASET STATS:
- Rows: {summary.get('rows')}
- Columns: {summary.get('columns')}
- Missing values: {summary.get('missing_total')}
- Duplicate rows: {summary.get('duplicate_rows')}
- Numeric columns: {', '.join(summary.get('numeric_columns', []))}
- Categorical columns: {', '.join(summary.get('categorical_columns', []))}

COLUMN PROFILES:
{json.dumps(summary.get('column_profiles', []), indent=2)}

TOP SIGNIFICANT RELATIONSHIPS:
{json.dumps(summary.get('top_features', []), indent=2)}

MULTICOLLINEARITY (VIF):
{json.dumps(summary.get('vif', []), indent=2)}

TARGET MODE: {summary.get('target_mode', 'no target')}
"""
        messages[1]["content"].append({
            "type": "text",
            "text": text_content
        })

        if correlation_image:
            messages[1]["content"].append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{correlation_image}"
                }
            })

        if hypothesis_image:
            messages[1]["content"].append({
                "type": "image_url",
                "image_url": {
                    "url": f"data:image/png;base64,{hypothesis_image}"
                }
            })

        response = client.chat.completions.create(
            model="gpt-4o",
            messages=messages,
            max_tokens=1500,
            stream=True
        )

        for chunk in response:
            delta = chunk.choices[0].delta
            if delta.content:
                yield delta.content

    return StreamingResponse(stream(), media_type="text/plain")

# app.mount("/", StaticFiles(directory=".", html=True), name="static")