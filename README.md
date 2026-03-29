# Data Storyteller

An AI-powered data analysis tool that turns any CSV file into a professional analyst report — complete with statistical analysis, auto-generated charts, and a streamed narrative written by GPT-4o.

**Live demo:** `https://data-story-teller-ps3i8u18m-venkats-projects-b0cb4689.vercel.app/`

---

## What it does

Upload any CSV and get back:

- **Automated EDA** — distributions, skewness, outliers, missing values, duplicates for every column
- **Correlation analysis** — Pearson for numeric pairs, Chi-square for categorical pairs, ANOVA for numeric vs categorical
- **Hypothesis testing** — all pairwise relationships ranked by p-value, with significance labels
- **Multicollinearity detection** — VIF scores for every numeric column, flagged by severity
- **Auto-generated charts** — histograms, box plots, bar charts, correlation heatmap, hypothesis plot, VIF plot
- **AI narrative** — GPT-4o reads the stats and the correlation heatmap, then streams a structured analyst report in real time

---

## Demo

Upload the included `sleep_health_demo.csv` to see a full analysis of 100,000 records across 32 sleep, lifestyle, and demographic variables.

---

## Tech stack

| Layer | Technology |
|---|---|
| Backend | FastAPI (Python) |
| Data analysis | Pandas, NumPy, SciPy, Statsmodels |
| Visualisation | Matplotlib |
| AI narrative | OpenAI GPT-4o (multimodal — reads charts) |
| Frontend | Vanilla HTML/CSS/JS + Marked.js |
| Deployment | Vercel |

---

## Architecture

The project is split into two Python files with a clear separation of concerns:

**`analyst.py`** — pure data science logic, no web framework
- Accepts a pandas DataFrame
- Runs full EDA, correlation tests, hypothesis tests, VIF
- Generates all plots as in-memory base64 images (no disk I/O)
- Returns a structured summary dict + list of plot objects

**`main.py`** — FastAPI web layer
- `POST /analyse` — receives CSV upload, calls `analyst.py`, returns summary + plots
- `POST /narrative` — receives summary + chart images, streams GPT-4o response
- `GET /` — serves the frontend

```
CSV upload
    ↓
FastAPI (main.py)
    ↓
analyst.py
    ├── pandas EDA → column profiles
    ├── Pearson / Chi-square / ANOVA → relationships
    ├── Hypothesis testing → p-value ranking
    ├── VIF → multicollinearity scores
    └── Matplotlib → base64 plots (in memory)
    ↓
GPT-4o (stats JSON + correlation heatmap image)
    ↓
Streamed narrative → frontend
```

---

## Statistical methods

### Correlation
- **Pearson** — linear correlation between two numeric columns, with p-value
- **Chi-square** — association between two categorical columns via contingency table
- **ANOVA** — whether a numeric column's mean differs significantly across categories (top 10 categories used when cardinality is high)

### Hypothesis testing
All pairwise relationships are tested and ranked by p-value. Significance thresholds:

| p-value | Label |
|---|---|
| < 0.001 | Highly significant |
| < 0.01 | Very significant |
| < 0.05 | Significant |
| ≥ 0.05 | Not significant |

If a target column is selected, features are ranked by their p-value against that target. Otherwise, top 10 most significant pairwise relationships are shown.

### Multicollinearity
Variance Inflation Factor (VIF) is computed for all numeric columns:

| VIF | Interpretation |
|---|---|
| < 5 | No multicollinearity |
| 5–10 | Moderate multicollinearity |
| > 10 | Serious multicollinearity |

High VIF columns should not be used together in linear regression models.

---

## Running locally

**1. Clone the repo and create a virtual environment:**

```bash
git clone https://github.com/your-username/datastory
cd datastory
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

**2. Install dependencies:**

```bash
pip install -r requirements.txt
```

**3. Set your OpenAI API key:**

```bash
# Windows
set OPENAI_API_KEY=sk-proj-...

# Mac/Linux
export OPENAI_API_KEY=sk-proj-...
```

**4. Run the server:**

```bash
uvicorn main:app --reload
```

**5. Open your browser:**

```
http://127.0.0.1:8000
```

---

## Deploying to Vercel

**1. Install Vercel CLI:**

```bash
npm install -g vercel
```

**2. Add your OpenAI key:**

```bash
vercel env add OPENAI_API_KEY
```

**3. Deploy:**

```bash
vercel --prod
```

---

## Project structure

```
datastory/
├── main.py           # FastAPI app — routes and streaming
├── analyst.py        # Data science logic — EDA, stats, plots
├── index.html        # Frontend — single page app
├── requirements.txt  # Python dependencies
├── vercel.json       # Vercel deployment config
└── README.md
```

---

## Key design decisions

**Why separate `analyst.py` from `main.py`?**
Keeps the data science logic fully independent of the web framework. You can import and test `analyst.py` in a Jupyter notebook without running a server. It also makes the code easier to read and extend.

**Why in-memory plots instead of saving to disk?**
Serverless environments like Vercel don't have persistent disk storage. Encoding plots as base64 strings means they can be returned over HTTP and displayed in the browser with no file management needed.

**Why send the correlation heatmap to GPT-4o instead of all plots?**
Cost and request size. The heatmap is the one chart where visual reasoning genuinely adds value — GPT-4o can see color patterns and cluster structure that text numbers don't convey. Distribution plots are already fully described by the skewness, outlier count, and mean/median stats in the JSON.

**Why stream the narrative?**
Analysis of a large CSV can take 3-5 seconds. Streaming means the user sees output immediately rather than staring at a blank screen. It also makes the AI feel more like a thinking analyst than an API call.

---

## Limitations & future work

- Vercel's 4.5MB request limit means very large CSVs may fail — a future version would process files server-side and return only the summary
- The narrative is generated once — Phase 3 will add a chat interface so users can ask follow-up questions about their data
- Reports are not saved — Phase 4 will add Supabase persistence so users can revisit past analyses
- Currently supports CSV only — future support for Excel and JSON

---

## Skills demonstrated

- REST API design with FastAPI
- Statistical analysis — Pearson, Chi-square, ANOVA, VIF
- Data visualisation with Matplotlib
- Multimodal AI integration (text + image input to GPT-4o)
- Server-sent events for real-time streaming
- Serverless deployment on Vercel
- Clean separation of concerns across a multi-file Python project
