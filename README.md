# TruthLens

TruthLens classifies a headline or article with the existing `fake_news_model.joblib` in the project root.

The artifact contains a fitted scikit-learn 1.6.1 pipeline with a `TfidfVectorizer` (unigrams and bigrams, up to 50,000 features) and a `LinearSVC`. It accepts raw strings and returns the literal classes `FAKE` and `REAL`. The API passes text to the fitted pipeline and returns `null` for confidence because the classifier has no probability output.

## Run the backend

Use Python 3.11–3.13. In PowerShell from the project root:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

The backend loads the model once per worker at startup. Visit http://127.0.0.1:8000/api/health to check readiness or http://127.0.0.1:8000/docs to try the API. The optional `TRUTHLENS_ORIGINS` environment variable accepts comma-separated frontend origins.

## Run the frontend

Use Node.js 22 or 24. Open a second terminal at the project root:

```powershell
npm.cmd install
npm.cmd run dev -- --strictPort
```

Open http://localhost:5173. The frontend defaults to the local backend. For a different URL, copy `.env.example` to `.env`, set `VITE_API_URL`, and restart Vite. Add the frontend origin to `TRUTHLENS_ORIGINS` if it differs from the defaults. Use `npm.cmd run build` to type-check and produce the frontend bundle in `dist`.

## Make a prediction

```powershell
Invoke-RestMethod -Uri http://127.0.0.1:8000/api/predict -Method Post -ContentType 'application/json' -Body '{"text":"The city council approved its annual budget on Tuesday."}'
```

The endpoint returns the model's classification, confidence (`null`), and algorithm name. TruthLens provides automated classifications and should not be treated as the sole source of truth.

## Reliability

See [model audit and training guide](MODEL_AUDIT.md) for diagnostics, uncertainty warnings and offline evaluation.

Production uses the original model. On 716 external 2025 claims it identified only 32 of 125 supported claims. Check evidence independently. See MODEL_AUDIT.md and benchmark.json for the separate article and claim results.
