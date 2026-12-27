# Screenshot Checklist

No screenshots are included in this repository yet. The application UI is implemented, but final screenshots must be captured from the running app rather than generated as mockups or placeholders.

## Required Screenshots

| # | Suggested File | Page / State | What It Should Show |
|---:|---|---|---|
| 1 | `01-overview.png` | `/` | Overview page with project summary, dataset summary, model ranking, and workflow |
| 2 | `02-recognition-result.png` | `/recognition-studio` | Successful prediction of a known traffic sign, including selected model, class, confidence, top-3 probabilities, and OOD `PASSED` |
| 3 | `03-unknown-ood.png` | `/recognition-studio` | Rejected unknown input, including `UNKNOWN` status and OOD `REJECTED` (or ImageNet pre-filter rejection with `model_executed=false`) |
| 4 | `04-model-analytics.png` | `/model-analytics` | Evaluation table, training curves, and at least one confusion matrix |
| 5 | `05-dataset-explorer.png` | `/dataset-explorer` | Dataset totals, split distribution, and per-class counts |
| 6 | `06-api-docs.png` | `http://127.0.0.1:8000/docs` | FastAPI Swagger UI showing `/api/predict`, `/api/models`, `/api/health`, and `/api/dataset` |

## Capture Workflow

1. Start the backend from `notebooks/backend`:
   ```powershell
   .\.venv\Scripts\Activate.ps1
   uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
   ```
2. Start the frontend from `notebooks/frontend`:
   ```powershell
   npm run dev
   ```
3. Open `http://localhost:3000` and verify the backend status indicator is online.
4. Capture each page at a consistent desktop viewport (recommended `1440 × 900`) with the browser UI and unrelated desktop content excluded.
5. For the unknown/OOD screenshot, use an image from `external_test/unknown/`; for a known prediction, use an image from `external_test/known/` or a GTSRB test image.
6. Save files in this directory using the suggested filenames above.
7. Update the screenshot table in the root `README.md` so the images are actually displayed.

## Quality Rules

- No fake, edited, or placeholder screenshots.
- Do not show local secrets, environment files, terminal history, or personal paths.
- Keep all values consistent with the actual model results (`99.90%`, `99.80%`, `97.29%`, `97.39%`).
- Prefer PNG; compress large images before committing.
- If a screenshot cannot be captured, leave the table status as `Not included` and do not add an empty or broken image reference.
