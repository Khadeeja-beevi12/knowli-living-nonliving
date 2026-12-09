# Knowli Hero & Shero – Living vs Non-Living AI (Class 3)

Student opens the QR code → colourful app → learns what living / non-living things are
→ types a name (e.g. *Elephant*, *Stone*) → the AI answers.
The same server also exposes a **REST API** for the backend developer.

```
knowli_living_nonliving/
├── data/living_nonliving_dataset.csv   1000 rows (500 Living / 500 Non-living)
├── assets/heroes.jpeg                  Knowli Hero & Knowli Shero picture
├── assets/examples/                    (optional) real photos: elephant.jpg, stone.png ...
├── knowli/                             config.py  ml.py  images.py  ui.py
├── train.py                            train + test + all metrics + save model
├── server.py                           web app (/app) + REST API (/api/...) + docs (/docs)
├── make_qr.py                          creates the QR code image
├── tests/                              pytest tests
├── models/   reports/                  created by train.py
├── requirements.txt  requirements-dev.txt  Dockerfile
└── .vscode/launch.json                 F5 = train / run server
```

## 1. One-time setup in VS Code

1. Install **Python 3.10 – 3.12** (python.org) and **VS Code** + the **Python** extension.
2. VS Code → **File ▸ Open Folder…** → choose `knowli_living_nonliving`.
3. Open the terminal: **Terminal ▸ New Terminal**.
4. Create and activate a virtual environment:

   Windows (PowerShell)
   ```
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   ```
   (if blocked: `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned`, then try again)

   Mac / Linux
   ```
   python3 -m venv .venv
   source .venv/bin/activate
   ```
5. In VS Code press **Ctrl+Shift+P ▸ Python: Select Interpreter ▸ .venv**.
6. Install the libraries:
   ```
   pip install -r requirements-dev.txt
   ```
   `sentence-transformers` is large (1–2 GB). If you cannot install it, delete that line from
   `requirements.txt` and train with `python train.py --backend tfidf` (lower accuracy on new words).

## 2. Train and test the AI (accuracy, F1, confusion matrix …)

```
python train.py
```
Prints everything in the terminal and saves it in **reports/**:
`metrics_report.txt`, `metrics.json`, `test_predictions.csv`,
`metrics_name_model.png`, `metrics_clue_model.png` (confusion matrices + ROC curve).
The trained model is saved to `models/knowli_model.joblib`.

* **Model A (name AI)** is the one the app/API uses – its test numbers are the *real* accuracy.
* **Model B (clue AI)** scores ~100 % only because in the CSV every living row is all-1 and every non-living row all-0.

## 3. Run the app + API

```
python server.py
```
| What | Address |
|---|---|
| Student app | http://127.0.0.1:8000/app |
| API docs (try it in the browser) | http://127.0.0.1:8000/docs |
| Health check | http://127.0.0.1:8000/api/health |

In VS Code you can also press **F5** and pick *“2) Run server (app + API)”*.

Quick API test:
```
curl -X POST http://127.0.0.1:8000/api/predict -H "Content-Type: application/json" -d "{\"name\":\"Elephant\"}"
```
Run the tests: `pytest -q`

## 4. Get a public link (for the QR code and the backend developer)

`127.0.0.1` only works on your own computer. Pick one:

**A. Temporary public link (quick demo, 5 minutes) – ngrok**
1. Create a free account at ngrok.com and install ngrok, then `ngrok config add-authtoken <token>`.
2. Keep `python server.py` running; in a second terminal: `ngrok http 8000`
3. Copy the `https://xxxx.ngrok-free.app` address it prints.
   * API base URL = that address, app = that address + `/app`.
   * The link changes every time ngrok restarts, so it is **not** suitable for printing.

**B. Permanent link (use this for the printed manual) – deploy the Docker image**
Any host that runs Docker works (Render, Railway, Fly.io, AWS, Azure, a VPS …).
1. Push this folder to a GitHub repository.
2. On the host create a **Web Service from the Dockerfile** (it trains the model while building).
3. Give it at least 2 GB RAM if you keep `sentence-transformers`; for a small free plan use the light
   version: in `Dockerfile` replace `RUN python train.py` with `RUN python train.py --backend tfidf`
   and remove the `torch` / `sentence-transformers` lines.
4. Set environment variable `KNOWLI_API_KEY` (any secret text) so only your backend can call the API.
5. The host gives you an `https://…` address. That is your permanent base URL.

**QR code** (use the permanent address):
```
python make_qr.py https://YOUR-PUBLIC-URL/app
```
→ `reports/qr_code.png` – print it in the manual and test it with a phone.

## 5. HANDOVER NOTE FOR THE BACKEND DEVELOPER (fill in and send)

```
Base URL : https://YOUR-PUBLIC-URL
Docs     : https://YOUR-PUBLIC-URL/docs        (interactive Swagger)
OpenAPI  : https://YOUR-PUBLIC-URL/openapi.json (import into Postman)
Auth     : header  X-API-Key: <KNOWLI_API_KEY>   (only if the variable is set on the server)
```

### POST /api/predict
Request
```json
{ "name": "Elephant" }
```
Response 200
```json
{
  "name": "Elephant",
  "label": "Living",
  "is_living": true,
  "confidence": 1.0,
  "probability_living": 0.9731,
  "source": "dataset",
  "uncertain": false,
  "clues": { "grows": true, "needs_food": true, "needs_water": true, "breathes": true },
  "message": "Elephant is a living thing. Living things grow, eat, drink and breathe."
}
```
* `source`: `"dataset"` = word was in the training data, `"model"` = the AI is guessing a new word.
* `uncertain`: `true` when `source` is `"model"` and `confidence` < 0.65 → show “ask your teacher”.
* `clues` for new words are all `true` (Living) or all `false` (Non-living).

### GET /api/predict?name=Stone
Same response as above.

### POST /api/predict/batch
```json
{ "names": ["Dog", "Chair", "Tree"] }
```
→ `{ "count": 3, "results": [ <same object as /api/predict>, ... ] }` (1–100 names)

### GET /api/health
```json
{ "status": "ok", "backend": "embeddings", "rows": 1000, "test_accuracy": 0.0, "test_f1_living": 0.0,
  "cv_accuracy": 0.0, "trained_at": "2026-...", "ui_enabled": true }
```

### Errors
| Code | When |
|---|---|
| 401 | wrong / missing `X-API-Key` (only when a key is configured) |
| 400 | empty or longer than 100 characters (GET / batch) |
| 422 | invalid JSON body (missing `name`, empty list …) |

### Examples
```
curl -X POST https://YOUR-PUBLIC-URL/api/predict \
  -H "Content-Type: application/json" -H "X-API-Key: YOUR_KEY" \
  -d '{"name":"Mango tree"}'
```
```javascript
const r = await fetch("https://YOUR-PUBLIC-URL/api/predict", {
  method: "POST",
  headers: { "Content-Type": "application/json", "X-API-Key": "YOUR_KEY" },
  body: JSON.stringify({ name: "Mango tree" }),
});
const data = await r.json();   // data.label, data.confidence, data.clues ...
```
```python
import requests
r = requests.post("https://YOUR-PUBLIC-URL/api/predict",
                  json={"name": "Mango tree"}, headers={"X-API-Key": "YOUR_KEY"})
print(r.json())
```
CORS is open (`*`) by default; restrict it with `KNOWLI_CORS_ORIGINS=https://yourapp.com`.

## 6. Change things later
* **New words / more rows:** edit `data/living_nonliving_dataset.csv` (keep columns `object_name, grows, needs_food, needs_water, breathes, label`) → `python train.py` → restart the server.
* **Real photos instead of emoji:** put files such as `elephant.jpg`, `stone.png` in `assets/examples/`.
* **Different hero picture:** replace `assets/heroes.jpeg` (same pose layout) – face crops are set in `knowli/images.py`.
