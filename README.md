# AGRIWISE AI

AGRIWISE AI is a local academic prototype that combines:

- **Crop disease detection** — MobileNetV2 fine-tuned on PlantVillage + Paddy Doctor  
- **Soil analysis** — rule-based with disclaimers  
- **Crop recommendations** — trained Random Forest (falls back to rule-based demo when model absent)  
- **Weather advisory** — real-time Open-Meteo data (no API key required)  
- **Four-agent Agentic AI assistant** — central Python orchestrator coordinating Disease, Soil, Crop, and IBM watsonx.ai Granite Farming Advisor agents  
- **Legacy chat assistant** — `/api/assistant/chat` with tool calling and lexical-RAG fallback  
- **PDF reports** — disease and soil reports, downloadable from history  
- **Notifications** — in-app after every significant action  

> **Academic prototype disclaimer.**  Disease detection, soil analysis, and crop recommendations are preliminary. All outputs include disclaimers and must be verified by an accredited local agricultural expert before any field decision.

---

## Quick start (Windows PowerShell)

### 1. Create and activate the virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 2. Backend

```powershell
cd backend
python -m pip install -r requirements.txt
Copy-Item .env.example .env   # then edit .env — set AGRIWISE_JWT_SECRET at minimum
python -m app.migrations
python -m uvicorn app.main:app --reload --host 127.0.0.1 --port 8000
```

API docs (Swagger UI): <http://127.0.0.1:8000/docs>  
Health check: <http://127.0.0.1:8000/api/health>

### Database migrations

Alembic migrations manage the application schema. Run `python -m app.migrations`
from the `backend` directory before starting the API. An empty database is
created from the migration history. A matching existing database is adopted;
the known legacy `users.token_version` column is normalized, with any NULL
values set to `0`. Other schema mismatches stop migration without changing that
database. Back up the database before applying schema changes.

Set `AGRIWISE_DATABASE_URL` to override the default SQLite database URL. The
default is `backend/agriwise.db`, regardless of the current working directory.

### 3. Frontend

In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

UI: <http://localhost:5173>

---

## Environment variables

All variables are read from `backend/.env` (local dev) or from the host environment (Docker / production).  
Full annotated template: [`.env.example`](.env.example) / [`backend/.env.example`](backend/.env.example).

| Variable | Required | Default | Description |
|---|---|---|---|
| `AGRIWISE_JWT_SECRET` | **Yes** | *(weak placeholder)* | Long random secret for JWT signing. Generate with `python -c "import secrets; print(secrets.token_hex(32))"`. Must be strong in production. |
| `AGRIWISE_ENV` | No | `production` when unset | `development` or `production`. Production adds HSTS, requires a 32-character JWT secret, and never returns reset tokens in API responses. The checked-in `.env.example` explicitly selects development for local use. |
| `AGRIWISE_CORS_ORIGINS` | No | `http://localhost:5173,http://127.0.0.1:5173` | Comma-separated list of allowed frontend origins. In production restrict to your actual domain. |
| `AGRIWISE_LLM_BASE_URL` | No | *(blank → fallback)* | Base URL for IBM watsonx.ai (`https://<region>.ml.cloud.ibm.com/ml/v1`) or an OpenAI-compatible endpoint. See [Multi-agent architecture & IBM watsonx.ai](#multi-agent-architecture--ibm-watsonxai). |
| `AGRIWISE_LLM_API_KEY` | No | *(blank → fallback)* | IBM Cloud IAM API key (for watsonx.ai) or OpenAI-compatible API key. Never commit this. |
| `AGRIWISE_LLM_MODEL` | No | *(blank → fallback)* | Model ID, e.g. `ibm/granite-4-h-small` or `gpt-4o-mini`. |
| `AGRIWISE_LLM_PROJECT_ID` | For watsonx | *(blank)* | IBM watsonx.ai project ID associated with a Watson Machine Learning (WML) service instance. |
| `AGRIWISE_WATSONX_VERSION` | No | `2024-05-31` | Optional IBM watsonx.ai `/ml/v1/text/chat` API version query parameter. |
| `AGRIWISE_SMTP_HOST` | No | *(blank → email disabled)* | SMTP host for password-reset emails. Leave blank in dev (the token is returned in the API response). |
| `AGRIWISE_SMTP_PORT` | No | `587` | SMTP port (STARTTLS). |
| `AGRIWISE_SMTP_USER` | No | *(blank)* | SMTP authentication username. |
| `AGRIWISE_SMTP_PASSWORD` | No | *(blank)* | SMTP authentication password. Never commit this. |
| `AGRIWISE_SMTP_FROM` | No | *(falls back to SMTP_USER)* | From address used in password-reset emails. |
| `AGRIWISE_PASSWORD_RESET_URL` | No | `http://localhost:5173/forgot-password` | Base URL prepended to the password-reset token in email bodies. Set to your production frontend URL. |

---

## Multi-agent architecture & IBM watsonx.ai

AGRIWISE AI includes a four-agent Agentic AI system (`POST /api/assistant/agentic`) powered by a central Python orchestrator (`backend/app/agents/orchestrator.py`) and an IBM watsonx.ai Granite client (`backend/app/llm/watsonx.py`).

### Agent responsibilities

1. **Disease Agent (`backend/app/agents/disease_agent.py`)**  
   Reuses the MobileNetV2 inference pipeline (`backend/app/domain_services.py`) and `DISEASE_KNOWLEDGE`. Validates uploaded leaf images (JPEG/PNG/WebP ≤ 10 MB), surfaces `model_not_ready` if artifacts are absent, flags predictions below 60% confidence as uncertain, and can inspect the user's latest saved scan when no new image is uploaded. Never fabricates predictions.
2. **Soil Agent (`backend/app/agents/soil_agent.py`)**  
   Reuses `analyze_soil` and `analyze_partial_soil`. Evaluates available pH, N, P, K, and moisture values while explicitly labeling `user_submitted`, `saved_soil_history`, `mixed`, or `none`, and listing `missing_parameters` without inventing readings.
3. **Crop Agent (`backend/app/agents/crop_agent.py`)**  
   Reuses `recommend_crops` (trained Random Forest when `crop_recommendation.joblib` exists, or `rule_based_demo` when absent). Combines verified soil inputs with live Open-Meteo weather (`temperature`, `humidity`, `rainfall`) when available and returns `insufficient_data` if required inputs are missing.
4. **Farming Advisor Agent (`backend/app/agents/advisor_agent.py`)**  
   Uses IBM watsonx.ai Granite (`ibm/granite-4-h-small`) with retrieved agricultural knowledge (`DISEASE_KNOWLEDGE` + general best practices) to synthesize verified agent outputs into practical next steps, uncertainty disclosures, missing-information questions, and safety reminders. Falls back cleanly to a grounded local synthesis if the LLM provider is unconfigured or unavailable.

### Workflow diagram

```mermaid
flowchart TD
    U["Farmer Query + Optional Leaf Image / Soil / Location"] --> O["Central Orchestrator (IBM watsonx.ai or deterministic router)"]
    O -->|"Relevant & valid inputs"| P1["Stage 1 (Parallel): Disease Agent · Soil Agent · Open-Meteo Weather"]
    O -->|"Unrelated agents"| S["Marked Skipped with Reason"]
    P1 --> C["Stage 2 (Sequential): Crop Agent (Soil + Weather)"]
    P1 --> A["Stage 3: Farming Advisor Agent (IBM watsonx.ai Granite)"]
    C --> A
    A --> R["Unified Response: Guidance + Agent Trace + Limitations + Next Steps"]
```

### Execution guarantees

- **Selective routing**: Only relevant agents are invoked; unrelated agents are explicitly marked `skipped` in `agent_trace`.
- **Bounded execution**: Per-agent timeout (35 s) and step cap (`MAX_ORCHESTRATOR_STEPS = 4`) prevent infinite loops.
- **Validation**: All JSON payloads (`soil_data`, `crop_data`), routing plans, and agent outputs are validated with Pydantic schemas.

### IBM watsonx.ai setup

```dotenv
AGRIWISE_LLM_BASE_URL=https://<region>.ml.cloud.ibm.com/ml/v1
AGRIWISE_LLM_API_KEY=<IBM Cloud IAM API key>
AGRIWISE_LLM_MODEL=ibm/granite-4-h-small
AGRIWISE_LLM_PROJECT_ID=<watsonx project UUID>
```

Supported regions: `us-south`, `eu-de`, `eu-gb`, `jp-tok`, `au-syd`.

How authentication and inference work (`backend/app/llm/watsonx.py`):
1. The backend exchanges `AGRIWISE_LLM_API_KEY` at `https://iam.cloud.ibm.com/identity/token` for a short-lived IAM Bearer token and caches it in memory with automatic refresh before expiry (and single retry on HTTP 401).
2. Chat requests are sent to `{AGRIWISE_LLM_BASE_URL}/text/chat?version=2024-05-31` with `model_id` and `project_id`.
3. Ensure the configured `AGRIWISE_LLM_PROJECT_ID` is associated with a Watson Machine Learning (WML) service instance in IBM Cloud (Project → Manage → Services & integrations), otherwise watsonx.ai returns HTTP 403 and AGRIWISE AI falls back to `local_knowledge_fallback`.

> **Credential safety:** never hard-code or commit IAM API keys. Store them only in `backend/.env` (or deployment environment variables). Keys and Bearer tokens are never sent to the frontend or logged.

### Prompt guardrails & safety

The Farming Advisor prompt and response structure enforce:
- Treating ML outputs as preliminary predictions, not definitive diagnoses
- Never inventing soil readings, weather conditions, confidence scores, or pesticide dosages/chemical mixtures
- Asking for missing measurements rather than guessing
- Recommending local agricultural expert consultation for severe crop damage or chemical treatments

### Local fallback behaviour

When IBM watsonx.ai is unconfigured, unreachable, rate-limited, or misconfigured:
- Orchestrator routing falls back to `deterministic_fallback`
- Farming Advisor falls back to `local_knowledge_fallback` (grounded summary of verified agent results + lexical knowledge retrieval, English-only)
- The API response explicitly reports `"provider": "local_knowledge_fallback"` and `fallback_reason`

---

## Model training

Recommended datasets, licensing notes, and exact folder structure are in [`ml/datasets/README.md`](ml/datasets/README.md).  
Do **not** commit training datasets. The public Render demo needs the trained
model artifacts in `backend/models/` for disease and crop predictions. Include
them only if their licenses permit redistribution; otherwise, omit them and
the corresponding model-backed predictions will not be available in the
deployment.

### Disease model (MobileNetV2)

```powershell
python ml\preprocessing\prepare_plantvillage.py
python ml\preprocessing\prepare_paddy_doctor.py   # requires Paddy Doctor data in ml/datasets/paddy-raw
python ml\training\train_disease_model.py --data ml\datasets\disease --epochs 15
```

Output: `backend/models/crop_disease_mobilenet.h5`, `backend/models/class_names.json`, `backend/models/disease_model_metadata.json`

Until both `.h5` and `class_names.json` exist, `POST /api/disease/predict` returns `{ "status": "model_not_ready" }`.

**Preprocessing note:** the API uses the `preprocessing` value in `disease_model_metadata.json`. The checked-in model was evaluated with both supported modes; `mobilenet_v2` performed better, so its metadata now selects that mode. Legacy metadata without this field still defaults to 0–1 rescaling; verify the model's training pipeline before changing it.

**Current artifact validation:** on the existing curated 25-class validation split (6,578 images), `mobilenet_v2` preprocessing achieved 82.0% accuracy, 76.7% balanced accuracy and 0.768 macro F1. With 0–1 rescaling, the same model scored 69.3%, 59.4% and 0.597 respectively. Some rice classes remain difficult (recall: bacterial leaf blight 0.396; bacterial panicle blight 0.418). These are dataset results, not evidence of field accuracy. The Paddy Doctor split is image-level rather than leaf-grouped, and real field-image performance remains unvalidated.

The local guidance catalog now has a matching record for every class in the checked-in 25-label file, including rice dead heart (stem-borer damage). This adds explanatory context only; it does not improve the classifier's accuracy or validate diagnoses on field images.

### Crop recommendation model (Random Forest)

```powershell
python ml\training\train_crop_model.py --csv ml\datasets\crop_recommendation.csv
```

Output: `backend/models/crop_recommendation.joblib`

Without this file, the API returns `"model_status": "rule_based_demo"` — these suggestions are **not** ML predictions.

---

## Running tests

### Backend

```powershell
cd backend
python -m pytest tests -q
```

The backend test suite covers auth (register, login, logout, refresh, profile, password-change, password-reset and production reset-token behavior), production environment/JWT-secret guards, SQLite backup and restore verification, soil analysis, crop recommendation, disease API and all model-label knowledge mappings, idempotent knowledge seeding, weather advisory (mocked), notifications, PDF report generation, AI assistant fallback, admin endpoints, IBM watsonx.ai IAM exchange and error handling (`tests/test_watsonx.py`), all four agents (`tests/test_agents.py`), and orchestrator routing + `/api/assistant/agentic` E2E workflows (`tests/test_orchestrator.py`).

To optionally run the live IBM watsonx.ai integration test with configured `AGRIWISE_LLM_*` credentials:

```powershell
$env:RUN_IBM_WATSONX_LIVE_TEST="1"
python -m pytest tests/test_watsonx.py -q
```

Tests that require the trained disease model are covered by a monkeypatched `model_not_ready` path, so they pass in CI without GPU hardware.

### Frontend

```powershell
cd frontend
npm run lint     # oxlint — 0 warnings expected
npm run build    # TypeScript + Vite production build
```

---

## Docker

### Render (free demo deployment)

Render can host the frontend as a static site and the API as a Docker web
service. These steps require a GitHub repository connected to Render. A private
repository is supported; include the model files if you want disease and crop
model predictions. Do not upload `.env` files, SQLite databases, backups, or
training datasets.

The free API service has limited memory and an ephemeral filesystem. It can
sleep while idle, and its SQLite database, uploaded images, and reports can be
lost after a restart or redeploy. The disease model may also exceed the free
service's memory limit. Use this setup as a public demo, not for important or
long-term user data.

1. In Render, create a **Web Service** from the repository. Select the Docker
   runtime and the root `Dockerfile`; choose the Free plan. Set the health check
   path to `/api/health/ready`.
2. Set backend environment variables in the Render dashboard:
   - `AGRIWISE_ENV=production`
   - `AGRIWISE_JWT_SECRET` to a new random value of at least 32 characters
   - `AGRIWISE_CORS_ORIGINS` to the frontend's `https://<frontend-name>.onrender.com`
     URL after creating the static site
   - `AGRIWISE_PASSWORD_RESET_URL` to
     `https://<frontend-name>.onrender.com/forgot-password`
   - Optionally set `AGRIWISE_LLM_BASE_URL`, `AGRIWISE_LLM_API_KEY`,
     `AGRIWISE_LLM_MODEL`, and `AGRIWISE_LLM_PROJECT_ID` for watsonx.ai.
     Enter credentials only in Render's environment-variable settings.
3. Create a **Static Site** from the same repository. Set the root directory to
   `frontend`, build command to `npm ci && npm run build`, and publish directory
   to `dist`. Set the build environment variable
   `VITE_API_BASE_URL=https://<backend-name>.onrender.com/api`.
4. Add a static-site rewrite rule from `/*` to `/index.html` with status `200`
   so React routes work on refresh. Then replace the backend CORS and password
   reset URL placeholders with the static site's exact URL and redeploy.

### Development / demo

```powershell
# Copy and configure the .env template
Copy-Item .env.example .env   # edit .env — set AGRIWISE_JWT_SECRET

docker compose up --build
```

Backend: <http://localhost:8000>  Frontend: <http://localhost:5173>

The backend container applies pending migrations before starting the API. If an
existing database has an unrecognized schema, the backend exits rather than
trying to modify it automatically.

### Smoke test

Requires Docker Desktop (or equivalent). Start the Docker engine, then:

```powershell
.\smoke-test.ps1
```

The script builds both containers, waits for health checks, registers a temporary user, verifies the protected profile endpoint, and tears down containers.

### SQLite backup and restore

The backend uses SQLite by default. From the `backend` directory with the project environment active, create a consistent online backup while the API is running:

```powershell
python -m app.backup
```

Backups are written to `backend/backups`, which is persistent in Docker Compose and excluded from git and Docker build contexts. Verify a backup before restoring it:

```powershell
python -m app.backup --verify .\backups\agriwise-<timestamp>.sqlite3
```

For a running Docker deployment, create the backup inside the backend container with `docker compose exec backend python -m app.backup`.

To restore, stop the API (or run `docker compose down`), make a separate copy of the current database, then copy the verified backup to `backend/agriwise.db` and restart the API. Do not copy a backup over a live database. For protection against disk loss, copy verified backups to a separate drive or storage service. The backup command refuses non-SQLite database URLs; use the database vendor's backup tooling for other engines.

### Production deployment notes

For deployment, set `AGRIWISE_ENV=production`, provide a strong `AGRIWISE_JWT_SECRET` of at least 32 characters, and replace the example CORS origins and password-reset URL. If `AGRIWISE_ENV` is omitted, the container defaults to production and refuses to start without a sufficiently long secret.

| Concern | Recommendation |
|---|---|
| **JWT secret** | Set `AGRIWISE_JWT_SECRET` to a 32-byte+ random hex string |
| **Environment** | Set `AGRIWISE_ENV=production` to enable HSTS and enforce a strong secret |
| **CORS** | Set `AGRIWISE_CORS_ORIGINS` to your frontend domain only |
| **Database** | Mount `backend/agriwise.db` from a persistent volume; back it up regularly |
| **Uploads / reports** | Mount `backend/uploads` and `backend/reports` from persistent volumes; implement a retention policy for files older than N days |
| **HTTPS** | Terminate TLS at a reverse proxy (nginx, Caddy) in front of the backend container |
| **Rate limiting** | Add nginx or Traefik rate-limit rules; the in-process login rate limit (5 attempts / 15 min per IP+email) resets on restart |
| **Logging** | The backend emits structured output to stdout; redirect to a log aggregator |
| **Model versioning** | Store `disease_model_metadata.json` with each model artifact; validate preprocessing matches before deploying |

---

## Demo checklist

A step-by-step demo flow to verify all major features:

1. **Landing page** — open <http://localhost:5173>, verify the landing page loads and the Register / Login buttons work.
2. **Register** — create an account with name, email, and a password ≥ 8 characters.
3. **Login** — log in; verify you are redirected to the dashboard overview.
4. **Weather advisory** — enter a city name (e.g. `Bengaluru`) and fetch weather. Verify temperature, humidity, and advisory appear. Verify a notification is NOT created (weather does not currently create one — by design).
5. **Soil analysis** — enter pH 6.5, N 45, P 35, K 40, moisture 55, Tomato. Verify the condition, indicators, and disclaimer appear. Download PDF; verify it opens.
6. **Crop recommendation** — enter N 50, P 40, K 35, temp 28, humidity 65, pH 6.5, rainfall 100. Verify at least one crop recommendation with score and disclaimer.
7. **AI assistant** — type "What causes tomato late blight?". With no LLM configured, verify `local_knowledge_fallback` is used and the answer references fungal infection. With LLM configured, verify a translated or expanded answer.
8. **Disease detection** — upload a leaf image (JPEG or PNG, < 10 MB). If the model is not trained, verify the UI shows a "model not ready" message rather than an error. If trained, verify crop, disease, confidence, and knowledge fields appear.
9. **History** — navigate to Detection History; verify the entry appears. Click to view details; download PDF report.
10. **Notifications** — verify the notification badge increments after soil analysis and disease prediction. Click a notification to mark it read.
11. **Profile** — update name, phone, location, farm size, primary crop. Verify changes persist.
12. **Password change** — change password, log out, log in with the new password.
13. **Password reset (dev)** — submit password-reset request with your registered email; copy the `reset_token` from the API response; use it at `/forgot-password`; verify new password works.
14. **Admin** — log in as an admin-role user (created directly in the DB); verify the admin dashboard shows user and prediction counts.

---

## Known limitations

- **Disease detection quality** depends on dataset coverage and field-image representativeness. Validate inference metrics on your target crops and conditions before clinical use.
- **Soil analysis and rule-based crop recommendations** are indicative only. They are not a substitute for accredited soil testing or local agronomic advice.
- **AI assistant local fallback** is English-only. Translations require a configured LLM provider.
- **Weather** is sourced from Open-Meteo (free, no API key). It reflects area-level observations, not individual field measurements.
- **Login brute-force protection** is in-process and resets on application restart. For production, use an external rate limiter (nginx, Traefik, Cloudflare) or a Redis-backed counter.
- **Password-reset email** requires an SMTP server. In development mode, the reset token is returned in the API response body — this is intentional for local testing.
- **No vector/embedding RAG** — the assistant uses term-overlap retrieval. For better accuracy, integrate a vector store (e.g. Chroma, pgvector) with embeddings from the same LLM provider.
- **Single-process SQLite** — suitable for development and low-traffic demos. For production scale, migrate to PostgreSQL.

---

## Implemented features vs. optional future enhancements

### Implemented now
- Four specialized agents (`Disease Agent`, `Soil Agent`, `Crop Agent`, `Farming Advisor Agent`) reusing the existing MobileNetV2, Random Forest, rule-based soil, Open-Meteo weather, and disease knowledge services
- Central orchestrator (`POST /api/assistant/agentic`) with selective routing, parallel Stage 1 execution, sequential Stage 2 crop evaluation, loop/timeout caps, and Pydantic validation
- IBM watsonx.ai IAM token exchange + `/ml/v1/text/chat` client with graceful fallback on auth, rate-limit, timeout, or outage errors
- React Agentic AI Farming Assistant UI (`/assistant`) with optional leaf image upload, soil/location inputs, real agent activity badges (`running`/`completed`/`skipped`/`failed`), per-agent result cards, and safety disclaimers
- Existing REST APIs, JWT auth, Alembic migrations, PDF reports, notifications, and Docker Compose setup preserved

### Optional future enhancements
- Server-Sent Events (SSE) / WebSocket streaming of per-agent progress events as each agent finishes
- Vector-embedding RAG store (e.g. pgvector / Chroma) for regional agronomy documents
- Persistence of full structured `agent_trace` records in a dedicated database table with Alembic migration
- PostgreSQL + Redis rate-limiting for multi-worker production scaling

---

## Security notes

- Passwords are hashed with PBKDF2-HMAC-SHA256 (200 000 iterations).
- JWTs use `token_version` to allow immediate revocation on logout and password change.
- Access tokens expire in 30 minutes; refresh tokens in 7 days.
- File uploads are validated for MIME type (JPEG / PNG / WebP) and size (≤ 10 MB). Filenames are sanitised to strip directory components. The upload-file endpoint resolves and verifies paths are within `UPLOAD_DIR`.
- Security headers (`X-Content-Type-Options`, `X-Frame-Options`, `Referrer-Policy`, `Permissions-Policy`, `Strict-Transport-Security` in production) are added by middleware.
- The password-reset endpoint returns the same message for known and unknown emails to prevent account enumeration.
- Reset tokens are single-use and expire in 30 minutes.
- In production, the `reset_token` is not returned in the API response (email only).
