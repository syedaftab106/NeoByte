# NeoByte — JNNCE Campus Assistant

NeoByte is a cloud-connected campus assistant for Jawaharlal Nehru National College of Engineering (JNNCE). It supports friendly general conversation through Groq and college answers grounded in retrieved JNNCE pages and curated official records. The React dashboard includes text and voice chat, admissions and EEE guides, source references, local conversation history, and a public kiosk. A Raspberry Pi or other client can use the HTTP API without hosting an LLM or the knowledge base locally.

> **Judge demonstration:** “FAISS retrieves the relevant institutional information, while Groq performs the natural-language generation.” Groq does not contain the JNNCE database.

## Before testing or sharing

See the [December 2026 review](docs/PROJECT-REVIEW.md) for verified results and release blockers. The tracked archives, retrieval data and some tests contain real student information. Keep the repository and backend images private pending a data review. Do not upload this checkout to a remote builder or use student information in live tests.

The server removes recognized student IDs and replaces known student names with temporary labels for text generation and follow-up rewriting. The app can restore those names locally for display. Matching is limited to known patterns and records. Microphone audio goes to the transcription provider before the text can be checked. Use synthetic questions and recordings. Normal browser history persists locally. Use a dedicated clean browser profile for a public kiosk.

## Architecture

```text
Browser dashboard / CLI / future Raspberry Pi
              | HTTPS: question or audio
              v
        FastAPI backend
        /             \
FAISS + hybrid       Groq text / audio APIs
retrieval               ^
        |                |
        +-- selected JNNCE context --+
              |
              v
       grounded answer + sources + optional speech
```

The backend keeps sentence embeddings and retrieval server-side. It does not send the full corpus to Groq. The system uses a cloud-connected RAG architecture with Groq for language-model inference; it is not an offline assistant.

## Data and retrieval pipeline

The repository preserves the existing source archive (`scraper/jnnce_raw_data.json`), cleaned and categorised data, knowledge base, metadata, and FAISS index. The index currently contains 521 vectors with 384-dimensional `all-MiniLM-L6-v2` embeddings. On first use of retrieval, the backend checks the index, metadata count, knowledge-base count, and embedding dimension.

Retrieval stays in `scraper/semantic_search.py`: FAISS cosine similarity, lexical BM25-style scores, reciprocal-rank fusion, query intent and entity signals, authority/fact-type/person relevance, and hybrid ranking. A routing step uses campus terms, record aliases and conversation context to choose institutional retrieval or general chat. Short follow-ups may require a separate model call. `rag/rag_pipeline.py` normally selects up to four diverse chunks within 6,000 characters. Complete rosters and curated answers have separate selection rules. When retrieved JNNCE context clearly matches, college facts are grounded in it. Common greetings bypass retrieval, and questions without a strong institutional match get a separate general-chat prompt. General chat uses the model's knowledge and has no live web search. The assistant must not invent JNNCE facts when its sources do not answer the question.

The scraped source archive and its FAISS index remain unchanged. The separate `scraper/curated_eee_department_board.json` layer contains 38 structured, source-linked records transcribed from the official EEE department-board images, dated 2026-04-01. It covers the department profile, individual faculty and staff, strengths, student counts, facilities, laboratories, research, workshops, forums, placements, software, publications, grants, and services. For fields covered by that dated board, its values supersede older archived EEE-page values; blank placement years remain blank. `scraper/curated_student_parent.json` adds concise, source-linked records reviewed from the official JNNCE site for 2026-27 admissions, eligibility, course intakes, fee guidance, documents, postgraduate admissions, admission contacts, payment, hostel, transport, library, mentoring, anti-ragging support, scholarships, placements, exams, campus contact details, and the EEE 2026 first-rank banner. The 38 EEE, 17 student and parent, and 7 project records are embedded on first use and appended in memory for a total of 583 records. The archived index stays unchanged. Records qualify historical or changeable information. For current admissions/fee questions, the legacy `admission.html` page and mixed-age homepage are excluded because their older information conflicts with the 2026-27 UG page; for current-year rank questions, the homepage's older rank announcement is excluded. The old site archive remains searchable for other topics.

## Groq and configuration

The default model is `openai/gpt-oss-20b`, listed by Groq as a production model. The model can be overridden with `GROQ_MODEL`; no API key is included in source, client responses, or the Docker image. The Groq client applies a low temperature, bounded output, timeout, and bounded exponential retry for rate limits and transient server/network errors.

Copy `.env.example` to `.env` for local development and add the key on the backend only:

```text
GROQ_API_KEY=your_key_here
GROQ_MODEL=openai/gpt-oss-20b
GROQ_TEMPERATURE=0.1
GROQ_MAX_TOKENS=300
GROQ_TIMEOUT=30
GROQ_MAX_RETRIES=2
GROQ_STT_MODEL=whisper-large-v3-turbo
GROQ_TTS_MODEL=canopylabs/orpheus-v1-english
GROQ_TTS_VOICE=hannah
SPEECH_DATE_FORMAT=DMY
CHAT_HISTORY_LIMIT=20
```

`.env` is ignored by Git. Do not set `GROQ_API_KEY` on the robot or browser. Set `BACKEND_URL` on the client to the API base URL; the example uses `http://127.0.0.1:8000`.

## Local development

Python 3.11 is the supported baseline (also used by the Docker image). From PowerShell:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
# Edit .env and set GROQ_API_KEY on this backend machine.
python -m uvicorn api.main:app --env-file .env --host 127.0.0.1 --port 8000
```

Check health at `http://127.0.0.1:8000/health`. OpenAPI docs are at `http://127.0.0.1:8000/docs`. For local dashboard development, open a second PowerShell window and run `Set-Location frontend; npm ci; npm run dev`, then open `http://127.0.0.1:5173`.

## API

`POST /api/v1/chat`

Request:

```json
{"question":"What is the intake of EEE?"}
```

Response:

```json
{
  "answer":"...",
  "sources":["https://jnnce.ac.in/jnndemo/depteee.html"],
  "retrieved_count":10,
  "selected_count":2
}
```

Empty or whitespace-only questions receive HTTP 422. `/health` reports process health. The response also includes `source_details` with short excerpts. User-supplied sources can have a label and no URL. Citations identify selected evidence. They do not verify each generated claim.

## Client / CLI

With the backend running, set the client URL and run:

```powershell
$env:BACKEND_URL = "http://127.0.0.1:8000"
python -m rag.chat
python -m rag.chat --question "What is the intake of EEE?"
```

The client uses only the standard library and displays returned sources. A future Raspberry Pi can use the same JSON endpoint and needs only `BACKEND_URL` and network connectivity.

## Tests

Unit and API tests use a mocked Groq client and do not spend Groq quota:

```powershell
python -m unittest discover -s tests -p "test_*.py"
```

The retrieval regression test loads the real FAISS index and embedding model. It may download `all-MiniLM-L6-v2` on first use and requires access to that model cache. For cached, offline checks use the [evaluation instructions](evaluation/README.md). The optional [live harness](scripts/evaluate_groq_phase01_live.py) requires a backend key and prompts before each transmission. Start with synthetic data only. The older `tests/test_groq_live.py` sends a real request without this interactive review when executed directly.

## Deployment

The multi-stage `Dockerfile` builds the React dashboard and includes it with the FastAPI routes, speech providers, RAG code, curated EEE and student/parent records, existing index, metadata, knowledge base, and embedding model cache. It excludes local GGUF files and never copies `.env` or a key. The runtime runs as an unprivileged user and loads its prebuilt embedding cache offline. Chat and speech still use the network. Use a trusted local Docker host for a private build.

```sh
docker build -t jnnce-assistant .
docker run --rm -p 127.0.0.1:8000:8000 \
  -e GROQ_API_KEY="$GROQ_API_KEY" \
  -e GROQ_MODEL="openai/gpt-oss-20b" \
  jnnce-assistant
```

Configure the hosting platform's secret/environment settings for `GROQ_API_KEY`, expose port 8000 over HTTPS, and point the client/robot's `BACKEND_URL` at that service. No hosting provider is assumed. Keep the API key in server-side secret configuration.

After resolving the [release blockers](docs/PROJECT-REVIEW.md), one split-hosting option is to deploy `frontend/` as a Vite static site on Vercel and run the FastAPI service from the repository root on Render using the existing `Dockerfile`. Set `VITE_API_BASE_URL` on Vercel to the Render service's HTTPS URL. Set `GROQ_API_KEY` in Render's secret settings and set `CORS_ALLOWED_ORIGINS` to the exact Vercel site origin (for example, `https://your-project.vercel.app`). Do not use a wildcard origin. The browser sends requests directly to the API; the key remains on Render.

## Dashboard and speech

The React + Vite dashboard supports text chat, microphone recording, transcript review before sending, optional voice conversation, local conversation history, source links, copy/retry controls, theme preferences, and automatic or on-demand playback. Voice conversation uses separate transcription, chat, and synthesis requests so each displayed state corresponds to a real operation. `POST /api/v1/voice/chat` is also available to clients that prefer one multipart request.

Groq Whisper defaults to `whisper-large-v3-turbo` and can be switched to `whisper-large-v3`. Orpheus TTS defaults to English (`canopylabs/orpheus-v1-english`, voice `hannah`); set `GROQ_TTS_MODEL=canopylabs/orpheus-arabic-saudi` and a supported Arabic voice to use its Saudi Arabic model. The service rejects scripts unsupported by its configured model; the dashboard can fall back to a matching voice marked local by the browser. Recognized identifiers, known student names and contact details are withheld from server speech. Speech text is normalized separately from the exact answer shown in the dashboard. The speech layer removes emoji and visual Markdown, omits ordinary raw links, and speaks explicit web addresses and email addresses in groups. It distinguishes labeled phone numbers, OTPs, roll numbers, and course codes from counts, prices, percentages, dates, times, ages, and measurements. Phone numbers and codes are spoken digit-by-digit; quantities and values are spoken naturally. The date convention defaults to day-month-year for this India-based project and can be changed with `SPEECH_DATE_FORMAT=MDY`. Paragraphs and punctuation guide provider chunking and the short silence inserted between chunks; the selected Orpheus voice supplies phrasing and intonation within each chunk. Groq Orpheus accepts up to 200 characters per request; the backend joins WAV chunks in memory and caps synthesis input at 12,000 characters. TTS audio is not stored on disk. [Groq’s TTS documentation](https://console.groq.com/docs/text-to-speech) lists supported language models and WAV output; [Orpheus documentation](https://console.groq.com/docs/text-to-speech/orpheus) documents the 200-character request limit and voices.

### Public campus kiosk

Choose **Campus kiosk** in the sidebar. It opens the same admissions guide, EEE explorer, source links, chat, and voice input in a fullscreen-friendly layout with larger touch controls. Kiosk chat, role choice, and checklist state stay in app memory and are discarded when the user exits or after 3 minutes of inactivity plus a 20-second warning. An open microphone recording is canceled after 90 seconds. Questions are still sent to the configured assistant service. Fullscreen and screen wake-lock support depend on the browser; browsers may require HTTPS for screen wake lock. For an unattended public installation, also enable the browser or operating-system kiosk mode and allow microphone access if voice input is needed.

## Run the dashboard

Development mode uses two PowerShell windows. In the first, activate the project environment and run FastAPI:

```powershell
Set-Location D:\Embedded_Local_AI_Robot
.\.venv\Scripts\Activate.ps1
python -m uvicorn api.main:app --env-file .env --host 127.0.0.1 --port 8000
```

In the second, install and run the React development server:

```powershell
Set-Location D:\Embedded_Local_AI_Robot\frontend
npm ci
npm run dev
```

Open `http://127.0.0.1:5173`. Vite proxies API requests to FastAPI. For a single-server deployment, run `npm ci; npm run build` from `frontend`, then start FastAPI; the backend serves `frontend/dist` from its root. Configure HTTPS and `GROQ_API_KEY` only on the backend host.

Frontend checks:

```powershell
Set-Location D:\Embedded_Local_AI_Robot\frontend
npm test
npm run build
# Use the installed Playwright Chromium, or set NEOBYTE_BROWSER_CHANNEL to msedge.
npm run test:e2e
```

Backend checks:

```powershell
Set-Location D:\Embedded_Local_AI_Robot
python -m unittest discover -s tests -p 'test_*.py'
python -m compileall -q api rag scraper scripts services tests
git diff --check
```

Institutional answers use the stored website snapshot and curated site review, not live page fetching; time-sensitive details can age and should be confirmed through the linked official pages. General conversation also uses Groq but does not browse the web. Groq transcription, chat, and synthesis need backend network access and `GROQ_API_KEY`. Browser speech fallback depends on installed system voices and language coverage.

For Raspberry Pi integration, send a question to `POST {BACKEND_URL}/api/v1/chat`, render `answer`, and optionally show or speak `sources`. Keep Groq credentials and FAISS data on the server.
