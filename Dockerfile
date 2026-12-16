FROM node:22-alpine AS dashboard-build

WORKDIR /frontend
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/index.html frontend/tsconfig.json frontend/vite.config.ts ./
COPY frontend/src/ src/
COPY frontend/public/ public/
RUN npm run build

FROM python:3.11-slim AS backend

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/home/neobyte/.cache/huggingface

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY api/ api/
COPY rag/ rag/
COPY services/ services/
COPY scraper/__init__.py scraper/
COPY scraper/semantic_search.py scraper/
COPY scraper/curated_eee_department_board.json scraper/
COPY scraper/curated_student_parent.json scraper/
COPY scraper/curated_project_records.json scraper/
COPY scraper/jnnce_faiss.index scraper/
COPY scraper/jnnce_metadata.json scraper/
COPY scraper/jnnce_knowledge_base.json scraper/
COPY --from=dashboard-build /frontend/dist frontend/dist

RUN useradd --uid 10001 --create-home neobyte
USER neobyte
RUN python -c "from sentence_transformers import SentenceTransformer; SentenceTransformer('all-MiniLM-L6-v2')"
# Runtime retrieval must use the cache created by the same user at build time.
ENV HF_HUB_OFFLINE=1

EXPOSE 8000
CMD ["sh", "-c", "exec uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
