# Stage 1: Build React + Vite frontend
FROM node:20-alpine AS frontend-builder
WORKDIR /app/frontend
COPY frontend/package*.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

# Stage 2: Python 3.11 + Tesseract + CPU PyTorch + FastAPI
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PORT=7860 \
    MPLCONFIGDIR=/tmp/matplotlib \
    SAGE_DATA_DIR=/app/data \
    SAGE_MODELS_DIR=/app/models

# System dependencies for OpenCV, PyMuPDF, and Tesseract OCR
RUN apt-get update && apt-get install -y --no-install-recommends \
    tesseract-ocr \
    tesseract-ocr-eng \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user (required by Hugging Face Spaces)
RUN useradd -m -u 1000 user
WORKDIR /app

# Install CPU-only PyTorch + TorchVision first to keep image lightweight
RUN pip install --upgrade pip && \
    pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt ./
RUN pip install -r requirements.txt

# Copy backend, benchmark, samples, and built frontend
COPY sage/ ./sage/
COPY api/ ./api/
COPY benchmark/ ./benchmark/
COPY samples/ ./samples/
COPY pyproject.toml ./
COPY --from=frontend-builder /app/frontend/dist ./frontend/dist

# Create writable runtime directories and pre-cache NLTK + SBERT model
RUN mkdir -p /app/data /app/models /tmp/matplotlib && \
    python -c "import nltk; [nltk.download(p, download_dir='/app/models/nltk_data', quiet=True) for p in ('punkt', 'punkt_tab', 'stopwords')]" && \
    python -c "from sage.semantic import get_sbert_model; get_sbert_model()" && \
    chown -R user:user /app /tmp/matplotlib

USER user
EXPOSE 7860

CMD ["sh", "-c", "uvicorn api.main:app --host 0.0.0.0 --port ${PORT:-7860}"]
