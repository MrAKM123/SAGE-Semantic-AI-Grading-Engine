# SAGE 2.0 — Semantic AI Grading Engine

**SAGE 2.0** is a full-stack AI/ML automated exam grading and human-in-the-loop review platform evolved from the `SAGE_2.0.ipynb` research prototype. It combines **Computer Vision OCR**, **Multi-Signal Sentence-Transformer Semantics**, **Rubric Key-Point Alignment**, and **LLM Examiner Reasoning** into an end-to-end grading workspace.

---

## Key AI/ML Architecture

1. **Multi-Modal Document Ingestion & Preprocessing (`sage/ocr.py`)**
   - Supports **JPG / PNG / WEBP**, **Multi-Page PDFs** (PyMuPDF native text + page rasterization), and **Plain Text**.
   - OpenCV pipeline: Grayscale -> Non-Local Means Denoising -> Otsu Binarization -> `minAreaRect` Deskew -> Sharpening.
   - Dual-engine OCR: **EasyOCR** (CUDA / Apple MPS / CPU) + **Tesseract** (optional system binary), ranked by word count, alphanumeric density, and confidence.

2. **Structured Document Parsing & Matching (`sage/parser.py`, `sage/matcher.py`)**
   - Extracts questions (`q_no`, `text`, `marks`) and student answers using **Groq LLM** with a deterministic **regex fallback** when running offline.

3. **Multi-Signal Semantic Scoring (`sage/semantic.py`)**
   - **Whole-Answer SBERT Similarity:** Cosine similarity using `all-MiniLM-L6-v2` embeddings.
   - **Atomic Key-Point Semantic Coverage:** Decomposes the reference answer / rubric into atomic key points, encodes each key point and student clause, and computes bipartite max-similarity coverage (prevents inflated scores when key concepts are missing).
   - **Technical Keyword Recall:** Stopword-filtered domain term recall.

4. **Hybrid Score Fusion & Human-in-the-Loop Review (`sage/llm_examiner.py`, `sage/grader.py`)**
   - **Dual-Mode Reference Router:** Mode 1 uses the teacher's answer key; Mode 2 generates an AI model answer when left blank.
   - **Calibrated Fusion:** Configurable weights (`0.20` SBERT + `0.25` Key-Point Coverage + `0.55` LLM Examiner), off-topic penalty, and **automatic disagreement / low-OCR-confidence flagging** for teacher review.
   - **Graceful Offline Fallback:** Works end-to-end using local SBERT + Key-Point Coverage even without a `GROQ_API_KEY`.

5. **Quantitative Evaluation Suite (`benchmark/evaluate.py`)**
   - Ablation benchmark across 10 curated academic Q&A items (Computer Networks, OS, DBMS) reporting **MAE**, **RMSE**, **Pearson $r$**, **Spearman $\rho$**, and **Quadratic Weighted Kappa (QWK)**.

6. **Reporting & Web Dashboard (`api/main.py`, `frontend/`)**
   - **Exam & Rubric Studio** (OCR paper extraction, AI rubric builder, Question Bank)
   - **Exam Dashboard** (class KPIs, scanned sheet / text submission, CSV gradebook export)
   - **Review & Overrides** (side-by-side original/preprocessed sheet preview, editable OCR transcript + re-grade, teacher mark overrides, styled `fpdf2` + `matplotlib` PDF Report Cards)
   - **AI Playground & ML Benchmark** tabs.

---

## Quick Start

### 1. Python Environment
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```
*(Optional)* Install Tesseract OCR for dual-engine printed text support:
```bash
brew install tesseract
```

### 2. Configure Environment (Optional for Groq LLM Mode)
```bash
cp .env.example .env
# Add GROQ_API_KEY=... in .env to enable live Groq LLM parsing & examiner feedback
```

### 3. Build Frontend
```bash
cd frontend
npm install
npm run build
cd ..
```

### 4. Run Application
```bash
chmod +x run.sh
./run.sh
```
Open **http://127.0.0.1:8000** in your browser.

---

## Run Tests, Sample Generator & ML Benchmark

```bash
# Generate sample question paper & answer sheet PNGs in samples/
python samples/generate_samples.py

# Run unit & API integration tests
pytest -v

# Run quantitative ML ablation benchmark
python -m benchmark.evaluate
```
