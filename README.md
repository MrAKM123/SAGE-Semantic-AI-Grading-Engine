# SAGE 2.0 — Semantic AI Grading Engine

[![Live Demo](https://img.shields.io/badge/Live%20Demo-SAGE%202.0%20App-2563eb?style=for-the-badge)](https://sage-semantic-grading-engine.onrender.com)
[![API Docs](https://img.shields.io/badge/FastAPI-Swagger%20Docs-059669?style=for-the-badge)](https://sage-semantic-grading-engine.onrender.com/docs)

> **Live Deployment:** **[https://sage-semantic-grading-engine.onrender.com](https://sage-semantic-grading-engine.onrender.com)**  
> *(Hosted on Render Free Tier — if the app was idle for 15+ minutes, please allow ~30–50 seconds for the first request to wake up.)*

**SAGE 2.0** is an end-to-end AI/ML automated exam grading and human-in-the-loop review platform. It takes raw scanned question papers and student answer sheets (images, multi-page PDFs, or text), extracts answers via dual-engine OCR, evaluates conceptual coverage using **Sentence Transformers + Atomic Key-Point Alignment + LLM Examiner Reasoning**, flags uncertain grades for teacher review, and exports styled **PDF Report Cards** and **CSV Gradebooks**.

---

## Why SAGE 2.0? (The ML Insight)

Naive automated graders rely solely on whole-answer cosine similarity (`SBERT(student, reference)`), which often over-credits incomplete answers—for example, listing 5 of 7 OSI layers can still score `~0.85–0.89` whole-text similarity.

SAGE 2.0 solves this with a **multi-signal hybrid pipeline**:

```mermaid
flowchart LR
  A["Scanned Paper / PDF / Text"] --> B["OpenCV Preprocess + Dual OCR (EasyOCR / Tesseract)"]
  B --> C["LLM / Regex Q&A Parser & Matcher"]
  C --> D["Whole-Answer SBERT (all-MiniLM-L6-v2)"]
  C --> E["Atomic Key-Point Coverage Matrix"]
  C --> F["Technical Keyword Recall"]
  C --> G["Rubric-Aware Groq LLM Examiner"]
  D & E & F & G --> H["Calibrated Hybrid Fusion + Review Flagger"]
  H --> I["Teacher Review UI / PDF Report / CSV Gradebook"]
```

### Observed Ablation Benchmark Results (`benchmark/sample_dataset.json`, 10 items)

| Strategy | MAE (lower is better) | RMSE (lower is better) | Pearson $r$ | Spearman $\rho$ | QWK |
| :--- | :---: | :---: | :---: | :---: | :---: |
| SBERT Whole-Only Baseline | 0.7630 | 0.9856 | 0.7966 | 0.8303 | 0.6795 |
| Key-Point Coverage | 0.4230 | 0.6502 | 0.9373 | 0.9483 | 0.6736 |
| SAGE Multi-Signal Semantic | 0.5370 | 0.6829 | 0.9052 | 0.9152 | 0.7774 |
| **SAGE Full Hybrid (Semantic + Groq LLM)** | **0.5200** | **0.7280** | **0.9392** | **0.8511** | **0.8921** |

---

## Project Structure

```text
SAGE/
├── api/
│   └── main.py                  # FastAPI REST API + static React UI serving
├── benchmark/
│   ├── evaluate.py              # Ablation benchmark (MAE, RMSE, Pearson r, Spearman rho, QWK)
│   └── sample_dataset.json      # Curated ground-truth Q&A dataset (CN, OS, DBMS)
├── frontend/                    # React + Vite web dashboard (5 workspaces)
│   ├── index.html
│   ├── package.json
│   └── src/
│       ├── App.jsx
│       ├── api.js
│       ├── styles.css
│       └── components/
│           ├── DashboardTab.jsx     # Exam KPIs, sheet/text upload, CSV export
│           ├── ExamSetupTab.jsx     # OCR paper extraction, rubric studio, Question Bank
│           ├── ReviewTab.jsx        # Side-by-side sheet modal, OCR editor, teacher overrides
│           ├── QuickGradeTab.jsx    # Live playground with tunable fusion weights
│           └── BenchmarkTab.jsx     # Interactive ML benchmark runner
├── sage/                        # Core Python AI/ML package
│   ├── config.py                # Pydantic settings & weights
│   ├── schemas.py               # Pydantic data contracts
│   ├── ocr.py                   # OpenCV preprocessing + PyMuPDF + EasyOCR + Tesseract
│   ├── parser.py                # Structured Q&A extraction (Groq LLM + regex fallback)
│   ├── matcher.py               # Question-to-answer pairing & blank detection
│   ├── semantic.py              # SBERT embeddings, clause key-point coverage, keyword recall
│   ├── llm_examiner.py          # Dual-mode reference generator + LLM / offline examiner
│   ├── grader.py                # Score fusion, off-topic penalty, review flagging
│   ├── exporter.py              # fpdf2 PDF Report Cards + matplotlib charts + CSV export
│   ├── db.py                    # SQLite persistence (exams, question bank, submissions)
│   └── pipeline.py              # End-to-end grading, re-grading, and override orchestrator
├── samples/
│   ├── generate_samples.py      # Generates sample question paper & answer sheet PNGs
│   ├── sample_question_paper.png
│   └── sample_answer_sheet.png
├── tests/
│   ├── test_engine.py           # Core ML, OCR preprocessing, and parser unit tests
│   └── test_api.py              # FastAPI end-to-end integration tests
├── .env.example                 # Environment variable template
├── pyproject.toml               # Pytest & project metadata
├── requirements.txt             # Python dependencies
└── run.sh                       # Single-command production launcher
```

---

## Full Local Setup Guide

### 1. Prerequisites

* **Python 3.9+** (tested on Python 3.9.6, macOS Apple Silicon `mps:0` & CPU; works on Linux/Windows too)
* **Node.js 18+** & `npm` (for building or developing the React frontend)
* **Git**
* *(Optional)* **Tesseract OCR** binary for dual-engine printed OCR alongside EasyOCR:
  * **macOS:** `brew install tesseract`
  * **Ubuntu / Debian:** `sudo apt-get update && sudo apt-get install -y tesseract-ocr tesseract-ocr-eng`
  * **Windows:** Install from UB Mannheim Tesseract builds and add it to `PATH`.
* *(Optional)* A free **Groq API Key** from [console.groq.com](https://console.groq.com) for live LLM parsing, Mode 2 AI model answer generation, and detailed examiner feedback. *(Without a key, SAGE runs cleanly in offline SBERT + Key-Point Coverage mode.)*

---

### 2. Clone the Repository

```bash
git clone https://github.com/MrAKM123/SAGE-Semantic-AI-Grading-Engine.git
cd SAGE-Semantic-AI-Grading-Engine
```

---

### 3. Set Up the Python Environment

**macOS / Linux:**
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

*(First run note: `sentence-transformers` downloads `all-MiniLM-L6-v2` (~90 MB) into `./models/`, and EasyOCR downloads English recognition weights when you process your first image.)*

---

### 4. Configure Environment Variables

Copy `.env.example` to `.env` and edit as needed:

```bash
cp .env.example .env
```

Available settings in `.env`:

| Variable | Default | Description |
| :--- | :--- | :--- |
| `GROQ_API_KEY` | *(empty)* | Groq API key. Leave blank for offline SBERT + Key-Point mode. |
| `SAGE_LLM_MODEL` | `openai/gpt-oss-20b` | Groq chat model used for parsing, AI reference keys, and grading. |
| `SAGE_LLM_TIMEOUT` | `30` | Timeout in seconds for LLM requests. |
| `SAGE_EMBED_MODEL` | `all-MiniLM-L6-v2` | Sentence-Transformer model for semantic similarity & key-point matching. |
| `SAGE_WEIGHT_SBERT` | `0.20` | Weight for whole-answer SBERT cosine similarity. |
| `SAGE_WEIGHT_KEYPOINT` | `0.25` | Weight for atomic key-point semantic coverage. |
| `SAGE_WEIGHT_LLM` | `0.55` | Weight for LLM examiner score (when LLM is enabled). |
| `SAGE_DATA_DIR` | `./data` | Directory for SQLite database (`sage.db`), uploads, processed images, PDFs, and CSVs. |

---

### 5. Build the React Frontend

```bash
cd frontend
npm install
npm run build
cd ..
```

This creates `frontend/dist/`, which FastAPI automatically serves at `http://127.0.0.1:8000`.

---

## Running SAGE 2.0

### Option A: Single-Command Launch (Recommended)

```bash
chmod +x run.sh
./run.sh
```
Or directly with `uvicorn`:
```bash
source .venv/bin/activate
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```
Open **http://127.0.0.1:8000** in your browser (API docs available at **http://127.0.0.1:8000/docs**).

### Option B: Frontend + Backend Dev Mode (Hot Reload)

Terminal 1 (FastAPI backend on port `8000`):
```bash
source .venv/bin/activate
uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

Terminal 2 (Vite dev server on port `5173`, proxying `/api` to `:8000`):
```bash
cd frontend
npm run dev
```
Open **http://localhost:5173**.

---

## Try It in 2 Minutes (Walkthrough)

1. *(Optional)* Regenerate fresh sample exam images anytime:
   ```bash
   python samples/generate_samples.py
   ```
   This writes `samples/sample_question_paper.png` and `samples/sample_answer_sheet.png`.
2. Open **http://127.0.0.1:8000** -> **Exam & Rubric Studio**:
   * Upload `samples/sample_question_paper.png` and click **Extract Questions via OCR**, or edit the pre-filled Computer Networks exam questions & rubric points.
   * Click **Auto-Generate Key & Rubric** on any question without a reference answer, then click **Create Exam**.
3. Switch to **Exam Dashboard**:
   * Enter a student name/roll, upload `samples/sample_answer_sheet.png` (or paste answers in **Quick Text Submission**), and click **Upload & Grade Sheet**.
4. Click **Review / Override** on the graded row to open **Review & Overrides**:
   * Inspect the original and OpenCV-preprocessed images in the modal viewer.
   * Fix any OCR misreads in **Editable OCR Transcript** and click **Re-parse & Re-grade**.
   * Adjust marks/comments manually if needed and download the **PDF Report Card** or **CSV Gradebook**.
5. Explore **AI Playground** (tune SBERT / Key-Point / LLM sliders live) and **ML Benchmark** (run the ground-truth ablation comparison).

---

## Free Cloud Deployment (100% Free on Render — No Credit Card Required)

Because Hugging Face Spaces now restricts its Docker SDK to paid PRO plans (only Static HTML/JS is free there), SAGE 2.0 includes a dedicated **lightweight cloud profile** ([requirements-cloud.txt](requirements-cloud.txt), [Dockerfile.cloud](Dockerfile.cloud), [render.yaml](render.yaml)) engineered to fit inside **Render's 512 MB RAM Free Tier** with **no credit card required**:
* Replaces heavy PyTorch + EasyOCR (`~900 MB` RAM) with **ONNX FastEmbed** (`all-MiniLM-L6-v2` at `~120 MB` RAM), **Tesseract OCR**, and **Groq Vision OCR** (for handwritten sheets when `GROQ_API_KEY` is set).
* Builds the React frontend automatically in Stage 1 and serves everything from a single FastAPI server.

### Step-by-Step: Deploy Free on Render from GitHub

1. Create a free account at [render.com](https://render.com) and sign in with **GitHub**.
2. Click **New +** → **Blueprint** (or **Web Service**).
3. Connect your repository: `MrAKM123/SAGE-Semantic-AI-Grading-Engine`.
   * If using **Blueprint**, Render automatically reads [render.yaml](render.yaml) and selects the **Free** plan + `Dockerfile.cloud`.
   * If using **Web Service**, choose **Language: Docker**, set **Dockerfile Path** to `./Dockerfile.cloud`, and choose **Instance Type: Free**.
4. *(Optional, recommended)* Under **Environment Variables**, add:
   * `GROQ_API_KEY` = your free key from [console.groq.com](https://console.groq.com) *(enables Groq Vision handwriting OCR + LLM Examiner feedback; without it, SAGE still runs in offline ONNX SBERT + Tesseract mode)*.
5. Click **Deploy** / **Apply**. Once the build finishes, Render gives you a live `https://*.onrender.com` URL!

### Run Locally with Docker

```bash
# Full PyTorch + EasyOCR + Tesseract image
docker build -t sage-2 .
docker run -p 7860:7860 -e GROQ_API_KEY=your_key_here sage-2

# Or lightweight ONNX cloud image
docker build -f Dockerfile.cloud -t sage-2-cloud .
docker run -p 10000:10000 -e GROQ_API_KEY=your_key_here sage-2-cloud
```

---

## Testing & Benchmarking

```bash
source .venv/bin/activate

# Run unit & API integration tests
python -m pytest -v

# Run quantitative ML benchmark (offline semantic strategies)
python -m benchmark.evaluate

# Include live Groq LLM Hybrid strategy in benchmark (requires GROQ_API_KEY in .env)
python -m benchmark.evaluate --llm
```

---

## Key API Endpoints

| Method & Path | Purpose |
| :--- | :--- |
| `GET /api/health` | Engine status, active models, LLM & Tesseract availability |
| `POST /api/exams/extract-questions` | OCR + structured question extraction from uploaded PDF/image(s) |
| `POST /api/exams/generate-rubric` | Generate model answer & atomic rubric points |
| `GET /api/exams`, `POST /api/exams` | List or create exams |
| `POST /api/exams/{exam_id}/submissions/upload` | Upload scanned answer sheet(s) and grade |
| `POST /api/exams/{exam_id}/submissions/text` | Grade raw text or per-question answer map |
| `POST /api/submissions/{submission_id}/regrade` | Re-parse & re-grade after editing OCR transcript or weights |
| `POST /api/submissions/{submission_id}/override` | Save human teacher mark/comment override |
| `GET /api/submissions/{submission_id}/pdf` | Download styled PDF report card with analytics chart |
| `GET /api/exams/{exam_id}/csv` | Export class-wide CSV gradebook |
| `POST /api/quick-grade` | Instant single Q&A evaluation |
| `POST /api/benchmark/run` | Run ablation benchmark and return metrics |

---

## Ideas to Build On Top of SAGE 2.0

If you're forking or getting inspired by this project, here are great directions to extend it:
* **Vision-LLM OCR Fallback:** Route low-confidence handwritten regions (`ocr_confidence < 0.55`) to a multimodal vision model (e.g. Gemini / Llama Vision) for tough cursive handwriting, diagrams, or mathematical equations.
* **Cross-Encoder / NLI Contradiction Detection:** Add a cross-encoder or Natural Language Inference model (e.g. `cross-encoder/nli-deberta-v3-small`) to detect factually inverted student statements that share high cosine similarity with the reference.
* **Domain-Specific Embedding Models:** Swap `SAGE_EMBED_MODEL` in `.env` to `BAAI/bge-base-en-v1.5` or a fine-tuned domain model for Law, Medicine, or STEM.
* **LMS Integration & Batch ZIP Grading:** Add a background worker queue (Celery / RQ) for grading 100+ PDFs at once and syncing scores to Google Classroom, Canvas, or Moodle.
* **Dockerization:** Package Python + Tesseract + built Vite assets into a single `Dockerfile` for one-click cloud deployment.
