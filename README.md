# Medical AI Chat Assistant

**Multi-agent Clinical Reasoning System powered by MedGemma, MIMIC-IV-Ext-CEKG, and LangGraph**

A production-grade medical AI assistant that combines a 12-layer multi-agent architecture with a 10-node LangGraph state machine to deliver clinically grounded responses. Built on MIMIC-IV clinical data with hybrid vector + BM25 retrieval, real-time physician escalation, and comprehensive safety guardrails.

---

## Table of Contents

- [Key Features](#key-features)
- [Architecture Overview](#architecture-overview)
- [Prerequisites](#prerequisites)
- [Step-by-Step Installation](#step-by-step-installation)
  - [1. Clone the Repository](#1-clone-the-repository)
  - [2. Create a Python Virtual Environment](#2-create-a-python-virtual-environment)
  - [3. Install Python Dependencies](#3-install-python-dependencies)
  - [4. Download the MIMIC-IV-Ext-CEKG Dataset](#4-download-the-mimic-iv-ext-cekg-dataset)
  - [5. Get a HuggingFace API Token](#5-get-a-huggingface-api-token)
  - [6. Configure Environment Variables](#6-configure-environment-variables)
  - [7. Build the ChromaDB Vector Index](#7-build-the-chromadb-vector-index)
  - [8. Install Optional System Tools](#8-install-optional-system-tools)
  - [9. Clone External Dependency Repos (Optional)](#9-clone-external-dependency-repos-optional)
- [Running the Application](#running-the-application)
  - [Local Development](#local-development)
  - [Accessing the Frontend](#accessing-the-frontend)
  - [Starting the HITL Dashboard](#starting-the-hitl-dashboard)
  - [Docker Deployment (Production)](#docker-deployment-production)
- [Connecting the Data Sources](#connecting-the-data-sources)
  - [MIMIC-IV-Ext-CEKG CSV Files](#mimic-iv-ext-cekg-csv-files)
  - [ChromaDB Vector Store](#chromadb-vector-store)
  - [Redis (Optional)](#redis-optional)
  - [PostgreSQL (Production)](#postgresql-production)
- [How to Use the System](#how-to-use-the-system)
  - [Registering an Account](#registering-an-account)
  - [Asking Clinical Questions](#asking-clinical-questions)
  - [Uploading Medical Files](#uploading-medical-files)
  - [Doctor Portal & HITL Review](#doctor-portal--hitl-review)
  - [Analytics Dashboard](#analytics-dashboard)
- [12-Layer Agent System](#12-layer-agent-system)
- [10-Node Clinical Pipeline](#10-node-clinical-pipeline)
- [Tech Stack](#tech-stack)
- [Project Structure](#project-structure)
- [API Reference](#api-reference)
- [Frontend](#frontend)
- [Data Layer & MIMIC-IV](#data-layer--mimic-iv)
- [MCP Server](#mcp-server)
- [Memory Architecture](#memory-architecture)
- [Multimodal Support](#multimodal-support)
- [Database Schema](#database-schema)
- [Safety & Guardrails](#safety--guardrails)
- [Authentication & RBAC](#authentication--rbac)
- [HITL Dashboard](#hitl-dashboard)
- [Testing](#testing)
- [Agent Contracts (OpenSpec)](#agent-contracts-openspec)
- [External Integrations (11 Repos)](#external-integrations-11-repos)
- [Troubleshooting](#troubleshooting)
- [Configuration Reference](#configuration-reference)
- [License](#license)

---

## Key Features

| Category | Details |
|---|---|
| **Clinical Reasoning** | Abductive hypothesis generation, specialist dispatch (Cardiology, Nephrology, Hematology, ICU), ontology mapping (SNOMED CT / ICD) |
| **LLM Backend** | MedGemma 4B (HuggingFace Inference API) with Qwen 7B automatic fallback and circuit breaker |
| **Data** | MIMIC-IV-Ext-CEKG (24 clinical tables), ChromaDB (6 collections), hybrid BM25 + vector retrieval |
| **Safety** | PHI anonymization, unsafe query blocking, drug-recommendation audit, output specificity scoring, disclaimer injection |
| **HITL** | Confidence-gated physician escalation with Streamlit review dashboard |
| **Multimodal** | Medical image analysis, audio transcription (Whisper), video processing, wearable device data |
| **Auth** | JWT-like HMAC-SHA256 tokens, RBAC (clinician, physician, admin, system) |
| **Patient Management** | ABHA (Ayushman Bharat Health Account) ID system, consent management, health records |
| **Observability** | Full pipeline trace audit trail, explainability reports, knowledge gap detection, analytics |
| **Resilience** | Circuit breaker, concurrency limiter, request timeout, rate limiting, Redis fallback to in-memory |

---

## Architecture Overview

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              FRONTEND (SPA)                                │
│   Sign In / Sign Up → Chat (voice/image/video) → Doctor Portal → Analytics│
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │ REST / WebSocket / SSE
┌──────────────────────────────────▼──────────────────────────────────────────┐
│                          FastAPI  (port 8000)                               │
│  /auth  /chat  /patients  /upload  /analytics  /health  /hitl              │
│  ┌─── Middleware ──────────────────────────────────────────────────────┐    │
│  │ CORS │ Rate Limit (slowapi) │ Security Headers │ Request Timeout  │    │
│  └─────────────────────────────────────────────────────────────────────┘    │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
┌──────────────────────────────────▼──────────────────────────────────────────┐
│                  10-Node LangGraph Clinical Pipeline                        │
│  input_guard → context_retrieval → abductive_reasoning →                   │
│  specialist_dispatch → mcp_enrichment → synthesis →                        │
│  self_reflection → hitl_check → output_guard → deliver                     │
└──────────────────────────────────┬──────────────────────────────────────────┘
                                   │
          ┌────────────────────────┼────────────────────────┐
          │                        │                        │
┌─────────▼──────────┐  ┌─────────▼──────────┐  ┌─────────▼──────────┐
│  12-Layer Agents   │  │   Memory Tiers     │  │    MCP Server      │
│  L1-L12 + 4 Specs  │  │  Working (Redis)   │  │  8 MIMIC-IV Tools  │
│  (see table below) │  │  Episodic (JSONL)  │  │  port 8765         │
│                    │  │  Semantic (Chroma)  │  │                    │
└────────────────────┘  └────────────────────┘  └────────────────────┘
          │                        │                        │
┌─────────▼────────────────────────▼────────────────────────▼─────────┐
│                         Data & Storage                              │
│  ChromaDB (6 colls) │ SQLite/PostgreSQL (28 tables) │ Redis Cache  │
│  MIMIC-IV CSVs (24) │ ABHA Patient Data │ Episodic JSONL          │
└─────────────────────────────────────────────────────────────────────┘
```

---

## Prerequisites

Before you begin, ensure you have the following installed on your system:

| Requirement | Version | Required? | Notes |
|-------------|---------|-----------|-------|
| **Python** | 3.11+ | Yes | [Download](https://www.python.org/downloads/) — check "Add to PATH" during install |
| **Git** | Any | Yes | [Download](https://git-scm.com/downloads) |
| **HuggingFace Account** | — | Yes | Free account at [huggingface.co](https://huggingface.co/join) |
| **MIMIC-IV-Ext-CEKG Dataset** | — | Yes | Requires PhysioNet credentialed access |
| **CUDA GPU** | CUDA 11.8+ | Recommended | For faster inference (CPU fallback works) |
| **Redis** | 7+ | Optional | Falls back to in-memory dict automatically |
| **FFmpeg** | Any | Optional | Required for audio/video processing |
| **Tesseract OCR** | Any | Optional | Required for image text extraction |
| **Node.js** | 18+ | Optional | Only for OpenSpec agent contract validation |
| **Docker + Compose** | Any | Optional | For containerized production deployment |

---

## Step-by-Step Installation

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd medical_ai_assistant
```

### 2. Create a Python Virtual Environment

**Windows (PowerShell):**
```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
python -m venv .venv
.venv\Scripts\activate.bat
```

**Linux / macOS:**
```bash
python3 -m venv .venv
source .venv/bin/activate
```

> After activation, your terminal prompt will show `(.venv)` at the beginning.

### 3. Install Python Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

This installs ~60 packages including PyTorch, LangChain, LangGraph, ChromaDB, FastAPI, sentence-transformers, and all ML/data dependencies.

**Estimated time:** 5–15 minutes depending on internet speed and whether CUDA wheels are needed.

> **GPU Support:** If you have an NVIDIA GPU and want CUDA acceleration, install the CUDA-enabled PyTorch first:
> ```bash
> pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
> pip install -r requirements.txt
> ```

> **CPU-only:** The default `pip install -r requirements.txt` works on CPU. Set `TORCH_DEVICE=cpu` in your `.env` file.

### 4. Download the MIMIC-IV-Ext-CEKG Dataset

The system requires the **MIMIC-IV-Ext-CEKG** (Clinical Event Knowledge Graph) dataset from PhysioNet.

1. **Create a PhysioNet account** at [physionet.org](https://physionet.org/register/)
2. **Complete the required training** (CITI Data or Privacy course) to become a credentialed user
3. **Request access** to [MIMIC-IV-Ext-CEKG](https://physionet.org/content/mimic-iv-ext-cekg/)
4. **Download** the dataset once approved. You need these 24 `.csv.gz` files:

```
B_EventLog.csv.gz                               # Core event log
C_EntitiesAttributes.csv.gz                     # Entity attributes
D_EntitiesAttributeRel.csv.gz                   # Entity relationships
E_ActivityAttributes.csv.gz                     # Activity attributes
F_ActivitiesDomain.csv.gz                       # Activity domains
G_ICD.csv.gz                                    # ICD codes
H_SCT_Node.csv.gz                               # SNOMED CT nodes
H_SCT_REL.csv.gz                                # SNOMED CT relations
I_CNM1.csv.gz                                   # Disorder → ICD mapping
J_CNM2.csv.gz                                   # ICD → SNOMED mapping
K_CNM3.csv.gz                                   # Activity → SNOMED mapping
L_CNM4_1.csv.gz                                 # Activity → Domain mapping
L_CNM4_2.csv.gz                                 # Domain → SNOMED mapping
M_CNM5_Activity_Instance_ID.csv.gz              # Activity instance IDs
M_CNM5_Activity_Instance_ID_with_class_part1.csv.gz
M_CNM5_Activity_Instance_ID_with_class_part2.csv.gz
M_CNM5_Activity_Instance_ID_with_class_part3.csv.gz
M_CNM5_Activity_Instance_ID_with_features_part1.csv.gz
M_CNM5_Activity_Instance_ID_with_features_part2.csv.gz
M_CNM5_Activity_Instance_ID_with_features_part3.csv.gz
M_CNM5_Activity_Instance_ID_with_features_part4.csv.gz
M_CNM5_class.csv.gz                             # Disorder class lookup
N_ClusterReference1.csv.gz                      # Patient-level clusters
N_ClusterReference2.csv.gz                      # Encounter-level clusters
```

5. Place all files in a single directory, for example:
   - **Windows:** `D:\Medical Project\MyDownloads\physionet.org\MIMIC-IV-Ext-CEKG\`
   - **Linux:** `/home/user/data/MIMIC-IV-Ext-CEKG/`

> **Note:** Files are read directly as `.csv.gz` — no extraction needed.

### 5. Get a HuggingFace API Token

1. Go to [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens)
2. Click **"New token"** → select **"Read"** access → create
3. Copy the token (starts with `hf_...`)
4. **Request access** to [MedGemma](https://huggingface.co/google/medgemma-1.5-4b-it) (Google's medical LLM) — click "Request access" on the model page
5. Wait for approval (usually instant to a few hours)

> The system automatically falls back to **Qwen 7B** (`Qwen/Qwen2.5-7B-Instruct`) if MedGemma is unavailable, so you can start using it immediately.

### 6. Configure Environment Variables

Copy the example file and edit it:

**Windows (PowerShell):**
```powershell
Copy-Item .env.example .env
notepad .env
```

**Linux / macOS:**
```bash
cp .env.example .env
nano .env    # or your preferred editor
```

Edit the `.env` file with your actual values:

```dotenv
# ============================================================
# REQUIRED — You must set these
# ============================================================

# Path to the folder containing the 24 MIMIC .csv.gz files
MIMIC_DATA_ROOT=D:\Medical Project\MyDownloads\physionet.org\MIMIC-IV-Ext-CEKG

# Your HuggingFace API token
HF_TOKEN=hf_YOUR_TOKEN_HERE

# ChromaDB index storage (will be created automatically)
CHROMA_PERSIST_DIR=D:\Medical Project\MyDownloads\physionet.org\chroma_index

# LlamaIndex storage (will be created automatically)
LLAMA_INDEX_STORAGE_DIR=D:\Medical Project\MyDownloads\physionet.org\llama_index_storage

# ============================================================
# OPTIONAL — Defaults work for most setups
# ============================================================

# LLM model selection
MEDGEMMA_MODEL_ID=google/medgemma-1.5-4b-it
FALLBACK_MODEL_ID=Qwen/Qwen2.5-7B-Instruct
LLM_BACKEND=api

# Device: "cuda" for GPU, "cpu" for CPU-only
TORCH_DEVICE=cpu

# API server
API_HOST=0.0.0.0
API_PORT=8000

# MCP server
MCP_SERVER_HOST=localhost
MCP_SERVER_PORT=8765

# Redis (optional — system works without it)
REDIS_URL=redis://localhost:6379/0

# Pipeline tuning
CONFIDENCE_HITL_THRESHOLD=0.75
SPECIFICITY_MIN_SCORE=0.70
MAX_REFLECTION_ITERATIONS=3

# Auth
AUTH_BACKEND=memory
REQUIRE_AUTH=false
```

**Linux/macOS path example:**
```dotenv
MIMIC_DATA_ROOT=/home/user/data/MIMIC-IV-Ext-CEKG
CHROMA_PERSIST_DIR=/home/user/data/chroma_index
LLAMA_INDEX_STORAGE_DIR=/home/user/data/llama_index_storage
```

### 7. Build the ChromaDB Vector Index

On first run, the system automatically indexes the MIMIC-IV data into ChromaDB collections. This happens when you start the server for the first time.

To verify your data paths are correct before starting:

```bash
python data/config.py
```

Expected output:
```
✓ All 24 CEKG tables + 11 CDM files found.

MIMIC root: D:\Medical Project\MyDownloads\physionet.org\MIMIC-IV-Ext-CEKG
CDM root:   ...
```

> If files are missing, double-check that `MIMIC_DATA_ROOT` in your `.env` points to the correct folder.

### 8. Install Optional System Tools

These are only needed for specific features:

**FFmpeg** (audio/video processing):
```bash
# Windows (winget)
winget install FFmpeg

# macOS
brew install ffmpeg

# Ubuntu/Debian
sudo apt install ffmpeg
```

**Tesseract OCR** (image text extraction):
```bash
# Windows — download installer from:
# https://github.com/UB-Mannheim/tesseract/wiki

# macOS
brew install tesseract

# Ubuntu/Debian
sudo apt install tesseract-ocr
```

**Redis** (caching — optional, system falls back to in-memory dict):
```bash
# Windows — download from https://github.com/microsoftarchive/redis/releases
# Or use WSL/Docker

# macOS
brew install redis && brew services start redis

# Ubuntu/Debian
sudo apt install redis-server && sudo systemctl start redis
```

### 9. Clone External Dependency Repos (Optional)

The system integrates with 11 external open-source repositories that provide advanced capabilities. These are **optional** — the system gracefully degrades without them.

```bash
# Create the deps directory
mkdir deps
cd deps

# Memory systems
git clone https://github.com/memodb-io/memos.git MemOS
git clone https://github.com/Doraemonzzz/memvid.git memvid
git clone https://github.com/GithuBarry/OpenMemory.git OpenMemory
git clone https://github.com/jasonjiajs/SimpleMem.git SimpleMem

# Agent frameworks
git clone https://github.com/JetBrains-Research/AgentKit.git AgentKit

# Medical tools
git clone https://github.com/Ahmad-Saleem/medical-mcp.git medical-mcp
git clone https://github.com/nicholasgasior/pixels.git pixels
git clone https://github.com/DanielB0worworworworworworworMing/OpenBiomedVid.git OpenBiomedVid
git clone https://github.com/X-PLUG/mPLUG-DocOwl.git mPLUG-DocOwl

# Reasoning & contracts
git clone https://github.com/kyegomez/Awesome-Agentic-Reasoning.git Awesome-Agentic-Reasoning
git clone https://github.com/patchwork-hub/OpenSpec.git OpenSpec

cd ..
```

> Each adapter in `integrations/adapters/` tries to import from the corresponding `deps/` folder. If a repo is missing, the adapter returns a fallback response.

---

## Running the Application

### Local Development

Make sure your virtual environment is activated and `.env` is configured, then:

```bash
# Start the FastAPI server with hot-reload
uvicorn api.main:app --host 0.0.0.0 --port 8000 --reload
```

**Expected startup output:**
```
api_startup
mcp_server_started             pid=... port=8765
db_engine_created              backend=sqlite url=sqlite+aiosqlite:///data/medical_ai.db
db_tables_created              tables=26
database_initialized
mimic_loader_init              status=all_paths_valid tables=24
embed_model_loading
embed_model_ready
llm_loaded                     backend=api model=google/medgemma-1.5-4b-it
bootstrap_complete             providers=['llm', 'auth', 'hitl_queue', 'vector_store']
Application startup complete.
```

> **First run** takes 30–60 seconds as it loads the embedding model (`all-MiniLM-L6-v2`) and creates the SQLite database with 26 tables.

### Accessing the Frontend

Once the server is running, open your browser:

| URL | What It Is |
|-----|-----------|
| **http://localhost:8000/chat** | Main chat application (sign in, chat, uploads, analytics) |
| **http://localhost:8000/health** | Health check endpoint (JSON) |
| **http://localhost:8000/docs** | Interactive Swagger API documentation |
| **http://localhost:8000/redoc** | ReDoc API documentation |

### Starting the HITL Dashboard

In a **separate terminal** (with the venv activated):

```bash
streamlit run hitl/dashboard.py --server.port 8501
```

Open **http://localhost:8501** to access the physician review dashboard.

### Docker Deployment (Production)

For production deployment with PostgreSQL, Redis, and ChromaDB as separate services:

```bash
# Build and start all 6 services
docker compose up --build -d

# Check service status
docker compose ps

# View API logs
docker compose logs -f api

# Stop all services
docker compose down
```

**Docker Compose services:**

| Service | Port | Purpose |
|---------|------|---------|
| `api` | 8000 | FastAPI REST/WebSocket API |
| `hitl-dashboard` | 8501 | Streamlit physician review UI |
| `mcp-server` | 8765 | Model Context Protocol server |
| `postgres` | 5432 | PostgreSQL 16 database |
| `redis` | 6379 | Redis 7 caching + working memory |
| `chromadb` | 8100 | ChromaDB vector store |

**Docker environment overrides** (automatically set in `docker-compose.yml`):
- `DATABASE_URL` → PostgreSQL connection
- `AUTH_BACKEND` → `db` (persistent auth)
- `CHROMA_MODE` → `client` (connects to ChromaDB service)
- `RATE_LIMIT_STORAGE` → `redis`

> You still need to set `HF_TOKEN` and `MIMIC_DATA_ROOT` in your `.env` file before running Docker.

---

## Connecting the Data Sources

### MIMIC-IV-Ext-CEKG CSV Files

The 24 compressed CSV files are read directly by `data/mimic_loader.py`. The connection is configured via:

```dotenv
# .env
MIMIC_DATA_ROOT=/path/to/MIMIC-IV-Ext-CEKG
```

The loader validates all 24 file paths at startup and logs `mimic_loader_init status=all_paths_valid tables=24`. If any are missing, it still starts but logs warnings.

### ChromaDB Vector Store

**Local mode** (default for development):
```dotenv
CHROMA_MODE=persistent
CHROMA_PERSIST_DIR=/path/to/chroma_index
```

ChromaDB creates 6 collections on first indexing:
- `mimic_events` — patient event timelines
- `mimic_entities` — clinical entities and attributes
- `mimic_icd` — ICD code mappings
- `mimic_snomed` — SNOMED CT concepts
- `mimic_disorders` — disorder classifications
- `mimic_eventlog` — event log entries

**Client mode** (Docker/production — connects to a remote ChromaDB server):
```dotenv
CHROMA_MODE=client
CHROMA_HOST=chromadb     # Docker service name or IP
CHROMA_PORT=8000
```

### Redis (Optional)

Redis is used for working memory, rate limiting, and caching. **It is completely optional** — the system automatically falls back to an in-memory Python dict.

```dotenv
REDIS_URL=redis://localhost:6379/0
```

If Redis is not running, you'll see this harmless warning on startup:
```
working_memory_redis_fallback  reason='Redis unavailable – using in-process dict'
```

### PostgreSQL (Production)

SQLite is used by default for development. For production, configure PostgreSQL:

```dotenv
DATABASE_URL=postgresql+asyncpg://user:password@localhost:5432/medical_ai
```

The database schema (26 tables) is created automatically on first startup.

---

## How to Use the System

### Registering an Account

1. Open **http://localhost:8000/chat**
2. Click **"Sign Up"** on the login page
3. Choose your role:
   - **User / Clinician** — for asking clinical questions
   - **Doctor / Physician** — for HITL review access (requires license number)
4. Fill in the registration form and submit
5. Log in with your credentials

> **Tip:** If `REQUIRE_AUTH=false` (default), you can use the system without logging in.

### Asking Clinical Questions

1. Navigate to the **Patient Chat** page
2. Type a medical question, for example:
   - *"What is sepsis and how is it treated?"*
   - *"Explain the differential diagnosis for chest pain"*
   - *"What are the ICD-10 codes for hypertension?"*
3. The system processes your query through the 10-node clinical pipeline:
   - Input safety check → MIMIC-IV context retrieval → Abductive reasoning → Specialist dispatch → MCP enrichment → LLM synthesis → Self-reflection → HITL check → Output guardrails → Delivery
4. The response includes:
   - Clinical answer with medical disclaimers
   - Source citations (ICD-10, SNOMED CT codes)
   - Confidence score
   - Full reasoning trace (expandable)

### Uploading Medical Files

Navigate to the **Uploads** page to analyze medical files:

| Upload Type | Accepted Formats | Max Size | What It Does |
|-------------|-----------------|----------|-------------|
| **Medical Image** | JPEG, PNG, DICOM | 20 MB | Image analysis, DICOM metadata extraction, OCR text extraction |
| **Audio** | WAV, MP3, FLAC, OGG | 50 MB | Speech-to-text transcription via Whisper |
| **Video** | MP4, WEBM, MOV, AVI | 100 MB | Frame extraction and biomedical video QA |
| **Wearable Data** | CSV, JSON | 10 MB | HRV, EDA, SpO2 analysis and trend detection |

### Doctor Portal & HITL Review

If you signed up as a **Doctor/Physician**:

1. Go to the **Doctor Portal** page
2. View AI responses flagged for review (confidence < 0.75)
3. Review the AI's reasoning trace and hypotheses
4. **Approve**, **modify**, or **reject** the response
5. Your feedback feeds into the RL learning loop

### Analytics Dashboard

The **Analytics** page shows:
- **Knowledge Gaps** — topics where the system has low confidence
- **Coverage Reports** — clinical domain coverage statistics
- **Domain Statistics** — query distribution across specialties

---

## 12-Layer Agent System

| Layer | Agent | Responsibility |
|:-----:|-------|----------------|
| L1 | `LearningAgent` | MedGemma / Qwen LLM inference with circuit breaker |
| L2 | `HumanInLoopAgent` | Confidence-gated physician escalation (threshold configurable) |
| L3 | `MultiAgentCoordinator` | Parallel specialist dispatch (Cardiology, Nephrology, Hematology, ICU) |
| L4 | `EnvironmentStateAgent` | Patient timeline reconstruction from EventLog |
| L5 | `DecisionMakerAgent` | Query complexity scoring → response depth (brief / standard / detailed) |
| L6 | `AbductiveReasoningAgent` | Hypothesis generation from Causal Net Model (CNM) |
| L7 | `RLFeedbackAgent` | REINFORCE policy gradient quality scoring from user feedback |
| L8 | `OntologyAgent` | SNOMED CT / ICD code mapping |
| L9 | `DialogueContextAgent` | Cross-session continuity and context carry-over |
| L10 | `ParallelTaskAgent` | DAG-based task decomposition for complex queries |
| L11 | `DialogueManagerAgent` | Turn management, response formatting, conversation flow |
| L12 | `P2PMeshAgent` | Direct agent-to-agent messaging for collaborative reasoning |

### Specialist Agents

| Specialist | Domain | ICD Range |
|------------|--------|-----------|
| `CardiologyAgent` | Cardiac conditions | I00–I52, SNOMED cardiac |
| `NephrologyAgent` | Renal conditions | N00–N49 |
| `HematologyAgent` | Blood disorders | D50–D89, C81–C95 |
| `ICUAgent` | Critical care, sepsis, ventilation | — |

---

## 10-Node Clinical Pipeline

The pipeline is a **LangGraph `StateGraph`** that processes every clinical query through 10 deterministic nodes:

```
input_guard ──► context_retrieval ──► abductive_reasoning ──► specialist_dispatch
                                                                      │
deliver ◄── output_guard ◄── hitl_check ◄── self_reflection ◄── synthesis ◄── mcp_enrichment
```

| Node | What It Does |
|------|--------------|
| **input_guard** | PHI anonymization, unsafe query blocking, intent & modality classification |
| **context_retrieval** | Hybrid BM25 + vector search across ChromaDB, episodic memory, dialogue history |
| **abductive_reasoning** | Generates ranked hypotheses from retrieved context using CNM patterns |
| **specialist_dispatch** | Routes to domain specialists (Cardiology, Nephrology, etc.) in parallel |
| **mcp_enrichment** | Queries MCP server for MIMIC-IV clinical data (EventLog, ICD, SNOMED) |
| **synthesis** | Merges specialist results + context + hypotheses → coherent clinical response |
| **self_reflection** | Validates reasoning quality; re-runs synthesis up to 3× if quality < threshold |
| **hitl_check** | Flags low-confidence responses (< 0.75) for physician review |
| **output_guard** | Citation validation, drug audit, specificity scoring, disclaimer injection, PII sweep |
| **deliver** | Formats final response with trace ID, confidence, and audit trail |

### GraphState Fields

The pipeline state carries: `raw_query`, `session_id`, `patient_id`, `trace_id`, `safe`, `anonymized_query`, `intent`, `dialogue_history`, `environment_timeline`, `ontology_codes`, `context_analysis`, `specialist_results`, `mcp_data`, `response`, `confidence`, `reasoning`, `hypotheses`, `reflection_iterations`, `reflection_passed`, `requires_physician_review`, `output_valid`, `output_issues`, `explainability_report`, `recommendations`, `knowledge_gaps`, `final_response`, `node_trace`.

---

## Tech Stack

| Layer | Technologies |
|-------|-------------|
| **LLM** | MedGemma 4B, Qwen 7B (fallback), HuggingFace Inference API |
| **Orchestration** | LangGraph, LangChain |
| **Vector Store** | ChromaDB, FAISS, LlamaIndex (BM25 + embedding hybrid) |
| **Embeddings** | sentence-transformers, HuggingFace embeddings |
| **API** | FastAPI, Uvicorn, Pydantic v2, WebSocket, SSE |
| **Database** | SQLite (dev) / PostgreSQL 16 (prod), SQLAlchemy 2.0, Alembic |
| **Caching** | Redis 7 (with in-memory dict fallback) |
| **Multimodal** | OpenAI Whisper, Pillow, OpenCV, moviepy, pydicom, pytesseract |
| **Auth** | HMAC-SHA256 JWT-like tokens, RBAC |
| **HITL** | Streamlit |
| **Deployment** | Docker, Docker Compose |
| **Testing** | pytest, pytest-asyncio |
| **Linting** | Ruff (line-length 100, target py311) |

---

## Project Structure

```
medical_ai_assistant/
├── agents/                     # 12-layer agent system
│   ├── base_agent.py           # BaseAgent, AgentMessage base classes
│   ├── orchestrator.py         # L1 LearningAgent, L2 HumanInLoopAgent, Orchestrator
│   ├── context_analysis.py     # Context analysis engine (PRO + wearable patterns)
│   ├── decision_maker.py       # L5 DecisionMakerAgent — query complexity scoring
│   ├── dialogue_context.py     # L9 DialogueContextAgent — cross-session continuity
│   ├── dialogue_manager.py     # L11 DialogueManagerAgent — turn management
│   ├── environment_state.py    # L4 EnvironmentStateAgent — patient timeline
│   ├── explainability.py       # Explainability engine — audit trail reports
│   ├── knowledge_gap_detector.py # Knowledge gap detection & recording
│   ├── ontology.py             # L8 OntologyAgent — SNOMED/ICD mapping
│   ├── p2p_mesh.py             # L12 P2PMeshAgent — agent-to-agent messaging
│   ├── parallel_task.py        # L10 ParallelTaskAgent — DAG task decomposition
│   ├── reasoning.py            # L6 AbductiveReasoningAgent — hypothesis generation
│   ├── recommendation_engine.py# Clinical recommendation engine
│   ├── rl_agent.py             # L7 RLFeedbackAgent — REINFORCE policy updates
│   └── specialists/            # Domain specialist agents
│       ├── coordinator.py      # L3 MultiAgentCoordinator
│       ├── cardiology.py       # CardiologyAgent
│       ├── nephrology.py       # NephrologyAgent
│       ├── hematology.py       # HematologyAgent
│       └── icu.py              # ICUAgent
├── api/                        # FastAPI REST/WebSocket API
│   ├── main.py                 # App factory, middleware, lifespan
│   ├── schemas.py              # Pydantic request/response models
│   └── routes/
│       ├── auth.py             # Registration, login, token refresh, RBAC
│       ├── chat.py             # Chat, streaming, WebSocket, HITL queue
│       ├── health.py           # Health check, resilience metrics
│       ├── patients.py         # ABHA patient management, consent, records
│       ├── upload.py           # Multimodal file upload (image/audio/video/wearable)
│       └── analytics.py        # Knowledge gaps, coverage, domain stats
├── core/                       # Core infrastructure
│   ├── config.py               # All configuration from .env
│   ├── model.py                # LLM loading, circuit breaker, concurrency limiter
│   ├── guardrails.py           # Input/output safety guardrails
│   ├── bootstrap.py            # Provider registry bootstrapping
│   ├── providers.py            # Swappable backend abstractions (LLM, auth, HITL, vector)
│   ├── auth.py                 # Authentication backend
│   ├── adapters.py             # Backend adapters
│   ├── resilience.py           # Circuit breaker, semaphore patterns
│   └── abha_manager.py         # ABHA ID management
├── graphs/                     # LangGraph state machines
│   ├── clinical_graph.py       # 10-node clinical reasoning pipeline
│   └── specialist_graph.py     # Specialist-specific graph
├── memory/                     # Tiered memory system
│   ├── memory_os.py            # MemoryOS — unified memory orchestration
│   ├── working_memory.py       # Redis-backed (dict fallback) working memory
│   ├── episodic_memory.py      # JSONL file-based per-session memory
│   └── semantic_memory.py      # ChromaDB + BM25 hybrid search
├── multimodal/                 # Multimodal processors
│   ├── image_processor.py      # Medical image analysis (Pillow, OpenCV, DICOM)
│   ├── audio_processor.py      # Audio/speech processing (Whisper)
│   ├── video_processor.py      # Video analysis (moviepy, ffmpeg)
│   └── wearable_processor.py   # Wearable device data processing
├── mcp/                        # Model Context Protocol server
│   ├── server.py               # MCP server (port 8765)
│   ├── client.py               # MCP client for agent communication
│   └── tools.py                # 8 MIMIC-IV-Ext-CEKG query tools
├── data/                       # Data layer
│   ├── mimic_loader.py         # MIMIC-IV-Ext-CEKG CSV loader (24 tables)
│   ├── indexer.py              # ChromaDB + LlamaIndex indexer
│   ├── schema.py               # Pydantic schemas for MIMIC tables
│   ├── config.py               # Data path configuration
│   ├── _episodes/              # Episodic memory JSONL storage
│   ├── abha/                   # ABHA patient data
│   ├── knowledge_gaps/         # Knowledge gap records
│   └── uploads/                # File upload storage
├── db/                         # Database layer
│   ├── engine.py               # SQLAlchemy async engine (SQLite / PostgreSQL)
│   ├── models.py               # 28 ORM tables across 6 domains
│   ├── repositories.py         # Data access layer
│   └── migrations/             # Alembic migrations
├── hitl/                       # Human-in-the-Loop
│   └── dashboard.py            # Streamlit physician review UI (port 8501)
├── integrations/               # External integrations
│   └── ehr_fhir.py             # EHR / FHIR connector
├── specs/                      # Agent specifications
│   └── agent_contracts.yaml    # OpenSpec-style behaviour contracts for all agents
├── tests/                      # Test suite (158 tests)
│   ├── test_agents.py          # Agent unit tests
│   ├── test_data_loader.py     # MIMIC data loader tests
│   ├── test_database.py        # Database schema/model tests
│   ├── test_guardrails.py      # Guardrail tests
│   ├── test_mcp_llm.py         # MCP & LLM integration tests
│   ├── test_memory_integration.py # Memory tier tests
│   ├── test_providers.py       # Provider registry tests
│   ├── test_phase4.py          # Phase 4 feature tests
│   ├── test_phase5.py          # Phase 5 feature tests
│   ├── test_features.py        # Feature tests
│   ├── test_e2e.py             # End-to-end tests
│   └── integration_test.py     # Full integration test
├── frontend/
│   └── index.html              # Single-page app (Chat, Doctor Portal, Uploads, Analytics)
├── docs/                       # Documentation
├── Dockerfile                  # Production container image
├── docker-compose.yml          # Multi-service deployment
├── pyproject.toml              # Project metadata & tool config
├── requirements.txt            # Python dependencies
├── alembic.ini                 # Database migration config
├── .env.example                # Environment variable template
└── .gitignore
```

---

---

## API Reference

### Authentication

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/auth/register` | Register a new user (clinician / physician) |
| `POST` | `/auth/login` | Login and receive access + refresh tokens |
| `POST` | `/auth/refresh` | Refresh an access token |
| `GET` | `/auth/me` | Get current user info |
| `GET` | `/auth/permissions` | List current user's permissions |
| `POST` | `/auth/elevate-role` | Elevate user role (admin only) |

### Chat & Clinical Reasoning

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/chat` | Submit a clinical query (returns full pipeline result) |
| `GET` | `/chat/stream` | Stream response via Server-Sent Events |
| `WebSocket` | `/ws` | Real-time bidirectional chat |
| `GET` | `/sessions` | List chat sessions |

### HITL (Human-in-the-Loop)

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/hitl/queue` | Get pending physician review queue |
| `POST` | `/hitl/review/{trace_id}` | Submit physician review for a flagged response |

### Patient Management

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/patients` | Register a patient (ABHA ID) |
| `GET` | `/patients/{abha_id}` | Get patient details |
| `GET` | `/patients/{abha_id}/summary` | Get patient summary |
| `GET` | `/patients/{abha_id}/records` | List patient health records |
| `POST` | `/patients/{abha_id}/records` | Add a health record |
| `POST` | `/patients/{abha_id}/consent` | Manage patient consent |
| `GET` | `/patients/search/query` | Search patients |

### File Upload

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/upload/image` | Upload medical image for analysis |
| `POST` | `/upload/audio` | Upload audio for transcription (Whisper) |
| `POST` | `/upload/video` | Upload video for analysis |
| `POST` | `/upload/wearable` | Upload wearable device data |

### Analytics

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/analytics/knowledge-gaps` | Knowledge gap summary |
| `GET` | `/analytics/coverage` | Coverage report |
| `GET` | `/analytics/domain-stats` | Domain statistics |

### Health

| Method | Endpoint | Description |
|--------|----------|-------------|
| `GET` | `/health` | System health check (agents loaded, graph backend) |
| `GET` | `/health/resilience` | Circuit breaker + concurrency metrics |

### Key Request/Response Models

**ChatRequest:**
```json
{
  "query": "What are the cardiac risks for this patient?",
  "session_id": "optional-uuid",
  "patient_id": "optional-patient-id"
}
```

**ChatResponse:**
```json
{
  "trace_id": "uuid",
  "session_id": "uuid",
  "response": "Clinical response text...",
  "confidence": 0.87,
  "requires_physician_review": false,
  "intent": "clinical_query",
  "node_trace": ["input_guard", "context_retrieval", "..."],
  "hypotheses": ["..."],
  "specialist_results": {},
  "explainability_report": {},
  "recommendations": [],
  "knowledge_gaps": []
}
```

---

## Frontend

The frontend is a **single-page application** served at `/chat` with the following pages:

| Page | Features |
|------|----------|
| **Sign In** | Username/password login with role display |
| **User Signup** | Registration for clinicians |
| **Doctor Signup** | Registration for physicians (with license number) |
| **Patient Chat** | Conversational interface with source citations, multimodal input (voice, image, video), feedback buttons |
| **Doctor Portal** | HITL review queue, AI analysis viewer, doctor feedback submission |
| **Uploads** | Drag-and-drop file upload for images, audio, video, wearable data |
| **Analytics** | Knowledge gap visualization, coverage reports, domain statistics |

---

## Data Layer & MIMIC-IV

### MIMIC-IV-Ext-CEKG Dataset

The system uses the **MIMIC-IV-Ext-CEKG** (Clinical Event Knowledge Graph) dataset, which extends MIMIC-IV with process mining structures:

- **24 CSV tables** loaded via `data/mimic_loader.py`
- Key tables: EventLog, EntitiesAttributes, EntitiesAttributeRel, CNM1–CNM5, SCT_Node, and more
- Pydantic v2 schemas enforce data validation

### ChromaDB Collections (6)

Data is indexed into 6 ChromaDB collections with hybrid BM25 + vector search:

- Patient events and timelines
- Clinical entities and attributes
- ICD → SNOMED CT mappings
- Activity → SNOMED CT mappings
- Disorder classifications
- Causal Net Model relationships

---

## MCP Server

The **Model Context Protocol (MCP) server** runs on port 8765 and provides 8 tools for querying MIMIC-IV data:

| Tool | Description |
|------|-------------|
| `eventlog_query` | Query EventLog by patient, admission, activity, or date range |
| `patient_timeline` | Full chronological event history for a patient |
| `admission_context` | All clinical events within a single admission |
| `activity_attributes` | Clinical features for activity / Activity_Instance_ID (CNM5) |
| `disorder_icd_lookup` | Map Disorder_ID to ICD codes (CNM1) |
| `icd_snomed_mapping` | Map ICD code to SNOMED CT concepts (CNM2 + SCT_Node) |
| `activity_snomed_mapping` | Map activity name to SNOMED CT concepts (CNM3 + SCT_Node) |
| `entity_attributes` | Retrieve attributes for any entity from EntitiesAttributes |

**Endpoints:** `GET /health`, `GET /tools`, `POST /tools/{tool_name}`

---

## Memory Architecture

Three-tiered memory system with automatic paging between tiers:

| Tier | Backend | Purpose | TTL |
|------|---------|---------|-----|
| **Working Memory** | Redis (dict fallback) | Active session state, recent context | Session-scoped |
| **Episodic Memory** | JSONL files | Per-session conversation history | 90 days (configurable) |
| **Semantic Memory** | ChromaDB + BM25 | Long-term clinical knowledge, indexed MIMIC data | Persistent |

`MemoryOS` orchestrates reads/writes across all tiers, promoting frequently accessed episodic memories to semantic storage and automatically pruning stale entries.

---

## Multimodal Support

| Modality | Processor | Capabilities |
|----------|-----------|-------------|
| **Image** | Pillow, OpenCV, pydicom, pytesseract | Medical image analysis, DICOM parsing, OCR text extraction |
| **Audio** | OpenAI Whisper | Speech-to-text transcription of clinical dictations |
| **Video** | moviepy, ffmpeg | Video frame extraction and analysis |
| **Wearable** | Custom processor | Heart rate, SpO2, activity data parsing and trend analysis |

---

## Database Schema

28 ORM tables organized across 6 domains:

| Domain | Tables | Description |
|--------|--------|-------------|
| **Identity (6)** | `users`, `user_api_keys`, `user_auth_tokens`, `patients`, `patient_consents`, `patient_health_records` | User accounts, patient records, consent management |
| **Clinical (4)** | `sessions`, `conversations`, `conversation_attachments`, `wearable_readings` | Chat sessions, message history, file attachments |
| **Pipeline (6)** | `pipeline_traces`, `explainability_reports`, `clinical_recommendations`, `context_analyses`, `knowledge_gaps`, `knowledge_gap_occurrences` | Reasoning audit trail, recommendations |
| **Review (3)** | `hitl_reviews`, `rl_feedback`, `rl_policy_checkpoints` | Physician reviews, RL feedback loop |
| **Data (4)** | `ontology_cache`, `mcp_call_log`, `guardrail_events`, `audit_log` | Caching, logging, audit |
| **Infra (3)** | `working_memory_kv`, `system_config`, `ehr_connections` | System configuration, EHR links |

**Design principles:** String(36) UUIDs for SQLite compatibility, soft-delete on patients, immutable append-only audit tables, no cascading hard-deletes.

---

## Safety & Guardrails

### Input Guardrail

- **PHI Anonymization:** Detects and masks MRN, SSN, phone numbers, emails, dates, names, ABHA IDs via regex patterns
- **Unsafe Query Blocking:** Rejects harmful, non-medical, or out-of-scope queries
- **Drug Recommendation Blocking:** Prevents direct drug prescription suggestions
- **Intent Classification:** Categorizes query type (clinical_query, symptom_check, medication_info, etc.)
- **Modality Detection:** Identifies multimodal content in the request

### Output Guardrail

- **Citation Validation:** Verifies all cited sources exist in the knowledge base
- **Drug Mention Audit:** Flags any drug names in the response for physician review
- **Specificity Scoring:** Ensures response specificity >= 0.70 (configurable)
- **Disclaimer Injection:** Automatically appends medical disclaimers
- **PII Sweep:** Final pass to catch any remaining personally identifiable information

> All guardrails are rule-based and designed to be swappable with ML-based classifiers.

---

## Authentication & RBAC

| Feature | Details |
|---------|---------|
| **Token Format** | HMAC-SHA256 signed JWT-like tokens |
| **Token Types** | Access token (expiring) + Refresh token |
| **Roles** | `clinician`, `physician`, `admin`, `system` |
| **Auth Backend** | In-memory (dev) or database (prod) — configurable via `AUTH_BACKEND` |
| **Rate Limiting** | Global 60 requests/minute (slowapi), Redis-backed in production |

### Role Permissions

| Role | Permissions |
|------|------------|
| **clinician** | `chat`, `view_patients`, `view_hitl`, `view_ehr` |
| **physician** | `chat`, `view_patients`, `manage_patients`, `view_hitl`, `review_hitl`, `view_analytics`, `view_ehr` |
| **admin** | All permissions |
| **system** | All permissions |

---

## HITL Dashboard

The **Human-in-the-Loop** dashboard is a Streamlit application (port 8501) that allows physicians to:

- View responses flagged for review (confidence < threshold)
- Read the AI's reasoning trace and hypotheses
- Approve, modify, or reject AI responses
- Provide feedback that feeds into the RL learning loop (L7)

---

## Testing

```bash
# Run the full test suite
pytest tests/ -v

# Run specific test files
pytest tests/test_agents.py -v
pytest tests/test_guardrails.py -v
pytest tests/test_e2e.py -v

# Run with coverage
pytest tests/ --cov=. --cov-report=html
```

**Test suite:** 158 tests across 12 test files covering agents, guardrails, memory, MCP, providers, database, data loading, and end-to-end flows.

---

## Agent Contracts (OpenSpec)

All agents have formal behaviour specifications in `specs/agent_contracts.yaml` following the OpenSpec pattern. Each contract declares:

- **Agent ID & class** — unique identifier and implementation class
- **Description** — what the agent does
- **Inputs/Outputs** — typed parameters and return values
- **Constraints** — invariants and validation rules
- **SLA** — max latency (ms), availability target

---

## External Integrations (11 Repos)

The system integrates with 11 external open-source repositories via adapter classes in `integrations/adapters/`. Each adapter follows a graceful degradation pattern: try installed package → try `deps/` local clone → return fallback response.

| # | Repository | Adapter | Integrated Into | Purpose |
|---|-----------|---------|----------------|---------|
| 1 | [medical-mcp](https://github.com/Ahmad-Saleem/medical-mcp) | `MedicalMCPAdapter` | `mcp/server.py` | FDA drug search, PubMed literature, WHO guidelines via TypeScript MCP |
| 2 | [OpenMemory](https://github.com/GithuBarry/OpenMemory) | `OpenMemoryAdapter` | `memory/episodic_memory.py` | Long-term episodic memory with ML-powered recall |
| 3 | [MemOS](https://github.com/memodb-io/memos) | `MemOSAdapter` | `memory/memory_os.py` | ML-driven episodic → semantic memory consolidation |
| 4 | [SimpleMem](https://github.com/jasonjiajs/SimpleMem) | `SimpleMemAdapter` | `memory/semantic_memory.py` | Hybrid retrieval augmentation (BM25 + embedding) |
| 5 | [AgentKit](https://github.com/JetBrains-Research/AgentKit) | `AgentKitAdapter` | `agents/base_agent.py` | DAG-based multi-agent workflow orchestration |
| 6 | [memvid](https://github.com/Doraemonzzz/memvid) | `MemvidAdapter` | `multimodal/video_processor.py` | Video memory capsule (.mv2) storage via Rust CLI |
| 7 | [pixels](https://github.com/nicholasgasior/pixels) | `PixelsAdapter` | `multimodal/image_processor.py` | DICOM metadata extraction |
| 8 | [OpenBiomedVid](https://github.com/DanielB0worworworworworworworMing/OpenBiomedVid) | `OpenBiomedVidAdapter` | `multimodal/video_processor.py` | Biomedical video QA via Qwen2-VL |
| 9 | [mPLUG-DocOwl](https://github.com/X-PLUG/mPLUG-DocOwl) | `DocOwlAdapter` | `multimodal/image_processor.py` | Document/medical image visual QA |
| 10 | [OpenSpec](https://github.com/patchwork-hub/OpenSpec) | `OpenSpecValidator` | `specs/` | Agent contract validation via Node.js CLI |
| 11 | [Awesome-Agentic-Reasoning](https://github.com/kyegomez/Awesome-Agentic-Reasoning) | `ReasoningPatterns` | `agents/reasoning.py` | Curated catalog of 8 reasoning strategies |

> All 11 are optional. The system works fully without them — adapters return sensible fallbacks.

---

## Troubleshooting

### Common Startup Issues

| Issue | Symptom | Solution |
|-------|---------|----------|
| **MedGemma unavailable** | `llm_api_invoke_error error=` | Normal — system auto-falls back to Qwen 7B. Ensure your HF token has MedGemma access. |
| **Redis not running** | `working_memory_redis_fallback` | Harmless warning. System uses in-memory dict. Install Redis only if you need persistent caching. |
| **Missing MIMIC files** | `mimic_loader_init status=missing_paths` | Check `MIMIC_DATA_ROOT` in `.env` points to the folder with the 24 `.csv.gz` files. |
| **MCP server port conflict** | `mcp_server_failed` on port 8765 | Another process is using port 8765. Change `MCP_SERVER_PORT` in `.env` or kill the other process. |
| **CUDA out of memory** | `torch.cuda.OutOfMemoryError` | Set `TORCH_DEVICE=cpu` in `.env`, or use a smaller model. |
| **Slow first startup** | Takes 30–60s | Normal — loading embedding model and creating DB tables. Subsequent starts are faster. |
| **Import errors** | `ModuleNotFoundError` | Ensure venv is activated and `pip install -r requirements.txt` completed successfully. |
| **BM25 empty slice warning** | `RuntimeWarning: Mean of empty slice` | Harmless numpy warning when BM25 index has no documents. Will resolve after indexing. |

### Verifying the Installation

```bash
# 1. Check Python version
python --version    # Should be 3.11+

# 2. Check that all dependencies are installed
pip check

# 3. Verify MIMIC data paths
python data/config.py

# 4. Run the test suite (158 tests)
pytest tests/ -v

# 5. Start the server and check health
uvicorn api.main:app --port 8000 &
curl http://localhost:8000/health
```

### Port Reference

| Port | Service | Protocol |
|------|---------|----------|
| 8000 | FastAPI (main API + frontend) | HTTP/WebSocket/SSE |
| 8501 | Streamlit HITL Dashboard | HTTP |
| 8765 | MCP Server | HTTP |
| 5432 | PostgreSQL (Docker only) | TCP |
| 6379 | Redis (optional) | TCP |
| 8100 | ChromaDB (Docker only) | HTTP |

---

## Configuration Reference

<details>
<summary>Click to expand full configuration reference</summary>

### Core Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `MEDGEMMA_MODEL_ID` | `google/medgemma-1.5-4b-it` | Primary LLM model ID |
| `FALLBACK_MODEL_ID` | `Qwen/Qwen2.5-7B-Instruct` | Fallback LLM model ID |
| `HF_TOKEN` | — | HuggingFace API token (required) |
| `LLM_BACKEND` | `api` | LLM backend mode |
| `TORCH_DEVICE` | `cuda` | PyTorch device |

### Data Paths

| Variable | Default | Description |
|----------|---------|-------------|
| `MIMIC_DATA_ROOT` | — | MIMIC-IV-Ext-CEKG dataset path |
| `CDM_DATA_ROOT` | — | Clinical Decision Making dataset path |
| `CHROMA_PERSIST_DIR` | — | ChromaDB persistent index directory |
| `LLAMA_INDEX_STORAGE_DIR` | — | LlamaIndex vector storage directory |

### API Settings

| Variable | Default | Description |
|----------|---------|-------------|
| `API_HOST` | `0.0.0.0` | FastAPI bind address |
| `API_PORT` | `8000` | FastAPI port |
| `API_WORKERS` | `1` | Uvicorn workers |
| `REQUIRE_AUTH` | `false` | Enforce authentication |
| `RATE_LIMIT_STORAGE` | `memory` | Rate limit backend (`memory` / `redis`) |

### Pipeline Tuning

| Variable | Default | Description |
|----------|---------|-------------|
| `MAX_TOKENS_SYNTHESIS` | `1024` | Max tokens for main response |
| `MAX_TOKENS_REFLECTION` | `512` | Max tokens for reflection |
| `CONFIDENCE_HITL_THRESHOLD` | `0.75` | HITL escalation threshold |
| `SPECIFICITY_MIN_SCORE` | `0.70` | Minimum output specificity |
| `MAX_REFLECTION_ITERATIONS` | `3` | Max self-reflection loops |
| `PIPELINE_TIMEOUT_SECONDS` | `120` | Full pipeline timeout |
| `REFLECTION_TIMEOUT_SECONDS` | `30` | Self-reflection timeout |
| `TRACE_SAMPLE_RATE` | `0.1` | Pipeline trace sampling (10%) |

### Resilience

| Variable | Default | Description |
|----------|---------|-------------|
| `LLM_TIMEOUT_SECONDS` | `45` | LLM inference timeout |
| `LLM_CB_FAILURE_THRESHOLD` | `5` | Circuit breaker failure count |
| `LLM_CB_RECOVERY_SECONDS` | `30` | Circuit breaker cooldown |
| `LLM_MAX_CONCURRENT` | `8` | Max concurrent LLM calls |
| `LLM_MAX_WAITERS` | `20` | Max queued LLM callers |
| `LLM_CACHE_TTL_SECONDS` | `3600` | LLM response cache TTL |

### Memory

| Variable | Default | Description |
|----------|---------|-------------|
| `EPISODIC_TTL_DAYS` | `90` | Auto-prune old episodic memory |
| `REDIS_URL` | `redis://localhost:6379/0` | Redis connection URL |
| `REDIS_RECHECK_INTERVAL` | `60` | Redis availability re-check interval |
| `WM_FALLBACK_MAX_KEYS` | `5000` | Working memory dict max keys |

### Backend Selection

| Variable | Default | Description |
|----------|---------|-------------|
| `AUTH_BACKEND` | `memory` | Auth backend (`memory` / `db`) |
| `HITL_BACKEND` | `memory` | HITL backend (`memory` / `db`) |
| `CHROMA_MODE` | `persistent` | ChromaDB mode (`persistent` / `client`) |
| `CHROMA_HOST` | `localhost` | ChromaDB client host |
| `CHROMA_PORT` | `8000` | ChromaDB client port |

### Services

| Variable | Default | Description |
|----------|---------|-------------|
| `MCP_SERVER_HOST` | `localhost` | MCP server bind address |
| `MCP_SERVER_PORT` | `8765` | MCP server port |

</details>

---

## License

This project is licensed under the **MIT License**. See `LICENSE` for details.

---

> **Disclaimer:** This system is designed for clinical decision support and research purposes only. It is not a substitute for professional medical judgment. All AI-generated responses should be reviewed by qualified healthcare professionals before clinical use.
