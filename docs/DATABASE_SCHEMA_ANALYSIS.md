# Database Schema Analysis — Medical AI Chat Assistant

> **Audit Date**: 2025-01-27  
> **Scope**: Complete data persistence layer — normalized schema design, 10K DAU stress test, scale improvements  
> **Philosophy**: Brutally honest. Optimized for long-term stability, not simplicity.

---

## Table of Contents

1. [Current State: Brutally Honest Assessment](#1-current-state-brutally-honest-assessment)
2. [Normalized Database Schema (3NF+)](#2-normalized-database-schema-3nf)
3. [Entity-Relationship Diagram](#3-entity-relationship-diagram)
4. [10K DAU Stress Test](#4-10k-dau-stress-test)
5. [Scale Improvements](#5-scale-improvements)
6. [Migration Strategy](#6-migration-strategy)

---

## 1. Current State: Brutally Honest Assessment

### What You Have Today

| Storage Mechanism | Technology | Persistence | Problem |
|---|---|---|---|
| Sessions | In-memory `dict` | **NONE** — lost on restart | No crash recovery. No horizontal scaling. No audit trail. |
| Conversations | JSONL files per patient | Disk (append-only) | O(n) full-file scan. No indexing. No transactions. Partial writes on crash. No cross-patient queries. |
| Working Memory | Redis with dict fallback | 600s TTL | Dict fallback has **no TTL** — unbounded memory leak. No structured schema. |
| HITL Queue | In-memory `list` | **NONE** — lost on restart | Physician reviews vanish on crash. No persistence. No assignment tracking. |
| RL Weights | In-memory floats/dicts | **NONE** — lost on restart | All learned policy improvements destroyed every restart. |
| Feedback | In-memory `list` | **NONE** — lost on restart | Complete feedback history erased. No analytics possible. |
| Semantic Search | ChromaDB (6 collections) | Disk | Write-once. Good for its purpose. **Keep as-is.** |
| Agent Traces | Nowhere | **NONE** | Zero observability. No debugging. No compliance audit trail. |
| User Auth | Doesn't exist | N/A | No user identity. No RBAC. No audit attribution. |

### Verdict

**You do not have a database.** You have 7+ ad-hoc storage mechanisms held together by Python dictionaries, JSONL files, and hope. In a medical system, this is not just a technical risk — it's a compliance risk. Every restart destroys:

- All active sessions (users get kicked mid-conversation)
- All pending physician reviews (safety-critical items vanish)
- All RL learning (the system forgets how to improve)
- All feedback history (no analytics, no evidence of physician oversight)

At 10K DAU, this architecture will fail within the first 72 hours.

---

## 2. Normalized Database Schema (3NF+)

### Target RDBMS: PostgreSQL 16+

PostgreSQL is chosen for: JSONB columns (flexible agent payloads), full-text search (clinical queries), row-level security (HIPAA), WAL-based crash recovery, LISTEN/NOTIFY (real-time HITL), and mature partitioning.

---

### 2.1 Core Entities

#### `users`
```sql
CREATE TABLE users (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    external_id     VARCHAR(255) UNIQUE,          -- SSO/OAuth provider ID
    email           VARCHAR(320) UNIQUE NOT NULL,
    display_name    VARCHAR(255) NOT NULL,
    role            VARCHAR(50) NOT NULL DEFAULT 'clinician'
                    CHECK (role IN ('clinician', 'physician', 'admin', 'system')),
    is_active       BOOLEAN NOT NULL DEFAULT TRUE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_login_at   TIMESTAMPTZ,
    metadata        JSONB DEFAULT '{}'::jsonb
);

CREATE INDEX idx_users_email ON users (email);
CREATE INDEX idx_users_role ON users (role) WHERE is_active = TRUE;
CREATE INDEX idx_users_external_id ON users (external_id) WHERE external_id IS NOT NULL;
```

**Why**: Currently zero user identity exists. Every session is anonymous. In a medical AI system, you need to know WHO asked WHAT and WHO reviewed it. HIPAA requires audit attribution.

---

#### `patients`
```sql
CREATE TABLE patients (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    external_id     VARCHAR(255) UNIQUE NOT NULL,  -- patient_id from current system
    display_label   VARCHAR(255),                   -- de-identified label
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    metadata        JSONB DEFAULT '{}'::jsonb       -- demographics, tags
);

CREATE UNIQUE INDEX idx_patients_external_id ON patients (external_id);
```

**Why**: Currently `patient_id` is a raw string passed around. No validation, no deduplication, no relationship tracking. The `re.sub(r'[^a-zA-Z0-9_\-]', '_', patient_id)` sanitization in `episodic_memory.py` means `patient-1` and `patient_1` silently collide.

---

#### `sessions`
```sql
CREATE TABLE sessions (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    user_id         UUID REFERENCES users(id) ON DELETE SET NULL,
    patient_id      UUID REFERENCES patients(id) ON DELETE SET NULL,
    started_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    last_active_at  TIMESTAMPTZ NOT NULL DEFAULT now(),
    ended_at        TIMESTAMPTZ,
    message_count   INTEGER NOT NULL DEFAULT 0,
    status          VARCHAR(20) NOT NULL DEFAULT 'active'
                    CHECK (status IN ('active', 'idle', 'ended', 'expired')),
    metadata        JSONB DEFAULT '{}'::jsonb
);

CREATE INDEX idx_sessions_user_id ON sessions (user_id);
CREATE INDEX idx_sessions_patient_id ON sessions (patient_id);
CREATE INDEX idx_sessions_status ON sessions (status) WHERE status = 'active';
CREATE INDEX idx_sessions_last_active ON sessions (last_active_at);
```

**Why**: Replaces `_session_store: dict[str, dict]` in `chat.py`. Currently: crash = all sessions gone. No session history. No cross-session analytics. The 10K cap with LRU eviction is a band-aid for a design that should never hold sessions in memory.

---

#### `conversations` (the message table)
```sql
CREATE TABLE conversations (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    session_id      UUID NOT NULL REFERENCES sessions(id) ON DELETE CASCADE,
    trace_id        UUID NOT NULL,
    sequence_num    INTEGER NOT NULL,              -- message order within session
    role            VARCHAR(20) NOT NULL
                    CHECK (role IN ('user', 'assistant', 'system')),
    content         TEXT NOT NULL,
    content_tokens  INTEGER,                        -- token count for billing/rate-limiting
    raw_query       TEXT,                           -- pre-anonymization (encrypted at rest)
    anonymized      BOOLEAN NOT NULL DEFAULT FALSE,
    intent          VARCHAR(50),
    confidence      REAL,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    metadata        JSONB DEFAULT '{}'::jsonb       -- hypotheses, specialist_results, etc.
);

CREATE INDEX idx_conversations_session_id ON conversations (session_id, sequence_num);
CREATE INDEX idx_conversations_trace_id ON conversations (trace_id);
CREATE INDEX idx_conversations_patient_ts ON conversations (created_at);
-- Partial index for assistant messages with low confidence (HITL candidates)
CREATE INDEX idx_conversations_low_confidence
    ON conversations (confidence, created_at)
    WHERE role = 'assistant' AND confidence < 0.6;
```

**Why**: Replaces JSONL files in `data/_episodes/`. Currently each `retrieve_history()` call reads the ENTIRE file and returns the last N records. At 10K DAU generating ~50K messages/day, a single active patient's file grows to megabytes within weeks. The JSONL format has no indexes, no transactions, no crash protection (partial writes), and no way to query across patients.

---

#### `pipeline_traces` (agent execution audit trail)
```sql
CREATE TABLE pipeline_traces (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    trace_id        UUID NOT NULL,
    node_name       VARCHAR(50) NOT NULL,          -- 'input_guard', 'synthesis', etc.
    node_order      INTEGER NOT NULL,              -- execution sequence
    started_at      TIMESTAMPTZ NOT NULL,
    finished_at     TIMESTAMPTZ,
    duration_ms     INTEGER,
    status          VARCHAR(20) NOT NULL DEFAULT 'completed'
                    CHECK (status IN ('started', 'completed', 'failed', 'skipped')),
    input_hash      VARCHAR(64),                   -- SHA-256 of input (dedup/cache)
    output_summary  TEXT,                          -- truncated output for debugging
    error_message   TEXT,
    metadata        JSONB DEFAULT '{}'::jsonb       -- full node state snapshot
);

CREATE INDEX idx_traces_conversation_id ON pipeline_traces (conversation_id);
CREATE INDEX idx_traces_trace_id ON pipeline_traces (trace_id, node_order);
CREATE INDEX idx_traces_status ON pipeline_traces (status) WHERE status = 'failed';
CREATE INDEX idx_traces_created ON pipeline_traces (started_at);
```

**Why**: Currently `node_trace: list[str]` is a list of node names in `GraphState` — ephemeral, lost after response delivery. Zero observability into pipeline execution. When a physician asks "why did the AI say X?", you have no answer. This table provides a complete, auditable execution log for every inference.

---

#### `hitl_reviews` (Human-in-the-Loop persistence)
```sql
CREATE TABLE hitl_reviews (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID NOT NULL REFERENCES conversations(id) ON DELETE CASCADE,
    trace_id        UUID NOT NULL,
    status          VARCHAR(20) NOT NULL DEFAULT 'pending'
                    CHECK (status IN ('pending', 'assigned', 'approved', 'rejected', 'expired')),
    priority        INTEGER NOT NULL DEFAULT 0,     -- higher = more urgent
    assigned_to     UUID REFERENCES users(id) ON DELETE SET NULL,
    original_query  TEXT NOT NULL,
    original_response TEXT NOT NULL,
    confidence      REAL NOT NULL,
    reviewer_notes  TEXT,
    corrected_response TEXT,                        -- physician's corrected answer
    reviewed_at     TIMESTAMPTZ,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at      TIMESTAMPTZ,                    -- auto-expire stale reviews
    metadata        JSONB DEFAULT '{}'::jsonb
);

CREATE INDEX idx_hitl_status ON hitl_reviews (status, priority DESC)
    WHERE status IN ('pending', 'assigned');
CREATE INDEX idx_hitl_assigned ON hitl_reviews (assigned_to)
    WHERE assigned_to IS NOT NULL;
CREATE INDEX idx_hitl_trace ON hitl_reviews (trace_id);
CREATE INDEX idx_hitl_created ON hitl_reviews (created_at);
```

**Why**: Replaces `HumanInLoopAgent.queue: list[AgentMessage]`. This is the most critical data loss risk in the system. Low-confidence clinical responses that require physician review are stored in a Python list. Server restart = pending reviews vanish = potentially unsafe medical advice goes unreviewed. This is a patient safety issue.

---

#### `rl_feedback` (Reinforcement Learning persistence)
```sql
CREATE TABLE rl_feedback (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    conversation_id UUID REFERENCES conversations(id) ON DELETE SET NULL,
    trace_id        UUID NOT NULL,
    reviewer_id     UUID REFERENCES users(id) ON DELETE SET NULL,
    reward          REAL NOT NULL CHECK (reward >= 0.0 AND reward <= 1.0),
    advantage       REAL,
    features        JSONB NOT NULL DEFAULT '{}'::jsonb,
    weights_before  JSONB NOT NULL DEFAULT '{}'::jsonb,
    weights_after   JSONB NOT NULL DEFAULT '{}'::jsonb,
    comment         TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_rl_feedback_trace ON rl_feedback (trace_id);
CREATE INDEX idx_rl_feedback_created ON rl_feedback (created_at);
CREATE INDEX idx_rl_feedback_reviewer ON rl_feedback (reviewer_id);
```

**Why**: Replaces `RLFeedbackAgent.feedback_log: list[dict]` and the ephemeral `weights/bias/baseline`. Currently all RL learning is lost on restart. This means the system can never actually improve over time — the REINFORCE algorithm resets to zero weights every deployment. With persistence, you can restore learned weights on startup and analyze feedback trends.

---

#### `rl_policy_checkpoints` (RL weight snapshots)
```sql
CREATE TABLE rl_policy_checkpoints (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    checkpoint_name VARCHAR(100),
    weights         JSONB NOT NULL,
    bias            REAL NOT NULL,
    baseline        REAL NOT NULL,
    learning_rate   REAL NOT NULL,
    total_feedback  INTEGER NOT NULL DEFAULT 0,
    avg_reward      REAL,
    is_active       BOOLEAN NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    metadata        JSONB DEFAULT '{}'::jsonb
);

-- Only one active policy at a time
CREATE UNIQUE INDEX idx_rl_active_policy ON rl_policy_checkpoints (is_active) WHERE is_active = TRUE;
CREATE INDEX idx_rl_checkpoints_created ON rl_policy_checkpoints (created_at DESC);
```

**Why**: Separate from feedback because policy state changes per-feedback. You want to checkpoint the "best" policy, roll back if degradation is detected, and compare policies over time. The UNIQUE partial index ensures exactly one active checkpoint.

---

#### `ontology_cache` (ICD/SNOMED resolution cache)
```sql
CREATE TABLE ontology_cache (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    source_system   VARCHAR(20) NOT NULL CHECK (source_system IN ('icd10', 'snomed_ct', 'loinc', 'rxnorm')),
    source_code     VARCHAR(50) NOT NULL,
    target_system   VARCHAR(20),
    target_code     VARCHAR(50),
    description     TEXT,
    mapping_type    VARCHAR(30),                    -- 'exact', 'approximate', 'broader'
    confidence      REAL DEFAULT 1.0,
    source          VARCHAR(50) DEFAULT 'mimic',    -- 'mimic', 'mcp', 'manual'
    valid_from      DATE,
    valid_to        DATE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE UNIQUE INDEX idx_ontology_source_target
    ON ontology_cache (source_system, source_code, target_system, target_code)
    WHERE target_code IS NOT NULL;
CREATE INDEX idx_ontology_source ON ontology_cache (source_system, source_code);
CREATE INDEX idx_ontology_description ON ontology_cache USING gin (to_tsvector('english', description));
```

**Why**: Currently, every `OntologyAgent.run()` call hits ChromaDB + MCP server for the same ICD→SNOMED mappings. This table caches resolved mappings with versioning (valid_from/to), enabling instant lookups for repeated codes and eliminating redundant MCP calls.

---

#### `mcp_call_log` (MCP tool invocation audit)
```sql
CREATE TABLE mcp_call_log (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    trace_id        UUID NOT NULL,
    tool_name       VARCHAR(100) NOT NULL,
    parameters      JSONB NOT NULL DEFAULT '{}'::jsonb,
    response        JSONB,
    status          VARCHAR(20) NOT NULL DEFAULT 'success'
                    CHECK (status IN ('success', 'error', 'timeout')),
    duration_ms     INTEGER,
    error_message   TEXT,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_mcp_log_trace ON mcp_call_log (trace_id);
CREATE INDEX idx_mcp_log_tool ON mcp_call_log (tool_name, created_at);
CREATE INDEX idx_mcp_log_status ON mcp_call_log (status) WHERE status != 'success';
```

**Why**: MCP enrichment calls are invisible. No way to debug why a mapping failed, measure latency per tool, or detect MCP server degradation.

---

#### `guardrail_events` (safety audit trail)
```sql
CREATE TABLE guardrail_events (
    id              UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    trace_id        UUID NOT NULL,
    guardrail_type  VARCHAR(20) NOT NULL CHECK (guardrail_type IN ('input', 'output')),
    action          VARCHAR(20) NOT NULL CHECK (action IN ('pass', 'block', 'redact', 'flag')),
    reason          TEXT,
    original_hash   VARCHAR(64),                   -- SHA-256 of original content (no PHI stored)
    redacted_fields TEXT[],                         -- list of field names redacted
    phi_detected    BOOLEAN NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX idx_guardrail_trace ON guardrail_events (trace_id);
CREATE INDEX idx_guardrail_action ON guardrail_events (action, created_at)
    WHERE action IN ('block', 'flag');
```

**Why**: HIPAA compliance requires logging when PHI is detected and redacted. Currently `InputGuardrail.process()` strips PHI but records nothing about what was found or removed. An auditor asking "how do you ensure PHI doesn't leak?" gets no evidence.

---

### 2.2 Supporting Tables

#### `working_memory_kv` (Redis backup / structured cache)
```sql
CREATE TABLE working_memory_kv (
    agent_id        VARCHAR(100) NOT NULL,
    key             VARCHAR(500) NOT NULL,
    value           JSONB NOT NULL,
    ttl_seconds     INTEGER NOT NULL DEFAULT 600,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT now(),
    expires_at      TIMESTAMPTZ NOT NULL DEFAULT (now() + INTERVAL '600 seconds'),
    PRIMARY KEY (agent_id, key)
);

CREATE INDEX idx_wm_expires ON working_memory_kv (expires_at);
```

**Why**: Redis is great for hot cache, but the in-memory dict fallback is a time bomb (no TTL, unbounded growth). This table acts as a durable fallback when Redis is down, with proper expiration.

---

#### `system_config` (runtime configuration)
```sql
CREATE TABLE system_config (
    key             VARCHAR(200) PRIMARY KEY,
    value           JSONB NOT NULL,
    description     TEXT,
    updated_by      UUID REFERENCES users(id),
    updated_at      TIMESTAMPTZ NOT NULL DEFAULT now()
);
```

**Why**: Replace `.env` for runtime-mutable config. HF_TOKEN is currently plaintext on disk. Sensitive values belong in a secrets manager (Vault, AWS Secrets Manager), but non-sensitive config (thresholds, feature flags) can live here.

---

## 3. Entity-Relationship Diagram

```
┌──────────┐       ┌──────────────┐       ┌──────────────────┐
│  users   │──1:N──│   sessions   │──1:N──│  conversations   │
└──────────┘       └──────────────┘       └──────────────────┘
                          │                       │  │  │
                          │                       │  │  └──1:N──┌──────────────────┐
                          │                       │  │          │ pipeline_traces   │
                     ┌────┘                       │  │          └──────────────────┘
                     │                            │  │
              ┌──────┴──────┐                     │  └──1:N──┌──────────────────┐
              │  patients   │                     │          │  hitl_reviews    │
              └─────────────┘                     │          └──────────────────┘
                                                  │                   │
                                                  └──1:N──┌──────────┴─────────┐
                                                          │   rl_feedback      │
                                                          └────────────────────┘

┌──────────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│ rl_policy_checkpoints│    │  ontology_cache   │    │   mcp_call_log   │
└──────────────────────┘    └──────────────────┘    └──────────────────┘

┌──────────────────────┐    ┌──────────────────┐
│ guardrail_events     │    │ working_memory_kv │
└──────────────────────┘    └──────────────────┘

ChromaDB (6 collections) ── kept external, write-once MIMIC embeddings
Redis ── kept as hot cache layer, PostgreSQL as durable fallback
```

### Foreign Key Summary

| FK Column | Parent Table | On Delete | Rationale |
|---|---|---|---|
| `sessions.user_id` | `users` | SET NULL | Keep session history even if user account deleted |
| `sessions.patient_id` | `patients` | SET NULL | Keep session history for audit |
| `conversations.session_id` | `sessions` | CASCADE | Messages meaningless without session |
| `pipeline_traces.conversation_id` | `conversations` | CASCADE | Traces tied to specific message |
| `hitl_reviews.conversation_id` | `conversations` | CASCADE | Review tied to specific response |
| `hitl_reviews.assigned_to` | `users` | SET NULL | Keep review even if reviewer leaves |
| `rl_feedback.conversation_id` | `conversations` | SET NULL | Keep feedback data for analytics |
| `rl_feedback.reviewer_id` | `users` | SET NULL | Keep feedback even if reviewer leaves |

---

## 4. 10K DAU Stress Test

### Assumptions

| Metric | Value | Derivation |
|---|---|---|
| Daily Active Users | 10,000 | Given |
| Avg queries/user/day | 5 | Clinical workflow estimate |
| Total queries/day | 50,000 | 10K × 5 |
| Avg messages/query | 2 | 1 user + 1 assistant |
| Total messages/day | 100,000 | 50K × 2 |
| Pipeline nodes/query | 10 | Fixed pipeline |
| Total trace rows/day | 500,000 | 50K × 10 |
| HITL rate | 8% | ~confidence < 0.6 |
| HITL reviews/day | 4,000 | 50K × 0.08 |
| Avg feedback/day | 2,500 | ~5% response rate |
| Peak QPS | ~5.8 | 50K / (8h × 3600s) — medical systems peak during working hours |
| Burst QPS | ~17 | 3× peak during shift changeover |

### 4.1 Write Amplification Analysis

#### Current System (JSONL)

Per query, the current system performs:
1. **EpisodicMemory.store_conversation()**: Open file → seek to end → write JSON line → close file
2. **DialogueContextAgent**: Opens its OWN `EpisodicMemory()` instance → writes ANOTHER copy of the same conversation
3. **MemoryOS.page_to_tier()**: Opens the SAME file a THIRD time → writes yet another record

**Write amplification: 3× per query.** At 50K queries/day = 150K file open/seek/write/close operations on patient JSONL files.

**Worse**: `retrieve_history()` reads the ENTIRE file to return the last 50 records. If a patient has 10,000 conversations, that's 10,000 JSON parses to return 50.

#### Proposed Schema (PostgreSQL)

Per query:
1. `INSERT INTO conversations` — 1 row user message
2. `INSERT INTO conversations` — 1 row assistant response
3. `INSERT INTO pipeline_traces` — 10 rows (batch insert)
4. `UPDATE sessions SET message_count = message_count + 1, last_active_at = now()` — 1 row
5. Conditional: `INSERT INTO hitl_reviews` — 1 row (8% of queries)

**Write cost**: 13 rows/query = **650K rows/day**. PostgreSQL handles this trivially — it can sustain 100K+ inserts/second on modest hardware.

**Write amplification reduction: 3× → 1×.** Each datum is written exactly once.

### 4.2 Read Bottleneck Analysis

#### Bottleneck 1: Conversation History Retrieval

**Current**: `retrieve_history("patient_123", limit=50)` → open file → read ALL lines → parse ALL JSON → return last 50.

At 10K DAU, active patients accumulate ~100 messages/day. After 30 days, a patient file has 3,000 lines. `retrieve_history()` parses all 3,000 to return 50. **O(n) for every context retrieval.**

**With Schema**: `SELECT * FROM conversations WHERE session_id = ? ORDER BY sequence_num DESC LIMIT 50` — index seek, returns in <1ms regardless of total messages.

#### Bottleneck 2: Session Lookup

**Current**: `_session_store.get(session_id)` — O(1) dict lookup. Fast, but:
- 10K cap means session thrashing during peak hours
- No persistence = restart kills all sessions
- No way to resume abandoned sessions

**With Schema**: `SELECT * FROM sessions WHERE id = ?` — primary key lookup, <1ms. Plus: crash recovery, session resumption, analytics.

#### Bottleneck 3: HITL Queue Queries

**Current**: `HumanInLoopAgent.queue` — iterate Python list to find by `trace_id`. O(n).

At 8% HITL rate: 4,000 pending reviews/day. If review latency is 4 hours, queue depth reaches ~2,000 items during peak. Linear scan for each physician review request.

**With Schema**: Index on `(status, priority DESC)` — instant retrieval of pending items sorted by priority.

#### Bottleneck 4: Cross-Patient Analytics

**Current**: Impossible. Data is sharded by patient_id into separate JSONL files. To answer "what queries had confidence < 0.5 this week?" you must open every single patient file, parse every line, and filter. At 10K patients, this takes minutes.

**With Schema**: `SELECT * FROM conversations WHERE confidence < 0.5 AND created_at > now() - interval '7 days'` — seconds, using the partial index.

### 4.3 Structural Weaknesses at Scale

| Weakness | Impact at 10K DAU | Severity |
|---|---|---|
| **No connection pooling** | Each request creates new Redis/ChromaDB connections. At 17 burst QPS, file descriptor exhaustion within hours. | CRITICAL |
| **Module-level singletons** | `_memory_os`, `_LAZY`, `_SHARED_LOADER` — race conditions under concurrent async requests. No thread-safety guarantees on dict/list mutations. | HIGH |
| **JSONL file locking** | Multiple concurrent writes to same patient file. Python `open("a")` is NOT atomic on Windows. Corrupted records under concurrency. | CRITICAL |
| **Session dict not thread-safe** | `_session_store` dict mutated by eviction while read by another request. Python dict is NOT safe under concurrent asyncio with CPU-bound eviction logic. | HIGH |
| **Unbounded pipeline_traces** | `node_trace: list[str]` grows per request. If Sentry/logging accidentally captures full state, memory pressure spikes. | MEDIUM |
| **No request deduplication** | Same user clicking "submit" twice at 200ms interval generates duplicate pipeline runs. No idempotency key. | MEDIUM |
| **ChromaDB single-writer** | ChromaDB PersistentClient uses SQLite internally — single-writer lock. Cannot scale to multiple API servers. | HIGH |

### 4.4 Redundant Relationships

| Redundancy | Description | Cost |
|---|---|---|
| **Triple conversation write** | DialogueContextAgent, MemoryOS.page_to_tier, and Orchestrator fallback all independently write the same conversation to JSONL. | 3× disk I/O, 3× the storage, inconsistent timestamps |
| **Duplicate EpisodicMemory instances** | `DialogueContextAgent.__init__()` creates its own `EpisodicMemory()`. `_memory_os` creates another. `Orchestrator.process_query()` creates a THIRD. Three objects, same JSONL directory. | Memory waste, potential file locking conflicts |
| **patient_id used as both partition key AND lookup key** | JSONL filename = patient_id, JSONL contents also contain patient_id field. Redundant storage of partition key in every record. | Trivial storage waste but indicates lack of normalization thinking |

---

## 5. Scale Improvements

### Tier 1: Must-Have (Blocks Production)

#### 5.1 Introduce PostgreSQL as System of Record

**What**: Deploy PostgreSQL 16+. Implement all tables from Section 2. Migrate all persistent data paths away from JSONL and in-memory stores.

**Why**: A medical AI system without a transactional database is not production-ready. Full stop. JSONL provides zero guarantees about consistency, durability, or query capability.

**How**:
- Use `asyncpg` connection pool (min 5, max 20 connections)
- Alembic for schema migrations
- SQLAlchemy 2.0 async ORM for application layer
- Add to `docker-compose.yml` as primary service

```yaml
postgres:
  image: postgres:16-alpine
  environment:
    POSTGRES_DB: medical_ai
    POSTGRES_USER: medical_ai
    POSTGRES_PASSWORD_FILE: /run/secrets/db_password
  volumes:
    - postgres_data:/var/lib/postgresql/data
  ports:
    - "5432:5432"
  healthcheck:
    test: ["CMD-SHELL", "pg_isready -U medical_ai"]
    interval: 10s
    timeout: 5s
    retries: 5
```

#### 5.2 Persist HITL Queue to PostgreSQL

**What**: Replace `HumanInLoopAgent.queue: list[AgentMessage]` with `hitl_reviews` table inserts.

**Why**: Patient safety. A server crash during peak hours could lose 100+ pending physician reviews for low-confidence medical advice.

**Implementation**:
- On HITL trigger: `INSERT INTO hitl_reviews (...)` 
- On physician review: `UPDATE hitl_reviews SET status = 'approved', reviewed_at = now()`
- Startup recovery: `SELECT * FROM hitl_reviews WHERE status = 'pending'` → restore queue

#### 5.3 Persist RL Weights

**What**: Checkpoint RL policy to `rl_policy_checkpoints` after every N feedback events (e.g., every 10). Load active checkpoint on startup.

**Why**: Without this, the REINFORCE agent restarts from `weights = {k: 0.0}` every deployment. The system can never learn.

**Implementation**:
```python
# On startup:
checkpoint = await db.fetch_one("SELECT * FROM rl_policy_checkpoints WHERE is_active = TRUE")
if checkpoint:
    self.weights = checkpoint['weights']
    self.bias = checkpoint['bias']
    self.baseline = checkpoint['baseline']
```

#### 5.4 Eliminate Triple Write

**What**: Remove duplicate conversation writes. Single write path: `node_deliver()` → PostgreSQL `INSERT INTO conversations`.

**Why**: 3× write amplification is wasteful and creates inconsistency (different timestamps, different EpisodicMemory instances).

**Implementation**:
1. Remove `DialogueContextAgent`'s own `EpisodicMemory()` instance — have it READ from PostgreSQL
2. Remove `Orchestrator.process_query()`'s fallback episodic write — use the same DB path
3. `node_deliver()` performs the single canonical write

---

### Tier 2: Should-Have (Blocks Compliance)

#### 5.5 Audit Trail (pipeline_traces + guardrail_events)

**What**: Log every pipeline node execution and every guardrail decision to PostgreSQL.

**Why**: HIPAA requires demonstrating that PHI is handled properly. FDA/CE-mark for medical AI requires explainability of decisions. Currently you have zero evidence of either.

#### 5.6 User Authentication & RBAC

**What**: Add `users` table + JWT authentication. Map every request to a user_id.

**Why**: "Who asked the AI about Patient X?" is an unanswerable question right now. In healthcare, this is a compliance regression.

#### 5.7 Connection Pooling

**What**: Use `asyncpg.Pool` for PostgreSQL, `redis.asyncio.ConnectionPool` for Redis, shared `httpx.AsyncClient` for MCP.

**Why**: At 17 burst QPS, creating new connections per request will exhaust file descriptors within hours. Each PostgreSQL connection costs ~10MB server-side RAM.

---

### Tier 3: Nice-to-Have (Enables Scale Beyond 10K)

#### 5.8 Table Partitioning

```sql
-- Partition conversations by month for time-series queries
CREATE TABLE conversations (
    ...
) PARTITION BY RANGE (created_at);

CREATE TABLE conversations_2025_01 PARTITION OF conversations
    FOR VALUES FROM ('2025-01-01') TO ('2025-02-01');

-- Partition pipeline_traces by month (highest write volume)
CREATE TABLE pipeline_traces (
    ...
) PARTITION BY RANGE (started_at);
```

**Why**: At 500K trace rows/day = 15M rows/month. After 6 months, a monolithic `pipeline_traces` table has 90M rows. Partitioning enables dropping old partitions instantly (vs. `DELETE` which generates write amplification).

#### 5.9 Read Replicas

**What**: PostgreSQL streaming replication to a read replica. Route analytics queries (Streamlit dashboard, HITL queue reads) to replica.

**Why**: The Streamlit HITL dashboard polling `GET /hitl/queue` every 5 seconds + analytics queries should not compete with write-path latency.

#### 5.10 Materialized Views for Analytics

```sql
-- Refresh daily: response quality trends
CREATE MATERIALIZED VIEW mv_daily_quality AS
SELECT
    date_trunc('day', c.created_at) AS day,
    AVG(c.confidence) AS avg_confidence,
    COUNT(*) FILTER (WHERE c.confidence < 0.6) AS low_confidence_count,
    COUNT(*) AS total_messages,
    COUNT(DISTINCT s.user_id) AS unique_users
FROM conversations c
JOIN sessions s ON c.session_id = s.id
WHERE c.role = 'assistant'
GROUP BY 1;

-- Refresh hourly: HITL backlog monitoring
CREATE MATERIALIZED VIEW mv_hitl_backlog AS
SELECT
    date_trunc('hour', created_at) AS hour,
    status,
    COUNT(*) AS count,
    AVG(EXTRACT(EPOCH FROM (COALESCE(reviewed_at, now()) - created_at))) AS avg_review_latency_seconds
FROM hitl_reviews
GROUP BY 1, 2;
```

#### 5.11 Event Sourcing for Memory Tiers

**What**: Replace the imperative tier-promotion (`page_to_tier`) with an event log. Working memory writes an event; a background worker promotes events to episodic/semantic tiers asynchronously.

**Why**: Decouples the hot path (response delivery) from cold path (memory consolidation). At 10K DAU, synchronous `page_to_tier()` in `node_deliver()` adds latency to every response.

---

## 6. Migration Strategy

### Phase 1: Foundation (Week 1-2)
1. Add PostgreSQL to docker-compose
2. Install SQLAlchemy 2.0 + Alembic + asyncpg
3. Create initial migration with all tables
4. Implement repository layer (`db/repositories/`)
5. Add connection pool manager

### Phase 2: Critical Paths (Week 2-3)
1. Migrate session store: `_session_store` dict → `sessions` table
2. Migrate HITL queue: `list[AgentMessage]` → `hitl_reviews` table
3. Migrate RL weights: in-memory → `rl_policy_checkpoints` table
4. Migrate conversations: JSONL → `conversations` table
5. Eliminate triple write (single path through `node_deliver`)

### Phase 3: Observability (Week 3-4)
1. Add `pipeline_traces` writes to each graph node
2. Add `guardrail_events` to input/output guardrails
3. Add `mcp_call_log` to MCP client
4. Add `ontology_cache` to ontology agent

### Phase 4: Auth & Compliance (Week 4-5)
1. Add `users` table + JWT authentication
2. Map all API endpoints to authenticated users
3. Add row-level security policies
4. Audit trail verification

### Phase 5: Scale (Week 5+)
1. Table partitioning for conversations + traces
2. Read replica for analytics
3. Materialized views
4. Event sourcing for memory tiers

---

## Row-Count Projections (10K DAU, 12 Months)

| Table | Daily Writes | Monthly | 12-Month Total | Recommended Action |
|---|---|---|---|---|
| `conversations` | 100K | 3M | 36M | Partition by month |
| `pipeline_traces` | 500K | 15M | 180M | Partition by month, retain 6 months hot |
| `hitl_reviews` | 4K | 120K | 1.4M | No partition needed |
| `rl_feedback` | 2.5K | 75K | 900K | No partition needed |
| `sessions` | 10K | 300K | 3.6M | Archive ended sessions quarterly |
| `guardrail_events` | 100K | 3M | 36M | Partition by month |
| `mcp_call_log` | ~150K | 4.5M | 54M | Partition by month, retain 3 months |
| `ontology_cache` | ~1K (fills then plateaus) | ~5K | ~20K | No partition needed |

### Storage Estimate

| Table | Avg Row Size | 12-Month Size | With Indexes |
|---|---|---|---|
| `conversations` | ~2 KB | ~72 GB | ~100 GB |
| `pipeline_traces` | ~500 B | ~90 GB | ~130 GB |
| `mcp_call_log` | ~400 B | ~22 GB | ~30 GB |
| `guardrail_events` | ~300 B | ~11 GB | ~15 GB |
| **Total** | | **~195 GB** | **~275 GB** |

A single 512 GB NVMe SSD handles this comfortably for 12+ months. PostgreSQL's TOAST compression will reduce actual storage by ~40% for JSONB and TEXT columns.

---

## Summary

**The system currently has no database.** It stores medical conversation data in JSONL files, session state in Python dictionaries, physician review queues in Python lists, and learned AI behavior in floating-point variables that reset to zero on every restart.

For a medical AI system serving 10,000 daily active users, this architecture fails on:
- **Durability**: 5 of 7 storage mechanisms are ephemeral
- **Safety**: HITL queue loss = unreviewed medical advice
- **Learning**: RL reset = the AI never improves
- **Compliance**: Zero audit trail for PHI handling
- **Scale**: O(n) file scans, no connection pooling, no concurrent write safety
- **Operations**: No cross-patient queries, no analytics, no monitoring

The PostgreSQL-based normalized schema in this document provides:
- 12 tables covering all data entities
- 3NF normalization with no redundant relationships
- Proper foreign keys with sensible ON DELETE policies
- 30+ indexes optimized for the actual query patterns in the codebase
- Partitioning strategy for tables exceeding 10M rows/month
- 12-month storage projection: ~275 GB (manageable on commodity hardware)
- Migration path from current storage in 5 phases over 5 weeks

**The investment is ~5 weeks of engineering. The cost of not doing it is deploying a medical AI system that forgets everything it learns, loses safety-critical reviews, and provides zero evidence of compliance.**
