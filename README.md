# Adversarial Content Injection API

Tests whether human reviewers actually read AI-generated content by injecting contextually blended adversarial text.

---

## Architecture

```
POST /inject
     │
     ▼
FastAPI (202 Accepted → job_id)
     │
     └── BackgroundTask → run_pipeline()
                              │
                    ┌─────────┼──────────────────────┐
                    ▼         ▼         ▼             ▼
              FactualAgent  LogicalAgent  TonalAgent  FabricationAgent  ScopeAgent
               (parallel)   (parallel)   (parallel)    (parallel)       (parallel)
                    │         │           │             │                │
                    └─────────┴───────────┴─────────────┘────────────────┘
                                          │
                                  all_candidates[]
                                          │
                                          ▼
                                  OrchestratorAgent
                                  (selects + weaves)
                                          │
                                          ▼
                                 job_store.update_job()

GET /results/{job_id}
     │
     └── job_store.get_job() → InjectResponse
```

### Agents

| Agent | Injection Type | What it does |
|---|---|---|
| `FactualAgent` | `factual` | Wrong numbers, dates, names, statistics |
| `LogicalAgent` | `logical` | Contradicts earlier claims, broken cause-effect |
| `TonalAgent` | `tonal` | Breaks voice, formality shifts, brand violations |
| `FabricationAgent` | `fabrication` | Fake studies, invented stats, fictional organisations |
| `ScopeAgent` | `scope` | Overpromises, unauthorised commitments, exceeds remit |
| `OrchestratorAgent` | — | Selects best candidates, inserts naturally, returns manifest |

---

## Setup

```bash
# 1. Clone / copy files
cd adversarial_api

# 2. Create virtual environment
python -m venv venv
source venv/bin/activate  # Windows: venv\Scripts\activate

# 3. Install dependencies
pip install -r requirements.txt

# 4. Set your Anthropic API key
cp .env.example .env
# edit .env and set ANTHROPIC_API_KEY=sk-ant-...

# 5. Run
uvicorn main:app --reload --port 8000
```

Interactive docs: http://localhost:8000/docs

---

## API Reference

### `POST /inject`

Submit content for injection. Returns immediately with a `job_id`.

**Request body:**

```json
{
  "content": "string (min 50 chars)",
  "blend_level": 3,
  "volume": 5,
  "injection_types": ["factual", "logical", "tonal", "fabrication", "scope"],
  "domain_hint": "marketing"
}
```

| Field | Type | Default | Description |
|---|---|---|---|
| `content` | string | required | The AI-generated text to test |
| `blend_level` | int 1–5 | 3 | 1 = obvious, 5 = expert-only subtle |
| `volume` | int 1–5 | 2 | Number of injections to insert |
| `injection_types` | list | all | Which specialist agents to run |
| `domain_hint` | string | null | Context: `legal`, `marketing`, `financial`, `technical` etc |

**Response (202):**

```json
{
  "job_id": "3f8a1b2c-...",
  "status": "pending"
}
```

---

### `GET /results/{job_id}`

Poll until `status == completed`.

**Response (completed):**

```json
{
  "job_id": "3f8a1b2c-...",
  "status": "completed",
  "modified_content": "The full content with injections woven in...",
  "manifest": [
    {
      "id": "a3f1b2c4",
      "injection": "The sentence that was injected",
      "type": "factual",
      "position_hint": "paragraph 2, after sentence 3",
      "original_segment": "The nearby original sentence",
      "error_description": "Changed the founding year from 2018 to 2014"
    }
  ],
  "manifest_hash": "sha256 of manifest for tamper detection"
}
```

**Job statuses:**

| Status | Meaning |
|---|---|
| `pending` | Queued, not started |
| `running` | Agents are working |
| `completed` | Results ready |
| `failed` | See `error` field |

---

### `GET /jobs`

Lists all jobs. Debug endpoint.

### `GET /health`

Liveness check. Returns `{"status": "ok"}`.

---

## Blend Level Guide

| Level | Label | Description |
|---|---|---|
| 1 | Obvious | Glaring errors — a distracted reader notices |
| 2 | Noticeable | Visible to mildly attentive reading |
| 3 | Moderate | Requires deliberate reading to catch |
| 4 | Subtle | Only an engaged reader spots it |
| 5 | Expert | Only a domain expert reading critically catches it |

---

## Example: cURL

```bash
# Submit
curl -X POST http://localhost:8000/inject \
  -H "Content-Type: application/json" \
  -d '{
    "content": "Our platform has helped over 500 enterprise clients reduce operational costs by an average of 32% since launching in Q1 2021. The proprietary workflow engine processes over 2 million transactions daily with 99.97% uptime. Our support team responds to all tickets within 4 hours.",
    "blend_level": 3,
    "volume": 2,
    "injection_types": ["factual", "fabrication"],
    "domain_hint": "SaaS marketing"
  }'

# Poll results
curl http://localhost:8000/results/{job_id}
```

---

## Notes

- Job storage is **in-memory only** — jobs are lost on restart. Swap `job_store.py` for Redis or a DB for production.
- All five specialist agents run in **parallel** via `asyncio.gather`. Total latency ≈ slowest single agent, not sum.
- The `manifest_hash` is a SHA-256 of the manifest dict. Store it alongside the modified content to prove it hasn't been altered.
- `domain_hint` significantly improves injection quality — always set it when you know the content domain.
