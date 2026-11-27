# ForgeAI - The Agent That Builds Agents

ForgeAI is an end-to-end GenAI Agent Factory that turns a requirement brief and uploaded documents into a grounded, evaluated, optimized, reusable agent.

## Demonstration Results

Results below are actual deterministic-fallback measurements. They are not fabricated LLM results.

| Demonstration | Test Cases | Initial Score | Final Score |
|---|---:|---:|---:|
| HR Policy Assistant | 20 | 71.6% | 71.6% |
| Ship-Spares Procurement Assistant | 20 | 54.1% | 54.1% |

Complete artifacts for both runs are in `demos/hr_assistant/` and `demos/procurement_assistant/`.

## Architecture

```text
Streamlit / REST Client
          |
          v
       FastAPI
          |
          v
  ForgeAI Pipeline
  | Intake Interviewer
  | Groundability Guard
  | Agent Generator
  | Evaluation Generator
  | Automated Judge
  | Critic-Optimizer
  | Honest Reporter
  | Generic Chat Runner
          |
  Document Processing -> Chunking -> Retrieval
          |
  Hosted LLM + Tool Registry + SQLite
```

## Technology Stack

- Python 3.11+
- FastAPI and Pydantic
- Streamlit
- PyMuPDF, python-docx, and pandas
- Lexical retrieval with a reusable vector-index interface
- Optional hosted OpenAI-compatible LLM API
- SQLite
- pytest

## Installation

```powershell
cd ForgeAI
py -3.11 -m venv .venv
.venv\Scripts\Activate.ps1
py -m pip install -r requirements.txt
```

Copy `.env.example` to `.env` and configure optional credentials.

## Environment Variables

| Variable | Required | Purpose |
|---|---:|---|
| `LLM_PROVIDER` | No | Provider name, currently OpenAI-compatible |
| `LLM_API_KEY` | No | Hosted LLM credential |
| `LLM_MODEL` | No | Model name |
| `LLM_BASE_URL` | No | OpenAI-compatible base URL |
| `WEATHER_API_KEY` | No | Public weather API credential |
| `FORGEAI_DB_PATH` | No | SQLite database path |
| `FORGEAI_DATA_DIR` | No | Run artifact directory |

Without an LLM key, ForgeAI clearly activates deterministic fallback behavior and does not fabricate agent answers.

## Run the Application

API:

```powershell
cd ForgeAI
py -3.11 -m uvicorn api.main:app --reload
```

API documentation: `http://127.0.0.1:8000/docs`

Streamlit:

```powershell
cd ForgeAI
py -3.11 -m streamlit run app/app.py
```

### Deploy to Streamlit Community Cloud

1. Create an app from `TejaSree023/ForgeAI`, branch `main`, entrypoint `app/app.py`.
2. In **Advanced settings**, select Python 3.11.
3. Add provider settings under **Secrets**, for example:

   ```toml
   LLM_API_KEY = "your-provider-key"
   LLM_BASE_URL = "https://api.groq.com/openai/v1"
   LLM_MODEL = "openai/gpt-oss-20b"
   ```

4. Deploy and review the app logs if the build fails.

The app reads Streamlit Cloud secrets without committing credentials. Local Ollama
at `localhost:11434` is not reachable from Community Cloud; configure a hosted
OpenAI-compatible provider for the deployed app. Protect public deployments because
visitors can consume the configured provider quota.

Demonstrations:

```powershell
cd ForgeAI
py -3.11 demos/run_demonstrations.py
```

## Nine Pipeline Modules

1. **Intake Interviewer**: extracts requirements and at most five clarification questions.
2. **Groundability Guard**: classifies capabilities as Supported, Partially Supported, or Unsupported.
3. **Agent Generator**: creates a validated, reusable JSON agent definition.
4. **Evaluation Generator**: creates at least 20 test cases from domain requirements.
5. **Automated Judge**: combines deterministic grounding/refusal checks with optional semantic-hosted judging.
6. **Critic-Optimizer**: classifies failures and applies targeted changes for at most three iterations.
7. **Honest Reporter**: saves measured scores, per-case results, changes, limitations, and recommendations.
8. **Generic Chat Runner**: retrieves evidence, invokes only assigned tools, cites sources, and refuses unsupported requests.
9. **Demonstrations**: includes genuinely different HR and ship-spares procurement agents.

## Evaluation Methodology

Every case is scored across:

- Grounding
- Factual correctness
- Source relevance
- Correct refusal
- Unsupported claims

Scores are averages of measured per-case values. No perfect score is automatically assigned.

## Optimization Methodology

Failures are classified into exactly four categories:

- Retrieval miss
- Prompt defect
- Hallucination
- Wrong refusal

Each targeted change is logged with its reason and failures addressed. The code rejects optimization limits above three.

## Tests

```powershell
cd ForgeAI
py -3.11 -m pytest -q
```

Tests cover extraction, chunking, requirements, groundability, agent validation, tool selection, evaluation generation, judging, refusal behavior, iteration limits, generic chat loading, and SQLite persistence.

## Limitations

- The current retrieval implementation is dependency-light lexical retrieval; a production deployment should integrate ChromaDB and sentence embeddings.
- Hosted semantic judging requires an API key.
- Demonstration fallback scores are intentionally honest and may be lower than hosted-LLM runs.
- Human review is required before operational use.

## GitHub Submission Checklist

- [ ] Configure `.env` locally; never commit credentials
- [ ] Review and commit demonstration artifacts
- [ ] Run `pytest`
- [ ] Run both demonstrations
- [ ] Verify Streamlit and FastAPI start
- [ ] Add repository remote
- [ ] Push source and documentation

