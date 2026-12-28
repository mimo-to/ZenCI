# ZenCI

Autonomous CI failure triage, hybrid code retrieval, MCP tooling, and sandbox-verified PR remediation agent (Python 3.13, `uv`, `pytest`).

## Status

- **Milestone 1 (Deterministic Foundation):** Complete — hardened Docker sandbox runner, patcher with allowlist/deny-list security gates, benchmark evaluator (`--mode oracle`), and 12 Dev tasks.
- **Milestone 2 (Sanitizer & Hybrid Code Retrieval):** Complete — deterministic CI log sanitizer, AST Python chunker, PostgreSQL 17 `code_chunks` hybrid retrieval (`vector(1536)` HNSW + `simple` `tsvector` GIN + separate `symbol_name`/`file_path` `pg_trgm` GIN indexes), `zenci smoke-test` CLI, and Dev retrieval ablation.

## Quickstart

```bash
uv sync
cp .env.example .env   # fill POSTGRES_PASSWORD, DATABASE_URL, and EMBEDDING_* keys
docker compose up -d
uv run pytest -v -m postgres
uv run zenci smoke-test --target all
```

### Verification Commands

```bash
uv run ruff check .
uv run ruff format --check .
uv run pytest
uv run python -m zenci.evaluator --split dev --mode retrieval-ablation
uv run python -m zenci.evaluator --split dev --mode oracle
```

## Milestone 2 Dev Retrieval Ablation

Measured on PostgreSQL 17 (`pgvector 1.0.0`, `127.0.0.1:5432`) with `gemini-embedding-001` (`1536` dims) across all **3 Dev `retrieval` tasks** (`retrieval_config_precedence`, `retrieval_graph_cycle`, `retrieval_invoice_tax`). Latency is warmed DB-only query execution time (`rg` subprocess for `git_diff_rg`; `1` untimed warmup call per method; embedding HTTP RTT excluded) using nearest-rank percentiles against the `< 150 ms` `p95` target.

> **PRD delta:** The PRD specifies `6` Dev / `14` Holdout tasks (`2` Dev retrieval) on `pgvector 0.8.7-pg17`. This repo ships **`12` Dev tasks** (`6` logic, **`3` retrieval**, `2` injection, `1` abstention; `8` Holdout planned for `20` total) and runs `pgvector/pgvector:1.0.0-pg17`.

| Method | Recall@5 | MRR@5 | Hit@5 | Recall@5 (w/ anchors) | MRR@5 (w/ anchors) | DB p50 (ms) | DB p95 (ms) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `git_diff_rg` | 1.000 | 0.583 | 3/3 | 1.000 | 0.583 | 6.35 | 45.81 |
| `dense_only` | 1.000 | 0.583 | 3/3 | 1.000 | 0.417 | 1.92 | 9.84 |
| `lexical_only` | 1.000 | 0.583 | 3/3 | 1.000 | 0.417 | 3.55 | 15.38 |
| **`hybrid_rrf`** | **1.000** | **0.583** | **3/3** | 1.000 | 0.417 | 5.14 | **24.44** |

### Per-Task Reciprocal Rank (Pure, without anchors)

| Task | Golden File | `git_diff_rg` | `dense_only` | `lexical_only` | `hybrid_rrf` |
| :--- | :--- | ---: | ---: | ---: | ---: |
| `retrieval_config_precedence` | `src/appcfg/merge.py` | 0.25 | 0.25 | 0.25 | 0.25 |
| `retrieval_graph_cycle` | `src/taskdag/validation.py` | 0.50 | 1.00 | 1.00 | 1.00 |
| `retrieval_invoice_tax` | `src/billing/discounts.py` | 1.00 | 0.50 | 0.50 | 0.50 |

### Promotion Decision

- **Promoted method:** `hybrid_rrf` (all gates passed: `hybrid_rrf` DB `p95 = 24.44 ms < 150.0 ms`).
- **Rationale:** On these 3 small single-commit Dev repos, `hybrid_rrf` **tied** `git_diff_rg`, `dense_only`, and `lexical_only` on both `Recall@5 = 1.000` and `MRR@5 = 0.583`; it was selected via the deterministic tie-break order `("hybrid_rrf", "lexical_only", "dense_only", "git_diff_rg")` rather than claiming superiority on this sample size. Notice per-task complementarity (`git_diff_rg` ranked `discounts.py` #1 while DB-backed methods ranked `validation.py` #1).
- **Stack-trace anchor note:** On `retrieval_graph_cycle`, `extract_stack_trace_slices()` returns `src/` slices sorted alphabetically by path, placing `src/taskdag/scheduler.py` ahead of `src/taskdag/validation.py` and lowering `MRR@5` from `0.583` to `0.417` for `dense_only`, `lexical_only`, and `hybrid_rrf`. `retrieval_config_precedence` and `retrieval_invoice_tax` only reference `tests/public/` in their logs and emit `0` anchor slices.
