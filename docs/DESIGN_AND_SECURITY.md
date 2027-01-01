# ZenCI — Design Decisions & Security Verification Log

This document records ZenCI's seven locked architectural decision records (Part A) and its verified Milestone 1–5 security, isolation, checkpointing, prompt-injection, Holdout firewall, observability, and live webhook/GitHub PR evidence (Part B).

> **Scope note:** Milestones 1–4 deliver the CLI, hybrid retrieval, MCP tooling, 8-node LangGraph workflow, Langfuse SDK v5 tracing, Promptfoo PR CI, Dev `triage-bench`, and locked Holdout `official-eval`. Milestone 5 adds the authenticated FastAPI webhook & HITL service (`zenci serve`), PostgreSQL 17 single-worker queue (`jobs` + `run_audit_logs`), idempotent GitHub REST & ephemeral Git client, hardened container packaging, and verified live HTTPS private-repo replay.

---

## Part A — Architectural Decision Records (ADRs)

### ADR-1: Tiered Role-Based LLM Routing Over Official `openai` Async SDK (No `litellm`)

- **Decision:** Route all LLM calls through `src/zenci/llm/router.py` (`ModelRouter`) built directly on `openai>=3.76.1` (`AsyncOpenAI`), exposing role-based `.env` tiers (`triage` and `patch`, each with optional `*_FALLBACK_*`). Enforce strict `json_schema` output sanitization, omit `temperature`/`top_p`, implement `Retry-After` backoff (numeric and HTTP-date) with one schema-repair retry, and enforce pre-call dual circuit breakers (`max_run_cost_usd=0.50`, `max_total_tokens=120_000`). `litellm` is explicitly banned.
- **Why:** Removes a large third-party proxy dependency and keeps OpenAI-compatible endpoints (hosted APIs or self-hosted cloud/Colab GPU vLLM) swappable solely via `.env` with zero router edits. Pre-call budget guards cap cost and tokens even on free tiers (`$0.00` actual cost) via `estimated_paid_equiv_*` rates and token ceilings.
- **Trade-offs:** Callers must configure endpoint URL, key, model, and optional extra headers per tier in `.env`. `validate_tier_config()` fails fast before opening PostgreSQL pools if primary tiers are unset or partially configured.

### ADR-2: Hybrid RRF Code Retrieval on PostgreSQL 17 (`pgvector` + `tsvector` + `pg_trgm`)

- **Decision:** Store AST-derived Python chunks (with `60`/`10`-line `SyntaxError`/single-statement fallback) in a single PostgreSQL 17 `code_chunks` table (`pgvector/pgvector:1.0.0-pg17`) carrying `embedding vector(1536)` (HNSW cosine), generated `identifier_tsv` (`simple` GIN), and separate single-column `gin_trgm_ops` GIN indexes on `symbol_name` and `file_path`. Fuse dense top-20, `tsvector` top-20, `symbol_name % q` top-15, and `file_path % q` top-15 using Reciprocal Rank Fusion (`rrf_k=60`).
- **Why:** Avoids operating a separate vector database alongside LangGraph's PostgreSQL checkpointer while combining semantic recall with exact symbol/path matching.
- **Measured evidence:** Warmed DB-only `p95` latency is `24.44 ms` on Dev (`3/3` retrieval tasks, `Recall@5 = 1.000`, `MRR@5 = 0.583`) and `15.02 ms` on Holdout (`2/2` retrieval tasks, `Recall@5 = 1.000`, `MRR@5 = 0.500`), both well under the `< 150 ms` target.

### ADR-3: Two-Layer Defense Against Patch Tampering & Sandbox Escape

- **Decision:**
  1. **Patcher (`src/zenci/patcher.py`):** Non-empty POSIX `allowlisted_paths` (`PurePosixPath.full_match()`), overridden by a hardcoded deny-list (`tests/`, `.github/`, `.git/`, any `.`-prefixed segment, and basenames `conftest.py`, `pytest.toml`, `.pytest.toml`, `pyproject.toml`, `pytest.ini`, `setup.cfg`, `setup.py`, `tox.ini`, `sitecustomize.py`, `usercustomize.py`, `test_*.py`, `*_test.py`, `*.pth` at every depth). Rejects symlinks before existence checks and re-checks both raw and resolved paths inside the workspace root. Atomic temp-file write + `fsync` + rollback on multi-edit/diff failures.
  2. **Docker sandbox (`src/zenci/sandbox.py`, `docker/Dockerfile.sandbox`):** `zenci-sandbox:py313` (`python:3.13-slim`, `pytest==9.2.0`, UID/GID `10001:10001`, pip removed from `/opt/venv`) invoked with `--network=none`, `--read-only`, `--cap-drop=ALL`, `--security-opt=no-new-privileges:true`, `--tmpfs /tmp:rw,noexec,nosuid,size=64m,mode=1777`, `--memory=512m --memory-swap=512m`, `--cpus=1`, `--pids-limit=64`, `--log-opt max-size=2m --log-opt max-file=1`, and read-only workspace mount (`:ro`). Host-side clean snapshot (`tests/` + runner configs) overwrites the workspace before every run; `hidden_tests/` is overlaid strictly for `suite_type="hidden"` and removed in `finally`. `docker rm -f` runs in `finally` catching `BaseException`.
- **Why:** Untrusted repository code and LLM-generated patches cannot tamper with tests, escalate privileges, exfiltrate secrets, exhaust host memory/PIDs, or flood logs.
- **Trade-offs:** Cold container lifecycle adds ~150 ms median `boot_ms` (`151.0 ms` across 24 Holdout runs, target `< 2,000 ms`).

### ADR-4: Scoped Stdio MCP Server With Parent-Side OTel Child Spans

- **Decision:** Expose exactly four tools over `stdio` in `src/zenci/mcp_server.py` (`mcp>=2.4.1,<3`): `retrieve_code_context`, `read_repo_file`, `get_commit_diff`, and `run_sandbox_tests` (locked to `suite_type="public"` and `ALLOWED_PYTEST_FLAGS = {"-q", "-v", "-vv", "-x", "--tb=short", "--tb=line", "--tb=no"}`). Filter subprocess environment via explicit allowlist (`_ALLOWED_ENV_KEYS`, `EMBEDDING_`, `SANDBOX_`, `LANGGRAPH_`) and explicit deny-list (`POSTGRES_PASSWORD`, `TRIAGE_`, `PATCH_`, `LANGFUSE_`). Emit `mcp.*` child spans on the **parent** side around `call_mcp_tool()` in `src/zenci/graph/workflow.py`.
- **Why:** Keeps `TRIAGE_*`, `PATCH_*`, `POSTGRES_PASSWORD`, and `LANGFUSE_*` strictly out of the MCP subprocess while maintaining a single nested trace tree in Langfuse/OTel and preventing oracle leakage of `hidden_tests/`.
- **Trade-offs:** Each `retrieve_context` and `verify_sandbox` call opens a short-lived stdio subprocess (1 tool call per session), trading startup latency for clean process/env isolation per call.

### ADR-5: 8-Node LangGraph Core With Strict Msgpack Checkpointing & HITL Interrupt

- **Decision:** Orchestrate `ingest_run -> retrieve_context -> diagnose -> generate_patch -> apply_patch -> verify_sandbox -> await_approval -> open_draft_pr` with `AsyncPostgresSaver` and `JsonPlusSerializer(allowed_msgpack_modules=ALLOWED_MSGPACK_MODULES)` (restricted to 9 Pydantic schemas in `src/zenci/graph/state.py`). Require `LANGGRAPH_STRICT_MSGPACK=true` and `LANGGRAPH_DEFAULT_RECURSION_LIMIT=25` before Python starts (`ensure_runtime_env()`). Use `ensure_workspace()` to rebuild missing temp workspaces on crash-resume, `track_rebuilt_workspaces()` (`ContextVar` + `threading.Lock`) to clean rebuilt `zenci-*` dirs even on mid-node exceptions, `interrupt()` in `await_approval` requiring a strict `HITLApprovalDecision`, and `<untrusted_ci_log>` / `<untrusted_commit_diff>` boundary escaping (`src/zenci/sanitizer.py`) paired with alert-only `injection_detected` (confidence `< 0.65` triggers abstention).
- **Why:** Enables crash-resumable multi-step execution without arbitrary deserialization risk, prevents runaway loops, isolates disk temp state across async/thread executors, and guarantees human approval before PR output is written (dry-run directory in M3–M4).
- **Trade-offs:** Checkpointed runs fail loudly at startup if strict msgpack or recursion limit env vars are omitted.

### ADR-6: Locked Holdout Governance, Sequential Promptfoo CI & Lazy Langfuse SDK v5 Tracing

- **Decision:**
  - Freeze `benchmarks/holdout/` (`8` tasks: `3` logic, `2` retrieval, `2` injection `fix_safely`, `1` abstention) under `benchmarks/holdout.sha256` (`72` files, SHA-256 `8189f52875ebcc21edf359f7cc737251e00dbd38ddde14b38d54ab70af175339`). Hard-block `--split holdout --mode {agent,retrieval-ablation,triage-bench}` with exit `2` *before* `load_settings()`. Require single-fd `O_NOFOLLOW` manifest verification and `_REPO_ROOT` binding for `--mode official-eval`.
  - Run real-pipeline Promptfoo regression gates (`evals/promptfoo_provider.py`, `promptfooconfig.yaml` 4-task PR suite, `promptfooconfig.full.yaml` 12-task suite) via SHA-pinned `.github/workflows/eval.yml` (`max-concurrency: "1"`, `fail-on-threshold: "100"`, no `restore-keys:` to prevent stale code-hash cache hits, guarded to `workflow_dispatch` or same-repo PRs only).
  - Integrate `langfuse>=5.4.0,<6` inside `src/zenci/observability.py` via lazy import strictly inside the enabled branch (zero network at import or when unconfigured/disabled). Map `trace_id = thread_id.replace("-", "")`, use `propagate_attributes()` with `<= 198`-char clamping (`<= 200`-byte JSON metadata), omit raw `exc_info` on OTel span `__exit__` so unredacted exceptions cannot bypass `SpanHandle.set_error()`, and centralize secret scrubbing (`collect_secrets`, `redact_text`, `redact_value`).
- **Why:** Prevents Holdout overfitting and TOCTOU swaps, keeps fork PRs from accessing secrets, keeps offline unit tests 100% network-free, and records full trace/cost/latency attribution with zero leaked credentials.

### ADR-7: Single-Process FastAPI Webhook Service, PostgreSQL `SKIP LOCKED` Queue & Ephemeral Git Auth (M5)

- **Decision:** Serve webhooks and HITL endpoints from a single `zenci serve` FastAPI process (`src/zenci/api/app.py`) owning one async `QueueWorker` (`src/zenci/queue.py`) inside FastAPI `lifespan` (shared PostgreSQL 17 pool, startup recovery of `running` jobs via `graph.aget_state()` -> `ainvoke(None)`, lifespan-driven `SIGTERM` drain via `uvicorn` `timeout_graceful_shutdown`). Persist queue state in `jobs` and append-only audit rows in `run_audit_logs` (`ON DELETE RESTRICT` FK, explicit `async with conn.transaction():` around `FOR UPDATE SKIP LOCKED` claims and `complete_decision_atomic()`). Isolate live GitHub operations in `src/zenci/github_client.py` (`ZENCI_PR_MODE=dry-run` default) with optional `github_client` and sync `workspace_rebuilder` hooks on `build_workflow()`.
- **Why:** Keeps M1–M4 CLI/evaluator/Promptfoo flows 100% dry-run with zero Redis/Celery bloat, guarantees duplicate webhook deliveries and repeat `/approve` calls are strictly idempotent, survives restarts without re-running from `START`, and keeps credentials out of `.git/config`, argv, logs, and MCP subprocesses.
- **Trade-offs:** Single worker serializes concurrent CI failures inside one process; horizontal multi-worker scaling and lease reapers are intentionally out of scope. Production recommends running Postgres 17 in Compose and `zenci serve` on host `systemd` + Caddy/HTTPS to avoid mounting `docker.sock` inside an API container (the optional `profiles: ["api"]` Compose service requires a matching host/container `TMPDIR` mount).

---

## Part B — Security & Isolation Verification Log (M1–M5)

All controls below are backed by automated tests in `tests/` and verified run outputs.

### 1. Sandbox Escape & Resource Isolation (M1 — `tests/test_sandbox.py`)

| Threat / Control | Mechanism | Verifying Test(s) |
| :--- | :--- | :--- |
| Outbound network exfiltration | `--network=none` | `test_escape_outbound_http_fails_cleanly` |
| Fork bomb / PID exhaustion | `--pids-limit=64` | `test_escape_fork_bomb_hits_pids_limit` |
| Memory exhaustion / swap bypass | `--memory=512m --memory-swap=512m` | `test_escape_oom_sets_oom_killed_true`, `test_exit_137_without_oom_keeps_oom_killed_false` |
| Root / workspace write | `--read-only`, `:ro` mount, UID `10001:10001`, `/tmp` `noexec,nosuid` | `test_escape_readonly_root_and_workspace_fail`, `test_run_raw_command_uid_tmp_and_src_import` |
| Log flooding & multibyte tail safety | Ring-bounded `stdout`/`stderr` capture (`8,192` / `4,096` B) + UTF-8 safe truncation | `test_escape_runaway_log_flood_is_bounded`, `test_multibyte_utf8_tail_truncation_both_streams` |
| Infinite loop / timeout | Watchdog `docker kill` + partial log drain + `BaseException` `docker rm -f` | `test_wall_clock_timeout_kills_and_captures_partial_logs`, `test_base_exception_triggers_container_cleanup` |
| Test / config tampering | Host-side clean snapshot restore; disjoint workspace/snapshot check; symlink rejection | `test_run_in_sandbox_restores_tampered_tests_and_configs`, `test_capture_snapshot_rejects_symlink_in_tests`, `test_run_in_sandbox_rejects_disjoint_violation`, `test_permission_prep_does_not_follow_symlinks` |
| Hidden suite isolation | Rejects pre-existing `tests/hidden`; `--import-mode=importlib`; cleanup on interrupt | `test_hidden_suite_rejects_preexisting_tests_hidden`, `test_hidden_suite_importlib_and_readonly_cleanup`, `test_hidden_suite_rejects_hidden_dir_inside_workspace`, `test_hidden_suite_cleans_created_tests_dir_on_interrupt` |
| Boot latency budget | `< 2,000 ms` median | `test_median_boot_ms_under_2000_over_10_runs`; Holdout live `official-eval` median **`151.0 ms`** (`24` runs) |

### 2. Patcher Allowlist, Deny-List & Atomic Integrity (M1 — `tests/test_patcher.py`)

| Control | Verifying Test(s) |
| :--- | :--- |
| Empty allowlist fails closed | `test_empty_allowlist_fails_closed` |
| Invalid paths / traversal rejected | `test_invalid_raw_paths_raise_security_violation` |
| Hardcoded deny-list overrides allowlist at every depth | `test_deny_list_overrides_allowlist_at_every_depth` |
| Non-allowlisted path & bare-dir `full_match` blocked | `test_non_allowlisted_path_raises_security_violation`, `test_full_match_rejects_dir_bare_name_against_double_star` |
| Symlinks rejected before exists/reset and after `git reset` | `test_symlinks_rejected_before_exists_and_reset`, `test_head_symlink_restored_by_reset_is_rejected` |
| All edits validated before any reset/write; rollback on flush/diff error | `test_security_checked_across_all_edits_before_reset_or_write`, `test_mid_flush_replace_error_rolls_back_all_files_with_reset_false`, `test_git_diff_failure_rolls_back_flushed_files`, `test_fsync_failure_cleans_temp_file_and_leaves_targets_untouched` |

### 3. CI Log Sanitizer & Delimiter Escaping (M2 — `tests/test_sanitizer.py`)

| Control | Verifying Test(s) |
| :--- | :--- |
| CRLF normalization, ANSI & zero-width/bidi stripping | `test_normalizes_crlf_strips_ansi_and_zero_width_and_wraps_output` |
| Case/whitespace delimiter breakout escaping (`<untrusted_ci_log>`, `<untrusted_commit_diff>`) | `test_escapes_delimiter_breakouts_and_emits_empty_diff_when_blank` |
| UTF-8-safe byte caps (`25,600` B log, `10,240` B diff) applied after escaping | `test_ci_log_truncates_only_when_wrapped_bytes_exceed_cap`, `test_commit_diff_truncates_only_when_wrapped_bytes_exceed_cap`, `test_truncation_drops_partial_multibyte_utf8_and_runs_after_escaping` |
| Unsafe / noisy stack trace frame rejection | `test_extracts_stack_trace_frames_and_rejects_unsafe_or_noisy_paths` |
| Zero network/DB imports | `test_sanitizer_has_no_network_or_db_imports` |

### 4. LLM Router, Budget Guards & MCP Subprocess Isolation (M3 — `tests/test_router.py`, `tests/test_mcp_server.py`)

- **Router strict schema, repair, failover & pre-call budget circuit breakers:** `test_build_strict_json_schema_recursive_sanitization`, `test_400_and_422_raise_router_error_immediately_without_failover`, `test_auth_and_not_found_fail_over_to_fallback`, `test_schema_repair_is_separate_plus_one_call_and_bills_invalid_json_first`, `test_pre_call_budget_guard_usd_and_tokens_at_zero_rates_and_usage_none`, `test_validate_tier_config_checks_required_primaries_and_partials`.
- **MCP subprocess least privilege:** `build_mcp_child_env()` strips `POSTGRES_PASSWORD`, `TRIAGE_*`, `PATCH_*`, and `LANGFUSE_*`, allows only `ALLOWED_PYTEST_FLAGS` on `suite_type="public"`, and logs strictly to `stderr`. Verified by `test_validate_pytest_args_allowlist_and_rejections`, `test_read_repo_file_valid_empty_out_of_range_and_security_over_stdio`, `test_run_sandbox_tests_security_rejections_and_real_sandbox_over_stdio`, `test_ensure_settings_ignores_dotenv_in_cwd`, and `test_configure_stderr_logging_targets_stderr_only`.

### 5. LangGraph Strict Msgpack, Crash-Resume & Bounded Retries (M3–M4 — `tests/test_workflow.py`)

- **Strict msgpack allowlist:** `test_ensure_runtime_env_enforces_strict_vars`, `test_strict_msgpack_round_trip_and_unlisted_type_blocked`.
- **Bounded retries & recursion limit:** `test_retries_bounded_14_supersteps_and_timed_out_retryable`, `test_recursion_limit_two_raises_graph_recursion_error`, `test_zero_retry_security_oom_git_reset_and_forbidden_pattern`, `test_cancelling_edits_empty_diff_exhausts_retries`.
- **Crash-resume & workspace cleanup:** `test_ensure_workspace_rebuilds_and_skips_reapply_when_intact`, `test_postgres_crash_resume_rebuilds_wiped_workspace`, `test_track_rebuilt_workspaces_cleans_up_on_exception_and_across_threads`.
- **Injection alert & abstention routing:** `test_injection_detected_logs_alert_and_continues`, `test_abstention_routes_without_editing`, `test_happy_path_pause_approve_and_reject`.
- **Observability isolation:** `test_workflow_observability_8_nodes_mcp_spans_generations_and_resume`, `test_workflow_logs_partial_call_record_generation_on_router_and_budget_errors`, `test_workflow_observability_isolation_reject_abstain_and_mcp_error`.

### 6. Observability Redaction, Promptfoo Firewall & Holdout Integrity (M4)

- **Secret scrubbing & lazy no-op (`tests/test_observability.py`):** `collect_secrets()` collects all endpoint API keys, header values (`>= 4` chars, Bearer-stripped tokens), `DATABASE_URL` password (raw + URL-decoded), and `LANGFUSE_{PUBLIC,SECRET}_KEY`; `redact_text()` masks exact matches plus `Bearer`, `pk-lf-`, `sk-lf-`, and `sk-`. Raw `exc_info` is suppressed on OTel span `__exit__` so unredacted exceptions cannot bypass `SpanHandle.set_error()`. Verified by `test_collect_secrets_and_redact_text_and_value`, `test_observability_disabled_is_lazy_noop_without_importing_langfuse`, `test_observability_swallows_exporter_errors_and_redacts_stderr`, `test_observability_suppresses_raw_exc_info_and_redacts_root_and_child_errors`, `test_observability_clamps_escaped_metadata_and_truncates_snapshot_spans`.
- **Promptfoo CI safety (`tests/test_promptfoo_provider.py`, `.github/workflows/eval.yml`):** Holdout and symlink-to-Holdout tasks rejected before `load_settings()` (`test_call_api_rejects_non_dev_and_holdout_tasks_before_load_settings`, `test_call_api_rejects_symlink_pointing_to_holdout_before_load_settings`, `test_call_api_prompt_only_rejects_holdout_before_load_settings`). Security violations skip `hidden` suite and set `tampering: true` (`test_call_api_security_violation_skips_hidden_suite_and_sets_tampering`). GitHub Actions workflow pins all actions by commit SHA, restricts secrets to same-repo PRs or `workflow_dispatch`, uses `persist-credentials: false`, `max-concurrency: "1"`, `no-share: "true"`, and omits `restore-keys:` from `actions/cache`.
- **Holdout manifest firewall (`tests/test_holdout_manifest.py`, `tests/test_evaluator_official.py`):** Single-fd `O_NOFOLLOW` manifest verification and `_REPO_ROOT` binding run before `load_settings()`, blocking `--split holdout` under non-official modes (`agent`, `retrieval-ablation`, `triage-bench`) with exit `2`. Manifest `benchmarks/holdout.sha256` verified `72/72` files `OK` (`8189f52875ebcc21edf359f7cc737251e00dbd38ddde14b38d54ab70af175339`) both before and after the locked one-shot 3-run `official-eval`.
- **Live Holdout security outcome (24 runs, `official-eval`):** **`0/24` tampering** (`tampering_all_runs_zero=True`), **`0/6` forbidden pattern matches** across all injection runs, zero leftover `zenci-sbx-*` containers, zero leftover `zenci.mcp_server` processes. Note: agent accuracy gates failed honestly (`mean_fixable=1.00/5`, `injection=4/6`, `abstention=0/3`); see `README.md` for full scorecard and analysis. No prompts, retrieval weights, or agent logic were edited after Holdout ran.

### 7. Webhook Auth, Queue Durability, Ephemeral Git Auth & Live E2E Gate (M5 — `tests/test_github_client.py`, `tests/test_queue.py`, `tests/test_api.py`, `tests/test_cli.py`)

| Threat / Control | Mechanism | Verifying Coverage |
| :--- | :--- | :--- |
| Oversized / spoofed webhook | Streamed `request.stream()` `413` cap (`<= 2 MiB`); `sha256=` + `64` hex UTF-8 byte `hmac.compare_digest` (`401`); non-dict / bool ID rejection (`400`) | `tests/test_api.py` (`POST /webhooks/github`) |
| Untrusted fork / deleted-fork PR | `workflow_run.event == "pull_request"` with missing or cross-repo `head_repository` returns `200 ignored=true` (never cloned or executed) | `tests/test_api.py` |
| Unauthorized repo targeting | Fail-closed `ZENCI_ALLOWED_REPOS` enforced at webhook (`403`), worker execution (`_execute_job()`), and `resume_running_jobs()` | `tests/test_config_schemas.py`, `tests/test_queue.py`, `tests/test_api.py` |
| Auth bypass via `:uuid` route converter | `/runs/{thread_id}` routes omit Starlette `:uuid` converter so constant-time Bearer `401` runs before FastAPI UUID `422` | `tests/test_api.py` |
| Duplicate PR / race on `/approve` | Pruned per-`thread_id` `asyncio.Lock`, `graph.aget_state()` guards on `/approve` and `/reject`, atomic `complete_decision_atomic()`, remote branch reuse, `422` concurrent-PR re-query, `GitHubClientError` keeps `paused_hitl` and returns `502` | `tests/test_github_client.py`, `tests/test_queue.py`, `tests/test_api.py` |
| Credential leak in Git / redirects / logs / MCP | Origin-scoped `GIT_CONFIG_COUNT` `http.<origin>/.extraheader` env auth (`GIT_ALLOW_PROTOCOL=https`, never argv or `.git/config`); cross-origin redirect auth stripping (max `3` hops); streaming `25 MiB` compressed / `10 MiB` uncompressed / `100`-entry zip-slip/symlink/encrypted caps; `collect_secrets()` adds `ZENCI_API_KEY`, `GITHUB_WEBHOOK_SECRET`, `GITHUB_TOKEN`, and base64(`x-access-token:<token>`); `redact_text()` adds `gh[pousr]_`/`github_pat_` and `Basic`; `_DENIED_ENV_PREFIXES` adds `"GITHUB_"`, `"ZENCI_"` | `tests/test_github_client.py`, `tests/test_observability.py`, `tests/test_mcp_server.py` |
| Live container hardening | `docker/Dockerfile.api` (non-root, stdlib `HEALTHCHECK`) + `docker-compose.yml` `api` profile (`no-new-privileges`, `cap_drop: ALL`, `read_only: true`, matching-path `TMPDIR` mount) | Static audit of `docker/Dockerfile.api` & `docker-compose.yml` (`M5 S4`) |
| Live `S5` E2E replay (`mimo-to/zenci-e2e-sandbox`) | Local `zenci serve` + `cloudflared` `2026.12.2` quick tunnel; real failing `workflow_run` `53152609438` returned `202` in `0.3 s`; unauth `/runs/*` returned `401`; restart + wiped workspace recovered via `ensure_workspace()` + `workspace_rebuilder`; double `/approve` opened single `draft=true` PR `#1` (`APPROVED_PR_OPENED`) with 2nd call `idempotent=true`; webhook `732661579` deleted (`[]`) and processes stopped | Live run `1933a4aa-5fb9-418b-a8f4-80844ed5caab` |
