# Changelog

## 0.3.0 (18 December 2026)

Bug fixes and hardening. The generator, the question sets and the baseline documents are
unchanged byte for byte, so every saved result still applies; the saved model runs were
not re-run, and their report now notes which source files have changed since.

### Fixed

- **The model planner now gets its corrective retry for plans that validate but cannot run.**
  In the saved runs, two plans asked for the "members" of a pipeline, passed validation, and
  the system then abstained. Such plans are now sent back with the reason ("only a system or
  a table has members, not a pipeline"), and a wrong `entity_type` guess is corrected from the
  candidate list instead of failing the lookup.
- **The LLM client retries a server that drops the connection.** A local server that hangs up
  mid-reply (common while it swaps models) raised `http.client.RemoteDisconnected` and ended
  the run. It is now retried and, if it keeps failing, reported as an `LLMError`. A reply body
  that is not UTF-8 JSON is handled the same way.
- **The document baseline abstains when retrieval fails.** An embedding server error in the
  vector retriever crashed the run instead of counting as an abstention.
- **An evaluation run survives one broken question.** An unexpected error is recorded on that
  question's row as an abstention, and the run continues.
- **The benchmark runner cannot reuse a stale prediction.** If a question failed, the previous
  question's full prediction could have been written to the checkpoint.
- **The summary audit works on a fresh checkout.** It compared the DuckDB file byte for byte,
  which never matches after a rebuild, so it always failed. The catalog is now pinned by a
  content digest (`GraphStore.content_digest()`), new runs record it, and older runs are
  checked through the data files that pin the catalog. Its checks no longer use `assert`, so
  `python -O` cannot skip them. Source changes since a run are reported (or refused with
  `--strict`) instead of stopping the audit, and the report no longer states a test count it
  did not measure.
- **Clear errors instead of tracebacks** for a missing database or question file, a model
  system with no model configured, and a blank entity name.
- `catalog-graph query --max-hops 0` was silently treated as "no limit"; it is now rejected.
  Lineage options given to an owner or members query were silently ignored; they are now an error.
- Answers for upstream lineage with no target type read "downstream objects upstream of ...";
  they now read "objects upstream of ...".
- `catalog-graph build` removes a leftover `catalog.duckdb.wal` as well as the old database.
- Linking-accuracy evaluation no longer divides by zero when a question file lacks a group.
- Hand-built catalogs: a column with no table no longer breaks the linker or the owner lookup.
- BM25 no longer divides by zero on a corpus of empty documents.
- A corrupt or mismatched embedding cache is rebuilt instead of crashing, and the cache is
  written atomically.

### Added

- `catalog-graph query --layer raw|staging|core|mart` (target layer was only reachable via `--json`).
- `catalog-graph query --answer`: the plain-language answer with every evidence path.
- `--k` for `ask` and `eval` (documents the reader sees) and `--ks` for `eval --system retrieval-bound`.
- `catalog-graph --version`.
- `catalog_graph.query.shape_error()`: which query kinds can start from which entity types,
  shared by the store and the model planner.
- 31 tests for the cases above (`tests/test_robustness.py`), plus command-line and
  dropped-connection tests: 114 tests in all.
- A README section on pointing the model systems at an OpenAI-compatible server.
- CI runs on Python 3.10, 3.12 and 3.13, caches pip, smoke-tests the command line and
  re-audits the saved model runs.

### Changed

- Loading a catalog uses one bulk insert per table instead of one insert per row: a full build went from 14.0 to 11.5 seconds here.
- `retrieval_bound` documentation matches the README: it is a coverage diagnostic, not a ceiling.
- Docstrings no longer refer to "week 2".

## 0.2.0

Real-model comparison of graph planning against BM25 and vector retrieval with two local
models, with full traces and an audit script.
