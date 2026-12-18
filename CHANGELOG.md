# Changelog

## 0.3.0 (18 December 2026)

No change to the catalog, the question sets, the documents or any measured result: the
generator output is byte-for-byte the same, and CI still checks that.

### Fixed
- The model client now turns a dropped or reset connection into an `LLMError`. Before, a
  server that closed the socket mid-request raised a raw `ConnectionResetError` and could
  stop a benchmark run, and it was not retried.
- `catalog-graph query --max-hops 0` is now rejected as invalid (exit 2). It used to be
  ignored silently and run with the default of 64 hops.
- Upstream answers without a target type said "downstream objects upstream of ...";
  they now say "objects upstream of ...".
- `evaluate.linking_accuracy` no longer divides by zero when a question file has no
  questions in one of the groups.
- An owner query on a column that belongs to no table now gives a clear error instead of
  an `IndexError`.

### Added
- `catalog-graph query --layer raw|staging|core|mart`, the command-line form of
  `target_layer` (for example "original source columns behind this report").
- `catalog-graph --version`.
- A clear message, and exit status 1, when the catalog has not been built yet
  (`ask`, `eval`, `query`, `stats`), or when a model system has no model configured
  or cannot reach its endpoint. These used to end in a traceback.
- README section on configuring a model endpoint.
- Tests for all of the above, including the dropped-connection case. 83 tests in all.
- CI runs on Python 3.10, 3.12 and 3.13, caches pip, and smoke-tests the command line.

### Changed
- Docstrings no longer refer to "week 2"; the answer-name coverage docstring now matches
  the README (a diagnostic, not a strict ceiling).

## 0.2.0

Model comparison with Llama 3.2 3B and Qwen2.5 Coder 1.5B, paraphrased held-out set,
BM25 and vector baselines.
