# catalog-graph-rag

Questions like "which reports depend on this source column?" have exact answers, and
ordinary RAG is bad at them because the answer is three or four documents away from
anything the question mentions. This project puts a data catalog (tables, columns,
pipelines, reports, owners) into a graph. A language model turns the question into a
small query, and the graph answers it by walking the lineage.

I compared it with BM25 and vector retrieval on the same questions, using two small
local models (Llama 3.2 3B and Qwen2.5 Coder 1.5B): 1,080 scored answers in all. The
graph pipeline won by a wide margin. The [full comparison](results/model-runs/COMPARISON.md)
includes the failures.

## The idea

Lineage questions have exact answers, so the graph computes them and a language model
does not. The model's job is narrow: turn a question into a small validated structure,
then phrase the result.

```
question ──> planner (LLM) ──> CatalogQuery (validated) ──> graph traversal ──> paths ──> answer (LLM)
              rules or model     validated, never SQL         DuckDB recursive query        template or model
```

## Quick start

```sh
pip install -e ".[dev]"
catalog-graph build        # catalog.duckdb, two question sets and the baseline documents, under data/
catalog-graph ask "Which reports depend on support.subscriptions.started_on?"
catalog-graph query lineage "Revenue Overview" --direction upstream --target system --paths
catalog-graph query lineage "Revenue Overview" --direction upstream --target column --layer raw --answer
catalog-graph eval --system graph-rules
catalog-graph eval --system retrieval-bound --ks 5 8 10 20
pytest
```

`ask` prints the structured query it ran, every result, and the evidence path:

```
query    {"kind":"lineage","entity":"support.subscriptions.started_on","target_type":"report"}
5 results for reports downstream of support.subscriptions.started_on:
  - rpt_revenue_overview (3 steps)
  ...
Evidence:
  support.subscriptions.started_on -> stg.support_subscriptions.started_on -> core.fct_subscriptions.started_on -> rpt_revenue_overview
```

When it cannot tell what is being asked, it says so and exits with status 1; it does not guess.
Every command that reads the catalog tells you to run `catalog-graph build` first if it
has not been built yet. `catalog-graph --version` prints the installed version.

## Using a language model

`graph-rules` needs no model. The other systems talk to any OpenAI-compatible endpoint
(Ollama, LM Studio, vLLM or a hosted API), configured with environment variables:

| Variable | Default | Used by |
|---|---|---|
| `CATALOG_LLM_BASE_URL` | `http://localhost:11434/v1` (Ollama) | all model calls |
| `CATALOG_LLM_API_KEY` | `not-needed` | hosted APIs only |
| `CATALOG_LLM_MODEL` | none | `graph-llm`, `bm25-llm`, `vector-llm`, `ask --phrase` |
| `CATALOG_EMBED_MODEL` | none | `vector-llm` |

```sh
export CATALOG_LLM_BASE_URL=http://localhost:1234/v1      # LM Studio
export CATALOG_LLM_MODEL=llama-3.2-3b-instruct
catalog-graph ask "Who needs a heads-up before erp.customers.email changes?" --system graph-llm --phrase
catalog-graph eval --system graph-llm --questions data/questions_paraphrased.jsonl
```

If no model is set or the endpoint is down, `ask` and `eval` stop with a one-line error
naming what is missing; the graph planner abstains rather than guessing.

## Real-model results

Run on 16 November 2026 with two 4-bit models in LM Studio. These are exact-answer rates, and an abstention counts as wrong.

| Chat model | Set | graph-llm | bm25-llm | vector-llm |
|---|---|---:|---:|---:|
| llama-3.2-3b-instruct | Original | 69/120 (57.5%) | 40/120 (33.3%) | 40/120 (33.3%) |
| llama-3.2-3b-instruct | Paraphrased | 32/60 (53.3%) | 17/60 (28.3%) | 21/60 (35.0%) |
| qwen2.5-coder-1.5b-instruct-mlx | Original | 79/120 (65.8%) | 23/120 (19.2%) | 23/120 (19.2%) |
| qwen2.5-coder-1.5b-instruct-mlx | Paraphrased | 43/60 (71.7%) | 12/60 (20.0%) | 15/60 (25.0%) |

The [full report](results/model-runs/COMPARISON.md) separates lookup, one-hop, multi-hop and negative questions; includes F1, planner accuracy, abstentions, false positives, paired wins and baseline-winning examples; and measures both BM25 and vector answer-name coverage. Raw model requests and responses, per-question predictions, source/data hashes and exact dependency versions are included.

In the graph system, the model only plans the query. The answer set comes straight from the graph. These are two small models on a synthetic catalog, so I haven't tried hosted models or questions written by other people yet. Vector embeddings were computed once and cached, so the vector latency numbers leave that step out.

```sh
pip install -r requirements-benchmark.txt
pip install -e .
python scripts/benchmark_models.py \
  --model llama-3.2-3b-instruct \
  --model qwen2.5-coder-1.5b-instruct-mlx \
  --embed-model text-embedding-nomic-embed-text-v1.5 \
  --base-url http://localhost:1234/v1 \
  --out results/new-model-runs
python scripts/summarize_benchmark.py --runs results/new-model-runs
```

Use a fresh output directory for a new measurement. A matching existing directory resumes saved predictions.

`summarize_benchmark.py` re-audits a run before it writes the report: scores are recomputed
from the saved predictions, plans are rechecked against the gold queries, and the traces,
token totals and embeddings are checked. The data files must be the ones the run used; the
catalog database is compared by content, because DuckDB files are not byte-for-byte
reproducible. If the code has changed since the run, the report says so in a provenance
note; pass `--strict` to refuse instead. CI runs this audit on the saved results.

## Measurements without a model

These were run before the model comparison, with no language model involved.

### 1. Keyword retrieval has limited multi-hop answer-name coverage

For each question, what share of the correct answer names appear anywhere in the top-k
documents BM25 retrieves? This is literal answer-name coverage in retrieved context;
alias normalization and correct guesses can affect a reader's measured recall, so it is
a diagnostic rather than a mathematical ceiling. The figure in brackets is the share of
questions where every answer name was retrieved.

| Question set | lookup, k=5 | one hop, k=5 | multi-hop, k=5 | multi-hop, k=10 | multi-hop, k=20 |
|---|---:|---:|---:|---:|---:|
| Original wording (120) | 97% | 100% | 17% (0%) | 29% (3%) | 43% (23%) |
| Held-out wording (60) | 93% | 93% | 21% (0%) | 30% (0%) | 55% (33%) |

The documents contain every lineage fact (a test checks this), so low coverage is not
caused by omitted facts. The answer to "which reports depend on this source
column" sits three or four documents away from anything the question mentions. Given the
right query, the graph returns the complete answer set for the same questions, because it
follows the chain.
This table is BM25 only. The full report has both retrievers at k=5, 8, 10 and 20.

### 2. Rules do not generalise, which is the case for a model planner

| Graph system with the rule planner | planned correctly | exact answers | wrong answers | abstained |
|---|---:|---:|---:|---:|
| Original wording (120) | 100% | 100% | 0 | 0% |
| Held-out wording (60) | 0% | 0% | 0 | 100% |

The rules were written against the original phrasings and score perfectly on them, which
says nothing: that is fitting to my own templates. On 60 questions worded differently
they recognised none and abstained every time. They never gave a wrong answer, and an
abstention is scored as incorrect, including on questions whose true answer is "nothing".

### 3. Entity linking

The linker found the right entity first for 100% of the original questions and
100% of the held-out ones. The held-out figure was 88% until a unit test on a
separate hand-built graph exposed a bug (typos in dotted names were skipped whenever the
table name still matched). The fix was not derived from the held-out set, but the set had
already been run once, so treat 100% as optimistic. Both sets mention entities in fairly
regular ways; real questions will be harder.

`catalog-graph eval` runs one system on one question set. `scripts/benchmark_models.py`
runs the whole matrix, saves the raw traces and can resume where it stopped.

## What is in the catalog

`catalog-graph build` generates a synthetic warehouse, the same every time for a given seed:

| | |
|---|---|
| Source systems | 8 |
| Tables | 135 (40 raw, 40 staging, 30 core, 25 mart) |
| Columns | about 1,100 |
| Pipelines | 95, one per derived table |
| Reports | 40 |
| Owners | 12 |

Every derived column records the exact columns it is computed from. Some columns are
deliberate dead ends, so "does anything use X?" has true negative answers. All names
and people are invented.

## The question set

`data/questions.jsonl` holds 120 questions, 30 per group. Each has the structured query
that answers it and the exact answer set, both computed from the graph.

| Group | Example |
|---|---|
| lookup | Who owns the stg.erp_leads table? |
| one_hop | Which pipelines read column destination_city of the core.fct_fulfilment table directly? |
| multi_hop | Which dashboards ultimately use wms.employees.job_title? |
| negative | Which dashboards would break if the brand column in shop.products were removed? (answer: none) |

Eight of the negatives are near misses: the column flows through several tables but
never reaches a report.

`data/questions_paraphrased.jsonl` holds 60 more with looser wording ("blast radius",
"who needs a heads-up"), looser entity mentions ("total amount in billing orders") and
the occasional typo. It is a held-out set: the rules and the linker were written against
the original wording. Both sets are templated and written by one author, so the second is
a harder test, not an independent one.

## The baselines get the same facts

`data/documents.jsonl` restates the whole catalog as 278 text documents. Pipeline
documents spell out every column mapping and report documents list every column they
show; a test checks that no lineage fact is missing. So when retrieval loses on
multi-hop questions, it's because the answer needs several documents chained together,
not because a fact was missing.

## Layout

```
src/catalog_graph/
  model.py        nodes and edges
  generator.py    synthetic catalog
  store.py        DuckDB schema, exact-name resolution, traversal
  query.py        the only query shapes that will be executed
  questions.py    question set with ground truth
  paraphrases.py  held-out question set with different wording
  documents.py    text documents for the baseline
  linker.py       entity linking: exact, composed, fuzzy
  planner.py      question -> query: rules, or a model with validation and one retry
  llm.py          client for any OpenAI-compatible endpoint (standard library only)
  retrieval.py    BM25 and embedding retrieval
  systems.py      the graph system and the document-reading baseline
  answer.py       answer text with evidence; abstention message
  evaluate.py     metrics, answer-name coverage, linking accuracy, result files
  cli.py
tests/            hand-checked answers on a tiny graph, properties of the generated one,
                  scripted-model tests, a local OpenAI-compatible server for the client,
                  the command line end to end, and failure handling (dropped connections,
                  missing files, bad plans)
results/          every measured run, per question
docs/DESIGN.md    decisions, limits and what comes next
CHANGELOG.md      what changed between versions
```

## Limits

- Small local models only. I haven't measured hosted or larger models.
- Synthetic catalog. Models are wired to plausibly related inputs, but it is not a
  real warehouse and results on it will not transfer directly to one.
- Templated questions. Both sets come from templates by one author. Hand-written
  questions from other people are needed before the numbers mean much.
- One vector configuration. Dense retrieval is now measured with Nomic Embed Text
  v1.5 on the default inputs, without task prefixes, reranking or query expansion.
  This does not represent every vector RAG configuration.
- Column-level lineage only. Row filters and conditional logic are not modelled.
- The planner still fails sometimes. The model runs show invalid plans, abstentions and
  valid-but-wrong queries. Any prompt fixes need testing on fresh questions.

MIT licence.
