import json

from catalog_graph.cli import main


def test_build_then_query(tmp_path, capsys):
    out = tmp_path / "data"
    assert main(["build", "--out", str(out), "--per-group", "8"]) == 0
    assert {p.name for p in out.iterdir()} == {"catalog.duckdb", "questions.jsonl", "questions_paraphrased.jsonl", "documents.jsonl"}
    first = json.loads((out / "questions.jsonl").read_text().splitlines()[0])
    capsys.readouterr()

    db = str(out / "catalog.duckdb")
    assert main(["query", "--db", db, "--as-json", "--json", json.dumps(first["gold_query"])]) == 0
    result = json.loads(capsys.readouterr().out)
    assert sorted(h["qualified_name"] for h in result["hits"]) == first["answers"]

    assert main(["query", "lineage", "crm.nope.nope", "--db", db]) == 1
    assert "no catalog entity" in capsys.readouterr().err
    assert main(["query", "--db", db, "--json", '{"kind": "lineage", "entity": "x", "max_hops": 0}']) == 2
    assert main(["stats", "--db", db]) == 0


def test_ask_and_eval(tmp_path, capsys):
    data, results = tmp_path / "data", tmp_path / "results"
    assert main(["build", "--out", str(data), "--per-group", "8"]) == 0
    question = json.loads((data / "questions.jsonl").read_text().splitlines()[0])["question"]
    capsys.readouterr()

    assert main(["ask", question, "--data", str(data)]) == 0
    assert "query    {" in capsys.readouterr().out
    assert main(["ask", "Blast radius of everything?", "--data", str(data)]) == 1
    assert "could not work out" in capsys.readouterr().out

    assert main(["eval", "--system", "graph-rules", "--data", str(data), "--out", str(results)]) == 0
    saved = json.loads((results / "graph-rules__questions.json").read_text())
    assert saved["summary"]["overall"]["questions"] == 32 and saved["meta"]["system"] == "graph-rules" and len(saved["rows"]) == 32
    assert main(["eval", "--system", "retrieval-bound", "--data", str(data), "--out", str(results)]) == 0
    assert main(["eval", "--system", "linking", "--data", str(data), "--out", str(results), "--questions", str(data / "questions_paraphrased.jsonl")]) == 0
    assert (results / "linking__questions_paraphrased.json").exists()


def test_query_options_and_friendly_errors(tmp_path, capsys):
    out = tmp_path / "data"
    assert main(["build", "--out", str(out), "--per-group", "4"]) == 0
    db = str(out / "catalog.duckdb")
    capsys.readouterr()

    # --layer narrows a lineage query to one warehouse layer
    assert main(["query", "lineage", "Revenue Overview", "--db", db, "--direction", "upstream", "--target", "column", "--layer", "raw", "--as-json"]) == 0
    hits = json.loads(capsys.readouterr().out)["hits"]
    assert hits and all(h["qualified_name"].split(".")[0] not in ("stg", "core", "mart") for h in hits)
    assert main(["query", "lineage", "Revenue Overview", "--db", db, "--layer", "raw"]) == 2     # a layer needs a table or column target
    assert "target_layer" in capsys.readouterr().err

    # --max-hops 0 is rejected, not silently ignored
    assert main(["query", "lineage", "Revenue Overview", "--db", db, "--max-hops", "0"]) == 2

    # a missing catalog explains what to do instead of raising
    missing = tmp_path / "nowhere"
    assert main(["stats", "--db", str(missing / "catalog.duckdb")]) == 1
    assert "catalog-graph build" in capsys.readouterr().err
    assert main(["ask", "Who owns crm.customers?", "--data", str(missing)]) == 1
    assert main(["query", "owner", "x", "--db", str(missing / "catalog.duckdb")]) == 1


def test_model_systems_without_a_model_fail_cleanly(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("CATALOG_LLM_MODEL", raising=False)
    monkeypatch.delenv("CATALOG_EMBED_MODEL", raising=False)
    data = tmp_path / "data"
    assert main(["build", "--out", str(data), "--per-group", "4"]) == 0
    question = json.loads((data / "questions.jsonl").read_text().splitlines()[0])["question"]
    capsys.readouterr()
    # every model system stops with a clear error that names the setting to fix
    assert main(["ask", question, "--system", "graph-llm", "--data", str(data)]) == 1
    assert "CATALOG_LLM_MODEL" in capsys.readouterr().err
    assert main(["ask", question, "--system", "vector-llm", "--data", str(data)]) == 1
    assert "CATALOG_LLM_MODEL" in capsys.readouterr().err
    # with a chat model but no embedding model, the vector baseline names the missing one
    monkeypatch.setenv("CATALOG_LLM_MODEL", "some-chat-model")
    assert main(["ask", question, "--system", "vector-llm", "--data", str(data)]) == 1
    assert "CATALOG_EMBED_MODEL" in capsys.readouterr().err


def test_version(capsys):
    import pytest
    from catalog_graph import __version__
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0 and __version__ in capsys.readouterr().out
