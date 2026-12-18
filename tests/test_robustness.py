"""Failure handling and edge cases: what happens when inputs, models or files are not as expected.

Every test here pins down a bug that existed in 0.2.0 or a guard added with 0.3.0.
"""

import json
import socket
import threading

import pytest
from pydantic import ValidationError

from catalog_graph import Catalog, CatalogQuery, GraphStore, Node, evaluate
from catalog_graph.answer import describe, render
from catalog_graph.cli import main
from catalog_graph.documents import build_documents
from catalog_graph.linker import EntityLinker
from catalog_graph.llm import LLMClient, LLMError
from catalog_graph.planner import LLMPlanner
from catalog_graph.query import shape_error
from catalog_graph.questions import Question
from catalog_graph.retrieval import BM25Retriever, EmbeddingRetriever
from catalog_graph.systems import DocumentSystem, GraphSystem, Prediction

from conftest import tiny_catalog
from test_week2 import ScriptedClient


# ---- query shapes --------------------------------------------------------------------------------

def test_blank_entities_are_rejected_and_padding_is_trimmed():
    with pytest.raises(ValidationError):
        CatalogQuery(kind="owner", entity="   ")
    assert CatalogQuery(kind="owner", entity="  core.dim_customer ").entity == "core.dim_customer"


@pytest.mark.parametrize("kind, entity_type, ok", [
    ("members", "table", True), ("members", "system", True), ("members", "pipeline", False), ("members", "column", False),
    ("owner", "column", True), ("owner", "report", True), ("owner", "system", False), ("owner", "owner", False),
    ("lineage", "report", True), ("lineage", "owner", False),
])
def test_shape_error_says_which_starts_make_sense(kind, entity_type, ok):
    assert (shape_error(kind, entity_type) is None) == ok


def test_store_reports_a_query_that_cannot_run(tiny):
    for query, message in ((dict(kind="members", entity="pl_stg"), "members"),
                           (dict(kind="owner", entity="crm", entity_type="system"), "no owner"),
                           (dict(kind="lineage", entity="Asha Verma"), "lineage starts")):
        with pytest.raises(ValueError, match=message):
            tiny.execute(CatalogQuery(**query))


# ---- the model planner -------------------------------------------------------------------------

def test_llm_planner_retries_a_plan_that_validates_but_cannot_run(tiny):
    """0.2.0 accepted "members of a pipeline" and the system then abstained; now the model gets one correction."""
    question = "Which tables does pl_stg read from?"
    good = '{"kind": "lineage", "entity": "pl_stg", "direction": "upstream", "target_type": "table", "max_hops": 1}'
    client = ScriptedClient('{"kind": "members", "entity": "pl_stg"}', good)
    plan = LLMPlanner(tiny, client).plan(question)
    assert plan.attempts == 2 and plan.query.kind == "lineage"
    assert "only a system or a table has members" in client.seen[1][-1]["content"]
    assert GraphSystem(tiny, LLMPlanner(tiny, ScriptedClient(good))).ask(question).answers == ["crm.customers"]


def test_llm_planner_corrects_a_wrong_entity_type(tiny):
    reply = '{"kind": "owner", "entity": "rpt_churn", "entity_type": "table"}'
    plan = LLMPlanner(tiny, ScriptedClient(reply)).plan("Who owns rpt_churn?")
    assert plan.query.entity_type == "report"
    assert tiny.execute(plan.query).names == ["Asha Verma"]


# ---- the store -----------------------------------------------------------------------------------

def test_read_only_store_needs_an_existing_database(tmp_path):
    with pytest.raises(FileNotFoundError, match="catalog-graph build"):
        GraphStore(str(tmp_path / "missing.duckdb"), read_only=True)
    assert not (tmp_path / "missing.duckdb").exists()      # and does not leave an empty file behind


def test_content_digest_identifies_the_catalog_not_the_file(tmp_path):
    with GraphStore(str(tmp_path / "a.duckdb")) as store:
        store.load(tiny_catalog())
        on_disk = store.content_digest()
    memory = GraphStore()
    memory.load(tiny_catalog())
    assert memory.content_digest() == on_disk
    changed = tiny_catalog()
    changed.add(Node("owner", "Someone Else", "Someone Else"))
    memory.load(changed)
    assert memory.content_digest() != on_disk


def test_bulk_load_keeps_every_field(tiny):
    row = tiny.con.execute("SELECT type, qualified_name, name, json_extract_string(attrs, '$.layer') FROM nodes WHERE id = 'table:core.dim_customer'").fetchone()
    assert row == ("table", "core.dim_customer", "dim_customer", "core")
    assert tiny.con.execute("SELECT via FROM edges WHERE src = 'column:core.dim_customer.email'").fetchone() == (None,)
    empty = GraphStore()
    empty.load(Catalog())
    assert empty.counts() == {}


def test_a_column_without_a_table_has_no_owner_and_does_not_break_linking():
    catalog = Catalog()
    catalog.add(Node("column", "loose.thing.value", "value", attrs={"table": "loose.thing"}))
    store = GraphStore()
    store.load(catalog)
    with pytest.raises(ValueError, match="belongs to no table"):
        store.execute(CatalogQuery(kind="owner", entity="loose.thing.value"))
    assert [c.qualified_name for c in EntityLinker(store).link("Who owns loose.thing.value?")] == ["loose.thing.value"]


# ---- answers -------------------------------------------------------------------------------------

def test_answer_wording_follows_the_direction(tiny):
    assert describe(CatalogQuery(kind="lineage", entity="rpt_exec", direction="upstream")) == "objects upstream of rpt_exec"
    text = render(tiny.lineage("rpt_exec", direction="upstream", max_hops=1))
    assert text.startswith("1 result for objects directly upstream of rpt_exec")


# ---- the HTTP client -----------------------------------------------------------------------------

def _dropping_server(drops: int):
    """A server that closes the first `drops` connections without answering, then answers properly."""
    listener = socket.socket()
    listener.bind(("127.0.0.1", 0))
    listener.listen()
    state = {"seen": 0}

    def serve():
        while True:
            try:
                conn, _ = listener.accept()
            except OSError:
                return
            with conn:
                conn.recv(65536)
                state["seen"] += 1
                if state["seen"] <= drops:
                    continue      # hang up: the client sees RemoteDisconnected
                body = json.dumps({"choices": [{"message": {"content": "ok"}}]}).encode()
                conn.sendall(b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: %d\r\nConnection: close\r\n\r\n%s" % (len(body), body))

    threading.Thread(target=serve, daemon=True).start()
    return f"http://127.0.0.1:{listener.getsockname()[1]}/v1", state, listener


def test_client_retries_a_dropped_connection_and_wraps_the_error():
    url, state, listener = _dropping_server(drops=1)
    try:
        assert LLMClient(base_url=url, model="m", retries=1).chat([{"role": "user", "content": "x"}]) == "ok"
        assert state["seen"] == 2
    finally:
        listener.close()
    url, state, listener = _dropping_server(drops=10)
    try:
        with pytest.raises(LLMError):      # 0.2.0 leaked http.client.RemoteDisconnected here
            LLMClient(base_url=url, model="m", retries=1).chat([{"role": "user", "content": "x"}])
    finally:
        listener.close()


# ---- retrieval and the document system -----------------------------------------------------------

@pytest.fixture()
def docs():
    return build_documents(tiny_catalog())


def test_document_system_abstains_when_retrieval_fails(tiny, docs):
    class BrokenRetriever:
        def search(self, query, k=5):
            raise LLMError("embedding server is down")

    pred = DocumentSystem(tiny, BrokenRetriever(), ScriptedClient()).ask("Which reports use crm.customers?")
    assert pred.abstained and "retrieval failed" in pred.error


def test_embedding_cache_that_is_corrupt_or_stale_is_rebuilt(docs, tmp_path):
    cache = tmp_path / "vectors.json"
    cache.write_text("{not json")
    EmbeddingRetriever(docs, ScriptedClient(), cache=cache)
    assert json.loads(cache.read_text())["ids"] == [d["id"] for d in docs]
    cache.write_text(json.dumps({"model": "scripted-embed", "ids": [d["id"] for d in docs], "vectors": [[1.0]]}))      # wrong length
    EmbeddingRetriever(docs, ScriptedClient(), cache=cache)
    assert len(json.loads(cache.read_text())["vectors"]) == len(docs)
    assert not list(tmp_path.glob("*.tmp"))


def test_bm25_copes_with_empty_input():
    assert BM25Retriever([]).search("anything") == []
    assert BM25Retriever([{"id": "a", "title": "", "text": ""}]).search("anything") == []


# ---- evaluation ----------------------------------------------------------------------------------

def test_one_failing_question_does_not_end_the_run(tiny):
    class Flaky:
        planner = None

        def __init__(self):
            self.calls = 0

        def ask(self, question):
            self.calls += 1
            if self.calls == 1:
                raise RuntimeError("boom")
            return Prediction(["rpt_churn"])

    qs = [Question(f"q{i}", "multi_hop", "q", dict(kind="lineage", entity="crm.customers.email", target_type="report"), ["rpt_churn"], "report") for i in range(2)]
    rows = evaluate.run(Flaky(), qs)
    assert rows[0].abstained and "RuntimeError: boom" in rows[0].error
    assert rows[1].exact


def test_linking_accuracy_skips_groups_with_no_questions(tiny):
    q = Question("l1", "lookup", "Who owns core.dim_customer?", dict(kind="owner", entity="core.dim_customer"), ["Omar Haddad"], "owner")
    result = evaluate.linking_accuracy(EntityLinker(tiny), [q], tiny)
    assert set(result) == {"lookup", "overall"} and result["overall"]["top1"] == 1.0


def test_retrieval_bound_rejects_meaningless_k(docs):
    with pytest.raises(ValueError):
        evaluate.retrieval_bound(BM25Retriever(docs), [], ks=(0,))


# ---- command line --------------------------------------------------------------------------------

@pytest.fixture()
def tiny_db(tmp_path):
    path = tmp_path / "catalog.duckdb"
    with GraphStore(str(path)) as store:
        store.load(tiny_catalog())
    return path


def test_cli_explains_a_missing_database(tmp_path, capsys):
    assert main(["stats", "--db", str(tmp_path / "nope.duckdb")]) == 1
    assert "catalog-graph build" in capsys.readouterr().err
    assert main(["ask", "Who owns core.dim_customer?", "--data", str(tmp_path)]) == 1
    assert "catalog-graph build" in capsys.readouterr().err


def test_cli_rejects_lineage_flags_on_other_queries(tiny_db, capsys):
    assert main(["query", "owner", "core.dim_customer", "--direction", "upstream", "--db", str(tiny_db)]) == 2
    assert "--direction applies to lineage queries only" in capsys.readouterr().err
    assert main(["query", "lineage", "crm.customers.email", "--max-hops", "0", "--db", str(tiny_db)]) == 2      # 0.2.0 ignored a 0


def test_cli_layer_and_answer_options(tiny_db, capsys):
    assert main(["query", "lineage", "rpt_exec", "--direction", "upstream", "--target", "column", "--layer", "raw", "--db", str(tiny_db)]) == 0
    out = capsys.readouterr().out
    assert "crm.customers.name" in out and "crm.customers.city" in out and "stg." not in out
    assert main(["query", "lineage", "crm.customers.email", "--target", "report", "--answer", "--db", str(tiny_db)]) == 0
    out = capsys.readouterr().out
    assert out.startswith("1 result for reports downstream of crm.customers.email") and "Evidence:" in out


def test_cli_model_systems_say_what_to_configure(tiny_db, monkeypatch, capsys):
    monkeypatch.delenv("CATALOG_LLM_MODEL", raising=False)
    for system in ("graph-llm", "bm25-llm", "vector-llm"):
        assert main(["ask", "Who owns core.dim_customer?", "--system", system, "--data", str(tiny_db.parent)]) == 1
        assert "CATALOG_LLM_MODEL" in capsys.readouterr().err


def test_cli_version(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    from catalog_graph import __version__
    assert capsys.readouterr().out.strip() == f"catalog-graph {__version__}"
