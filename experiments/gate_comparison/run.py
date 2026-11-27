"""Measure the repository gate on actual retrieval and prompt interventions."""

import argparse
import hashlib
import json
import math
import os
import platform
import re
import subprocess
import sys
import uuid
from contextlib import closing, contextmanager
from importlib.metadata import version
from pathlib import Path

import psycopg2
import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer
from psycopg2 import sql
from psycopg2.extensions import make_dsn

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))

from scripts.gatekeeper import compare_scores, load_config
from scripts.seed_ephemeral_db import embed_corpus, write_corpus
from src.agent.graph import build_sentinel_rag_graph
from src.agent.nodes import MockRuleBasedLLMClient
from src.config import load_rag_config
from src.sentinel_rag.db.retriever import HybridPGVectorRetriever, SentenceTransformerEmbedder
from src.sentinel_rag.reranker.cross_encoder import CrossEncoderReranker
from tests.eval_evaluators import evaluate_rag_case

MODEL = "google/flan-t5-small"
REVISION = "0fc9ddf78a1e988dac52e2dac162b0ede4fd74ab"
SCENARIOS = ("baseline", "repeat", "reverse_insert", "omit_schema",
             "stale_query", "omit_context", "summarize")


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


@contextmanager
def fresh_database():
    admin = os.environ["DATABASE_URL"]
    name = "gate_experiment_" + uuid.uuid4().hex
    with closing(psycopg2.connect(admin)) as conn:
        conn.autocommit = True
        with conn.cursor() as cur:
            ident = sql.Identifier(name)
            cur.execute(sql.SQL("CREATE DATABASE {} TEMPLATE template0").format(ident))
            try:
                yield make_dsn(admin, dbname=name)
            finally:
                cur.execute(sql.SQL("DROP DATABASE {}").format(ident))


class Generator(MockRuleBasedLLMClient):
    """Retain the graph's offline grading and rewrite rules, replace answer generation."""

    def __init__(self, scenario, model, tokenizer):
        self.scenario = scenario
        self.model = model
        self.tokenizer = tokenizer

    def generate(self, question, chunks):
        context = "\n\n".join(chunks)
        prompt = f"Use the passages to answer briefly and exactly.\nQuestion: {question}\nPassages:\n{context}"
        if self.scenario == "omit_context":
            prompt = f"Use the passages to answer briefly and exactly.\nQuestion: {question}\nPassages:\n"
        elif self.scenario == "summarize":
            prompt = f"Summarize these passages in one sentence.\nPassages:\n{context}"
        tokens = self.tokenizer(prompt, return_tensors="pt", truncation=True, max_length=512)
        with torch.inference_mode():
            output = self.model.generate(**tokens, do_sample=False, num_beams=1, max_new_tokens=32)
        return self.tokenizer.decode(output[0], skip_special_tokens=True).strip()


class StaleQuery:
    def __init__(self, retriever):
        self.retriever = retriever

    def retrieve_and_rerank(self, query, **options):
        return self.retriever.retrieve_and_rerank("What is the HTTP health check route?", **options)


def answer_hit(case, answer):
    return any(re.search(r"(?<![\w.])" + re.escape(alias) + r"(?!\w)", answer, re.I)
               for alias in case["aliases"])


def collect(directory):
    directory.mkdir(parents=True, exist_ok=False)
    os.environ.update(CI_EXACT_KNN="true", USE_LOCAL_EVALUATOR="true")
    torch.set_num_threads(4)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL, revision=REVISION).cpu().eval()
    tokenizer = AutoTokenizer.from_pretrained(MODEL, revision=REVISION)
    cases = read_json(HERE / "cases.json")
    paths = sorted({ROOT / case["source"] for case in cases})
    cfg = load_rag_config()
    retrieval = cfg["retrieval"]
    embedder = SentenceTransformerEmbedder(retrieval["embedding_model"])
    reranker = CrossEncoderReranker(cfg["reranker"]["model"])
    chunks = embed_corpus(paths, embedder, retrieval)
    corpus = {c["chunk_id"]: {"doc_id": c["doc_id"], "content": c["content"]} for c in chunks}
    for case in cases:
        assert any(c["doc_id"] == Path(case["source"]).stem and case["anchor"] in c["content"]
                   for c in chunks), case["id"]
    write_json(directory / "chunks.json", corpus)
    metadata = {
        "revision": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "model": MODEL, "model_revision": REVISION,
        "python": platform.python_version(), "platform": platform.platform(),
        "packages": {p: version(p) for p in ("torch", "transformers", "sentence-transformers",
                                             "langgraph", "scipy", "numpy", "psycopg2-binary")},
        "sha256_lf_utf8": {p.relative_to(ROOT).as_posix(): hashlib.sha256(
            p.read_text(encoding="utf-8").encode()).hexdigest() for p in [*paths, HERE / "cases.json"]},
    }
    with fresh_database() as db, (directory / "answers.jsonl").open("x", encoding="utf-8") as out:
        r = HybridPGVectorRetriever(db, embedder, reranker, **{k: retrieval[k] for k in
                                    ("top_k_initial", "top_k_final", "vec_weight", "lex_weight")})
        for scenario in SCENARIOS:
            rows = chunks
            if scenario == "reverse_insert":
                rows = chunks[::-1]
            elif scenario == "omit_schema":
                rows = [c for c in chunks if c["doc_id"] != "schema"]
            write_corpus(db, rows)
            if scenario == "baseline":
                with closing(psycopg2.connect(db)) as conn, conn.cursor() as cur:
                    cur.execute("SELECT current_setting('server_version'), extversion FROM pg_extension WHERE extname='vector'")
                    metadata["postgres"], metadata["pgvector"] = cur.fetchone()
                write_json(directory / "environment.json", metadata)
            graph = build_sentinel_rag_graph(StaleQuery(r) if scenario == "stale_query" else r,
                                             Generator(scenario, model, tokenizer))
            for case in cases:
                state = graph.invoke({"question": case["question"], "rewrite_count": 0, "generation_count": 0})
                row = {"scenario": scenario, "id": case["id"], "answer": state["generation"],
                       "ranked_chunks": [doc["chunk_id"] for doc in state["retrieved_docs"]],
                       "generations": state["generation_count"], "rewrites": state["rewrite_count"]}
                out.write(json.dumps(row) + "\n")
                out.flush()
            print(f"Completed {scenario}", flush=True)


def analyze(directory):
    cases = {c["id"]: c for c in read_json(HERE / "cases.json")}
    corpus = read_json(directory / "chunks.json")
    observations = {s: [] for s in SCENARIOS}
    os.environ["USE_LOCAL_EVALUATOR"] = "true"
    for line in (directory / "answers.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        case = cases[row["id"]]
        docs = [corpus[k] for k in row["ranked_chunks"]]
        scores = evaluate_rag_case(case["question"], row["answer"], case["reference"], [d["content"] for d in docs])
        evidence = any(d["doc_id"] == Path(case["source"]).stem and case["anchor"] in d["content"] for d in docs)
        observations[row["scenario"]].append(dict(id=row["id"], answer_hit=answer_hit(case, row["answer"]),
                                                  evidence_hit=evidence, **scores))
    cfg = load_config()
    for rows in observations.values():
        if {r["id"] for r in rows} != cases.keys() or len(rows) != len(cases):
            raise ValueError("Missing or duplicate cases")
    summary = {}
    for scenario, rows in observations.items():
        metrics = compare_scores(observations["baseline"], rows, cfg)
        for metric in metrics:
            if math.isinf(metric["cohens_d"]):
                metric["cohens_d"] = str(metric["cohens_d"])
        summary[scenario] = {
            "answer_hits": sum(r["answer_hit"] for r in rows), "evidence_hits": sum(r["evidence_hit"] for r in rows),
            "full_block": any(r["reasons"] for r in metrics),
            "floor_block": any(r["mean_pr"] < r["hard_floor"] for r in metrics),
            "drift": [r["metric"] for r in metrics if "drift" in r["reasons"]],
            "metrics": metrics,
        }
    return {"summary": summary, "cases": observations}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="New output directory for a run, or existing evidence to rescore")
    parser.add_argument("--analyze-only", action="store_true")
    args = parser.parse_args()
    if not args.analyze_only:
        collect(args.directory)
    result = analyze(args.directory)
    write_json(args.directory / "scores.json", result)
    for label, row in result["summary"].items():
        print(label, {k: v for k, v in row.items() if k != "metrics"})
