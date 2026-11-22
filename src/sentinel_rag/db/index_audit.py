"""Measure HNSW neighbor overlap and warm-session SQL latency on a single snapshot."""

import argparse
import hashlib
import json
import math
import os
import platform
from importlib.metadata import version
from pathlib import Path
from statistics import mean
from time import perf_counter

from .retriever import MODEL, REVISION, SentenceTransformerEmbedder, dense_search, snapshot, vector_literal

ROOT = Path(__file__).resolve().parents[3]
PROBES = ROOT / "tests/fixtures/cp1_index_queries.txt"
OUTPUT = ROOT / "artifacts/checkpoint_1_index_audit.json"


def read_queries(path=PROBES):
    queries = [q.strip() for q in path.read_text(encoding="utf-8").splitlines() if q.strip()]
    if len(queries) != 50 or len(set(queries)) != 50:
        raise ValueError("The Checkpoint 1 audit requires exactly 50 distinct queries")
    return queries


def verify_plan(plan, exact):
    nodes = [plan]
    scans = []
    while nodes:
        node = nodes.pop()
        if node.get("Relation Name") == "rag_chunks":
            scans.append((node["Node Type"], node.get("Index Name")))
        nodes.extend(node.get("Plans", []))
    required = ("Seq Scan", None) if exact else ("Index Scan", "idx_chunks_hnsw")
    if scans != [required]:
        raise RuntimeError(f"Expected {required}, observed {scans}")
