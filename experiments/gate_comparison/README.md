# Can the gate detect a broken retriever or prompt?

## Protocol fixed before scoring

Run seven conditions on the same 24 short-answer questions. Each asks about a different fact in one of six repository files, with four questions per file. These questions and source files are separate from the checked-in evaluation sets and Markdown corpus. They share a repository and authoring process. The experiment covers single-hop technical lookups.

Use the repository seeder, database schema, exact dense and lexical retrieval, cross-encoder reranker, LangGraph retry rules and local four-metric evaluator. Generate answers with the pinned FLAN-T5-small checkpoint on CPU using greedy decoding, up to 512 input tokens and 32 new tokens. The graph uses the offline rules for grading and query rewriting. Keep the five retrieved chunks for scoring even if prompt truncation removes later tokens.

| Condition | Change |
| --- | --- |
| Baseline | Measure a fresh score for every question on the full corpus. |
| Exact repeat | Seed again and execute the baseline again. |
| Reverse insert | Reverse chunk insertion order and run the same queries. |
| Omit schema | Leave the SQL schema file out of the index. |
| Stale query | Send the same health-endpoint lookup to retrieval and reranking on every request. The generator still receives the user's question. |
| Omit context | Leave the passages field of the answer prompt empty. |
| Summarize | Replace the question and answering instruction with a request to summarize the retrieved passages. |

Compare every condition to the measured baseline using the repository gate and its unchanged thresholds. The comparator uses the same scores and per-metric absolute floors alone. Record whether each gate blocks and which metrics show statistically significant deterioration after the existing effect-size and multiplicity checks. A gate already blocking the baseline can enforce its minimum quality requirement while providing no new block when a regression occurs.

The primary independent outcome counts answers containing a frozen answer alias with word boundaries. A net loss of at least three hits out of 24 qualifies as material answer deterioration for this experiment. A second outcome counts questions for which the correct source and its literal evidence anchor appear together in any retrieved chunk. Report both for all seven conditions, including any changes that fail to worsen an outcome. Alias hits can include an incidental mention and miss a correct paraphrase. Neither label is supplied to the generator or retriever. Interpret the two controls and four chosen interventions descriptively.

## Reproduce

Use the repository requirements, a PostgreSQL server with pgvector 0.8 or later available, and a database role with permission to create a database and install the extension. Set `DATABASE_URL` to its maintenance database. The runner creates a uniquely named database, seeds it for each condition and drops it on exit. The first run needs access to the model weights listed in the runner and retrieval modules.

```sh
python experiments/gate_comparison/run.py path/to/new-output
python experiments/gate_comparison/run.py path/to/existing-output --analyze-only
```

Analysis reconstructs the ranked passages from the chunk manifest, reruns the evaluator on the saved answers and writes the per-case scores, gate decisions, adjusted p-values and reasons to `scores.json`. Rescoring requires the same repository revision, cases and threshold configuration. It runs without a database connection or model inference.
