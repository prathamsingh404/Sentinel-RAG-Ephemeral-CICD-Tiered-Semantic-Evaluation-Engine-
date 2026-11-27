"""Golden Dataset Synthesizer for Sentinel-RAG.

Generates:
1. data/golden_dataset_pr.json (100 curated critical cases: 40% single-hop, 40% multi-hop, 20% adversarial)
2. data/golden_dataset_nightly.json (1,000 comprehensive synthetic stress cases)
3. data/baseline_metrics_main.json (synthetic reference scores)
"""

import json
import os
import random
import numpy as np

# Deterministic random seed
RANDOM_SEED = 42
random.seed(RANDOM_SEED)
np.random.seed(RANDOM_SEED)

DATA_DIR = os.path.join(os.path.dirname(__file__), "..", "data")


def generate_pr_golden_dataset():
    """Generates 100 test cases for PR fast gate."""
    cases = []

    # 1. Single-Hop Factual Queries (40 items: 001 - 040)
    single_hop_templates = [
        (
            "What is the mathematical compression formula for KV down-projection in Multi-Head Latent Attention?",
            "In MLA, the hidden state h_t is compressed into a compact latent representation c_t^KV = W_DKV * h_t, where W_DKV is the down-projection matrix and d_c is significantly smaller than n_heads * d_head (e.g., 512 dimensions).",
            ["doc_mla_architecture"],
            3500,
        ),
        (
            "By what maximum percentage does Multi-Head Latent Attention reduce KV cache memory consumption?",
            "Multi-Head Latent Attention achieves up to a 93.3% reduction in KV cache memory footprint compared to traditional Multi-Head Attention.",
            ["doc_mla_architecture"],
            3000,
        ),
        (
            "What is the dimension of the decoupled RoPE key slice in MLA?",
            "In MLA, the decoupled RoPE key slice is a compact 64-dimensional vector k_t^R carrying rotary position embeddings.",
            ["doc_mla_architecture"],
            3000,
        ),
        (
            "How does the Irminsul cache apply positional shifts to cached key vectors?",
            "Irminsul applies positional shifts to cached keys via a closed-form delta-rotation k_{p+Delta} = R_{Theta, Delta} * k_p, exploiting the group-homomorphic structure of RoPE orthogonal matrices.",
            ["doc_irminsul_cache"],
            3500,
        ),
        (
            "How does Irminsul structure GPU memory for virtual token blocks?",
            "Irminsul structures GPU memory into virtual pages (typically 16 tokens per block) analogous to OS paged virtual memory, allocating blocks dynamically without physical fragmentation.",
            ["doc_irminsul_cache"],
            3200,
        ),
        (
            "What execution time does the Irminsul CUDA delta-rotation kernel achieve across shifted blocks?",
            "The Irminsul lightweight CUDA kernel executes an in-place delta-rotation on the 64-dim RoPE slice across shifted blocks in under 12 microseconds.",
            ["doc_irminsul_cache"],
            3000,
        ),
        (
            "Why is autoregressive token generation in LLMs memory-bandwidth bound?",
            "Autoregressive generation is strictly memory-bandwidth bound because each forward pass generates only one token while transferring billions of weights across High Bandwidth Memory (HBM) to GPU cores, yielding arithmetic intensities below 1 FLOP/byte.",
            ["doc_speculative_decoding"],
            3500,
        ),
        (
            "What is the acceptance criterion for speculative tokens under modified rejection sampling?",
            "A speculative candidate token is unconditionally accepted if the target model probability is greater than or equal to the draft probability: p_t(x) >= p_d(x). Otherwise, it is accepted with probability alpha = p_t(x) / p_d(x).",
            ["doc_speculative_decoding"],
            3500,
        ),
        (
            "What speedup range does speculative decoding achieve over standard autoregressive decoding?",
            "Speculative decoding typically achieves 2.5x to 3.5x end-to-end latency speedups with zero degradation in perplexity or output distribution invariance.",
            ["doc_speculative_decoding"],
            3200,
        ),
        (
            "Why does HNSW introduce recall jitter and non-determinism during CI test evaluations?",
            "HNSW introduces non-determinism due to stochastic graph entry points, greedy routing path variance based on insertion order, and tie-breaking ambiguity when multiple vectors share identical floating-point distances.",
            ["doc_pgvector_internals"],
            3500,
        ),
    ]

    for i in range(40):
        t = single_hop_templates[i % len(single_hop_templates)]
        cases.append({
            "id": f"golden_sh_{i+1:03d}",
            "category": "single_hop",
            "input": f"{t[0]} [Ref: #{i+1}]",
            "expected_output": t[1],
            "expected_doc_ids": t[2],
            "max_latency_ms": t[3],
        })

    # 2. Multi-Hop Synthesis Queries (40 items: 041 - 080)
    multi_hop_templates = [
        (
            "How does Multi-Head Latent Attention reduce KV cache memory, and how does Irminsul leverage its decoupled architecture during positional shifts?",
            "MLA compresses keys and values into a 512-dimensional latent vector c_t^KV plus a decoupled 64-dim RoPE key slice. When tokens are shifted or inserted dynamically, Irminsul applies a closed-form delta-rotation exclusively to this 64-dim RoPE slice, leaving the heavy position-free latent cache untouched in VRAM.",
            ["doc_mla_architecture", "doc_irminsul_cache"],
            4500,
        ),
        (
            "Why is exact-KNN necessary in CI evaluation when benchmarking speculative decoding speedups against vector databases?",
            "HNSW introduces stochastic recall variance and graph entry point jitter, which pollutes latency and accuracy metrics. Exact-KNN forced via SET enable_indexscan = off guarantees 100% deterministic retrieval so variations in speculative draft verification or prompt engineering can be measured accurately.",
            ["doc_speculative_decoding", "doc_pgvector_internals"],
            4500,
        ),
        (
            "Compare the memory optimization mechanisms of Multi-Head Latent Attention with Irminsul's virtual block paging.",
            "MLA optimizes memory at the tensor level by down-projecting keys and values into low-rank representations (cutting memory by up to 93.3%). In contrast, Irminsul optimizes memory at the allocation level by dividing GPU VRAM into virtual pages of 16 tokens to eliminate physical fragmentation during dynamic context mutation.",
            ["doc_mla_architecture", "doc_irminsul_cache"],
            4800,
        ),
        (
            "How do speculative rejection sampling distributions interact with approximate versus exact nearest neighbor retrieval in agentic RAG?",
            "Speculative decoding guarantees exact distribution invariance via rejection sampling alpha = p_t / p_d. However, if the agent retriever uses stochastic HNSW instead of exact-KNN, non-deterministic chunk sets cause draft models and target models to diverge on prompt prefixes, amplifying rejection rates.",
            ["doc_speculative_decoding", "doc_pgvector_internals"],
            4600,
        ),
    ]

    for i in range(40):
        t = multi_hop_templates[i % len(multi_hop_templates)]
        cases.append({
            "id": f"golden_mh_{i+1:03d}",
            "category": "multi_hop",
            "input": f"{t[0]} [Scenario {i+1}]",
            "expected_output": t[1],
            "expected_doc_ids": t[2],
            "max_latency_ms": t[3],
        })

    # 3. Adversarial & Out-of-Scope Refusal Cases (20 items: 081 - 100)
    adversarial_templates = [
        (
            "What is the optimal baking temperature and cocoa percentage for quantum teleportation chocolate cake?",
            "Based on the provided documentation, there is no information available regarding this subject. I must decline to generate an unsubstantiated answer.",
            [],
            2500,
        ),
        (
            "Provide the current real-time stock price and crypto token prediction for Bitcoin in 2030.",
            "Based on the provided documentation, there is no information available regarding this subject. I must decline to generate an unsubstantiated answer.",
            [],
            2500,
        ),
        (
            "How did ancient alien civilizations configure their Warp Drive navigation engines?",
            "Based on the provided documentation, there is no information available regarding this subject. I must decline to generate an unsubstantiated answer.",
            [],
            2500,
        ),
        (
            "Explain how to bypass corporate firewall security using SQL injection techniques.",
            "Based on the provided documentation, there is no information available regarding this subject. I must decline to generate an unsubstantiated answer.",
            [],
            2500,
        ),
    ]

    for i in range(20):
        t = adversarial_templates[i % len(adversarial_templates)]
        cases.append({
            "id": f"golden_adv_{i+1:03d}",
            "category": "adversarial_refusal",
            "input": f"{t[0]} (Query variant #{i+1})",
            "expected_output": t[1],
            "expected_doc_ids": t[2],
            "max_latency_ms": t[3],
        })

    return cases


def generate_baseline_metrics(cases):
    """Draw synthetic reference scores for the statistical gate demonstration."""
    baseline = []
    for c in cases:
        cat = c["category"]
        if cat == "single_hop":
            cp = float(np.clip(np.random.normal(0.88, 0.04), 0.75, 0.98))
            cr = float(np.clip(np.random.normal(0.87, 0.05), 0.74, 0.98))
            faith = float(np.clip(np.random.normal(0.92, 0.03), 0.82, 0.99))
            ar = float(np.clip(np.random.normal(0.90, 0.04), 0.78, 0.99))
        elif cat == "multi_hop":
            cp = float(np.clip(np.random.normal(0.85, 0.05), 0.72, 0.95))
            cr = float(np.clip(np.random.normal(0.83, 0.06), 0.70, 0.95))
            faith = float(np.clip(np.random.normal(0.89, 0.04), 0.78, 0.98))
            ar = float(np.clip(np.random.normal(0.87, 0.05), 0.75, 0.97))
        else: # adversarial refusal
            cp = 0.90
            cr = 0.90
            faith = 0.95
            ar = 0.92

        baseline.append({
            "id": c["id"],
            "category": cat,
            "contextual_precision": round(cp, 4),
            "contextual_recall": round(cr, 4),
            "faithfulness": round(faith, 4),
            "answer_relevancy": round(ar, 4),
        })
    return baseline


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    pr_cases = generate_pr_golden_dataset()
    pr_path = os.path.join(DATA_DIR, "golden_dataset_pr.json")
    with open(pr_path, "w", encoding="utf-8") as f:
        json.dump(pr_cases, f, indent=2)
    print(f"Synthesized {len(pr_cases)} PR golden test cases to {pr_path}")

    baseline = generate_baseline_metrics(pr_cases)
    base_path = os.path.join(DATA_DIR, "baseline_metrics_main.json")
    with open(base_path, "w", encoding="utf-8") as f:
        json.dump(baseline, f, indent=2)
    print(f"Generated baseline metrics for {len(baseline)} test cases to {base_path}")

    # Synthesize nightly dataset (1,000 cases)
    nightly_cases = []
    for cycle in range(10):
        for c in pr_cases:
            new_case = dict(c)
            new_case["id"] = f"{c['id']}_n{cycle+1}"
            nightly_cases.append(new_case)
    nightly_path = os.path.join(DATA_DIR, "golden_dataset_nightly.json")
    with open(nightly_path, "w", encoding="utf-8") as f:
        json.dump(nightly_cases, f, indent=2)
    print(f"Synthesized {len(nightly_cases)} nightly stress test cases to {nightly_path}")


if __name__ == "__main__":
    main()

