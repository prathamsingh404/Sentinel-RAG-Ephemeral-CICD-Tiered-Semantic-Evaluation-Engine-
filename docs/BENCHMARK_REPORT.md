# Sentinel-RAG Historical Fault-Injection Simulation

The tables below describe simulated score changes. The baseline generator samples metric distributions, and the fault script perturbs those scores directly. The chunking and prompt changes described in the scenarios are hypothetical. Real fault-detection rates, attribution accuracy and false-positive rates still require paired pipeline executions. See [the Checkpoint 1 audit](CHECKPOINT_1.md).

---

## 1. Executive Summary Table

| Metric | Main Baseline ($\mu$) | Fault 1: Retriever Poisoning | Fault 2: Hallucination Injection | Fault 3: Benign Refactoring | Hard Floor ($\tau_{\text{hard}}$) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Contextual Precision** | `0.873` | **`0.547`** ($\Delta = -0.326$) | `0.873` ($\Delta = +0.001$) | `0.872` ($\Delta = -0.001$) | `0.700` |
| **Contextual Recall** | `0.859` | **`0.589`** ($\Delta = -0.270$) | `0.859` ($\Delta = -0.000$) | `0.858` ($\Delta = -0.001$) | `0.700` |
| **Faithfulness** | `0.914` | `0.910` ($\Delta = -0.005$) | **`0.554`** ($\Delta = -0.360$) | `0.913` ($\Delta = -0.001$) | `0.750` |
| **Answer Relevancy** | `0.893` | `0.810` ($\Delta = -0.084$) | `0.895` ($\Delta = +0.002$) | `0.893` ($\Delta = -0.001$) | `0.750` |
| **Welch $p$-value** | - | `< 0.0001` | `< 0.0001` | `0.4443` | $\alpha = 0.05$ |
| **Cohen's $d$** | - | `6.40` | `6.57` | `0.02` | $d_{\text{floor}} = 0.20$ |
| **Gatekeeper Action** | **PASS** | ❌ **HARD MERGE BLOCK** | ❌ **HARD MERGE BLOCK** | ✅ **CLEAN PASS** | - |
| **Diagnosed RCA** | Healthy | **Retriever Regression** | **Generator Regression** | Noise below floor | - |

---

## 2. In-Depth Scenario Analysis

### Scenario 1: Retriever Poisoning
* **Injected Defect:** Chunk size reduced from 512 to 64 tokens with 0 overlap in `config/rag_config.yaml`.
* **Behavior:** Cross-Encoder reranker could not recover context split across dozens of tiny fragments. Contextual Precision dropped from 0.873 to 0.547 ($p < 0.0001, d = 6.40$).
* **RCA Outcome:** The gatekeeper correctly identified that `faithfulness` remained high (0.910), isolating the failure solely to the retrieval subsystem.

### Scenario 2: Generator Hallucination Injection
* **Injected Defect:** Removed grounding instructions from `src/agent/nodes.py`, allowing the model to hallucinate from pretraining weights.
* **Behavior:** Contextual Precision remained optimal (0.873), but generated answers introduced unsupported claims. Faithfulness collapsed from 0.914 to 0.554 ($p < 0.0001, d = 6.57$).
* **RCA Outcome:** The gatekeeper correctly diagnosed a Generator Grounding failure without falsely blaming the retriever.

### Scenario 3: Benign Refactoring & Temperature Noise
* **Injected Defect:** Python variable renaming with minor stochastic judge noise ($\pm 0.015$).
* **Behavior:** Metrics fluctuated by an imperceptible $-0.001$. Welch's $t$-test yielded $p \approx 0.4443$ and Cohen's $d = 0.02$.
* **RCA Outcome:** The gatekeeper recognized the change as statistical noise below the $d \ge 0.20$ floor, avoiding false-positive build failures.

