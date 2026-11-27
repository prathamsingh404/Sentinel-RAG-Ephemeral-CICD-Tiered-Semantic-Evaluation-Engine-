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

## 2. How the scenarios work

| Scenario | Input to the gate | Expected blocking metrics |
|---|---|---|
| Lower retrieval scores | Subtract large offsets from precision and recall, a smaller offset from answer relevancy, and perturb faithfulness slightly. | Contextual precision, contextual recall and answer relevancy |
| Lower faithfulness | Subtract 0.25 to 0.45 from reference faithfulness scores and clip the result. | Faithfulness |
| Benign variation | Apply a small random perturbation to the four scores. | None |

The script uses a fixed seed and calls the same comparison function as the PR gate. The table in section 1 records a historical draw. Testing the effect of real chunking or prompt changes requires new retrieval and generation runs against a measured baseline.
