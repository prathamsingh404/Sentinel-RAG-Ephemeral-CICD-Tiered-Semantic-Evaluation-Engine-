# Mathematical & Statistical Foundations of Sentinel-RAG

## 1. RAG Triad Decomposition

Four metrics help localize changes. The equations describe target properties. The local evaluator uses lexical proxies for evidence support.

### 1.1 Contextual Precision ($\mathcal{M}_{\text{CP}}$)
Measures the ranking quality of retrieved chunks $[c_1, \dots, c_K]$. A higher score indicates that relevant chunks appear earlier in the top-$K$ sequence:

$$\mathcal{M}_{\text{CP}} = \frac{1}{\sum_{k=1}^{K} r_k} \sum_{k=1}^{K} \left( \frac{\sum_{i=1}^{k} r_i}{k} \times r_k \right)$$

where $r_k \in \{0, 1\}$ is the relevance indicator of chunk $c_k$ with respect to the expected ground-truth facts.

### 1.2 Contextual Recall ($\mathcal{M}_{\text{CR}}$)
Measures the proportion of atomic ground-truth propositions $\mathcal{E}(y^*) = \{e_1, \dots, e_p\}$ entailed by the retrieved context $C$:

$$\mathcal{M}_{\text{CR}} = \frac{|\{e_i \in \mathcal{E}(y^*) \mid C \models e_i\}|}{|\mathcal{E}(y^*)|}$$

### 1.3 Faithfulness / Groundedness ($\mathcal{M}_{\text{Faith}}$)
Evaluates whether generated atomic claims $\mathcal{C}(y) = \{s_1, \dots, s_m\}$ are strictly supported by context $C$:

$$\mathcal{M}_{\text{Faith}} = \frac{|\{s_j \in \mathcal{C}(y) \mid C \models s_j\}|}{|\mathcal{C}(y)|}$$

### 1.4 Answer Relevancy ($\mathcal{M}_{\text{AR}}$)
For local scoring, let $Q$ be the significant query tokens and $A$ the answer tokens. A matching expected refusal has a separate scoring rule.

$$\mathcal{M}_{\text{AR}} = \frac{|Q \cap A|}{|Q|}$$

---

## 2. Statistical Drift Gating & Noise Filtering

Comparing mean evaluation scores $\bar{X}_{\text{PR}}$ directly against a hard threshold causes flaky CI builds due to stochastic LLM judge variance. Sentinel-RAG implements a two-sample hypothesis testing framework.

### 2.1 Welch's Two-Sample t-Test
Given baseline scores $X_{\text{base}} = \{x_1, \dots, x_{n_1}\}$ and candidate PR scores $X_{\text{PR}} = \{y_1, \dots, y_{n_2}\}$ over $n = 100$ test cases, Welch's $t$-statistic for unequal variances ($\sigma_{\text{base}}^2 \neq \sigma_{\text{PR}}^2$) is:

$$t = \frac{\bar{X}_{\text{PR}} - \bar{X}_{\text{base}}}{\sqrt{\frac{s_{\text{PR}}^2}{n_2} + \frac{s_{\text{base}}^2}{n_1}}}$$

Degrees of freedom $\nu$ are approximated using the **Welch–Satterthwaite equation**:

$$\nu \approx \frac{\left(\frac{s_{\text{PR}}^2}{n_2} + \frac{s_{\text{base}}^2}{n_1}\right)^2}{\frac{s_{\text{PR}}^4}{n_2^2(n_2 - 1)} + \frac{s_{\text{base}}^4}{n_1^2(n_1 - 1)}}$$

The one-tailed $p$-value for performance degradation ($\bar{X}_{\text{PR}} < \bar{X}_{\text{base}}$) is:

$$p_{\text{degraded}} = \begin{cases} \frac{1}{2} p_{\text{two-sided}}(t, \nu) & \text{if } t < 0 \\ 1 - \frac{1}{2}p_{\text{two-sided}}(t,\nu) & \text{if } t \ge 0 \end{cases}$$

### 2.2 Cohen's $d$ Pooled Effect Size
To eliminate false-positive test blocks caused by statistically significant but practically negligible differences (e.g., $\Delta = -0.002$), we compute the standardized effect size:

$$d = \frac{\bar{X}_{\text{base}} - \bar{X}_{\text{PR}}}{s_{\text{pooled}}}$$

where pooled standard deviation is:

$$s_{\text{pooled}} = \sqrt{\frac{(n_1 - 1)s_{\text{base}}^2 + (n_2 - 1)s_{\text{PR}}^2}{n_1 + n_2 - 2}}$$

A regression is only actionable if $d \ge 0.20$ (exceeding Cohen's small-effect threshold).

### 2.3 Holm-Bonferroni Family-Wise Error Rate (FWER) Control
Testing $m = 4$ metrics simultaneously at $\alpha = 0.05$ would give the following uncorrected FWER for four independent true null hypotheses:

$$\text{FWER} = 1 - (1 - \alpha)^4 \approx 18.5\%$$

We apply Holm-Bonferroni step-down correction:
1. Sort raw $p$-values in ascending order: $p_{(1)} \le p_{(2)} \le p_{(3)} \le p_{(4)}$.
2. For each rank $k \in \{1, 2, 3, 4\}$, test against adjusted significance threshold:
   $$\alpha_k = \frac{\alpha}{m - k + 1}$$
3. Reject in order while $p_{(k)} < \alpha_k$. Stop at the first non-rejection. Hard floors are evaluated separately.

Welch’s reference distribution assumes independent samples. These templated cases share questions and answers. Treat the resulting p-values as gate statistics. Production false-positive rates require evaluation on independent, representative queries. [SciPy t-test reference](https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.ttest_ind.html)
