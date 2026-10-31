# Speculative Decoding: Multi-Token Speculation & Verification Dynamics

## 1. The Memory Bandwidth Memory-Wall
Autoregressive token generation in Large Language Models is strictly memory-bandwidth bound. Each forward pass generates exactly one token while transferring billions of weights across High Bandwidth Memory (HBM) to GPU cores, resulting in arithmetic intensities below 1 FLOP/byte.

## 2. Draft-Verification Dual State Model
Speculative decoding breaks this memory-bandwidth bottleneck by coupling a compact, lightweight draft model $\mathcal{M}_d$ with a full-parameter target verification model $\mathcal{M}_t$.
1. **Speculative Generation:** The draft model autoregressively generates $\gamma$ speculative tokens in rapid succession:
   $$\hat{x}_{t+1}, \dots, \hat{x}_{t+\gamma} \sim \mathcal{M}_d$$
2. **Parallel Target Verification:** The target model $\mathcal{M}_t$ evaluates all $\gamma$ candidate tokens concurrently in a single forward pass by constructing a batched causal attention mask.

## 3. Rejection Sampling & Distribution Invariance
To ensure the output distribution remains mathematically identical to sampling directly from the target model $\mathcal{M}_t$, speculative decoding applies modified rejection sampling. At each speculative step $i \in \{1, \dots, \gamma\}$:
* If $p_t(\hat{x}_i \mid x_{<i}) \ge p_d(\hat{x}_i \mid x_{<i})$, the token $\hat{x}_i$ is unconditionally accepted.
* If $p_t(\hat{x}_i \mid x_{<i}) < p_d(\hat{x}_i \mid x_{<i})$, the token is accepted with probability:
  $$\alpha = \frac{p_t(\hat{x}_i \mid x_{<i})}{p_d(\hat{x}_i \mid x_{<i})}$$
* Upon rejection, the draft sequence is truncated, and a replacement token is sampled from the adjusted normalized residual distribution:
  $$x_i \sim \max\left(0, p_t(x \mid x_{<i}) - p_d(x \mid x_{<i})\right)$$

This mathematical guarantee ensures 2.5x to 3.5x end-to-end latency speedups with zero degradation in generation perplexity or quality.

