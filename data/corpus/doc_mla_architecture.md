# Multi-Head Latent Attention (MLA) Architecture

## 1. Overview and Core Motivation
Standard Multi-Head Attention (MHA) creates a massive memory bottleneck during Large Language Model (LLM) inference due to the linear scaling of the Key-Value (KV) cache with sequence length and batch size. In traditional Multi-Head Attention, for each token, the key and value projections require storing full tensors:
$$S_{\text{KV}} = 2 \times n_{\text{layers}} \times n_{\text{heads}} \times d_{\text{head}} \times L$$
where $L$ is sequence length. Multi-Head Latent Attention (MLA) fundamentally redesigns this projection mechanism by compressing keys and values into a shared low-rank latent vector.

## 2. Low-Rank Compression Mechanics
Instead of projecting the hidden state $h_t \in \mathbb{R}^d$ directly into independent key and value heads, MLA compresses $h_t$ into a compact latent representation $c_t^{\text{KV}} \in \mathbb{R}^{d_c}$:
$$c_t^{\text{KV}} = W_{\text{DKV}} h_t$$
where $W_{\text{DKV}} \in \mathbb{R}^{d_c \times d}$ is the down-projection matrix, and $d_c \ll n_{\text{heads}} \times d_{\text{head}}$ (for example, $d_c = 512$).

During inference, only the compressed latent vector $c_t^{\text{KV}}$ is persisted in the KV cache, rather than the expanded multi-head keys and values. This achieves up to a 93.3% reduction in KV cache memory footprint compared to traditional MHA, drastically increasing the maximum serving concurrency on high-throughput GPUs.

## 3. Decoupled Rotary Position Embedding (RoPE)
A critical challenge in low-rank KV compression is positional encoding. Standard Rotary Position Embedding (RoPE) is position-dependent and cannot be directly multiplied into position-invariant down-projection matrices without breaking the low-rank factorization.

MLA solves this by decoupling the key into two distinct components:
1. **Compressed Content Key**: Derived directly from the position-free latent vector $c_t^{\text{KV}}$ via up-projection matrix $W_{\text{UK}}$.
2. **Decoupled RoPE Key Slice**: A compact 64-dimensional vector $k_t^{\text{R}} \in \mathbb{R}^{d_R}$ carrying the rotary position embedding.

During query-key dot-product calculation, attention logits are computed as the sum of content-to-content inner products and position-to-position inner products:
$$q_i^\top k_j = (W_{\text{UQ}} c_i^{\text{Q}})^\top (W_{\text{UK}} c_j^{\text{KV}}) + (q_i^{\text{R}})^\top k_j^{\text{R}}$$
This decoupled formulation guarantees that matrix multiplications can be folded during generation, preserving low inference latency while delivering the representational capacity of standard MHA.

