# Irminsul Cache: High-Performance Positional KV Cache Management

## 1. Positional Shifts and the Cache Relocation Bottleneck
In long-context LLM serving and agentic loops, system prompts or intermediate document chunks are frequently inserted, pruned, or reordered dynamically. Under standard Rotary Position Embeddings (RoPE), shifting a sequence of tokens from index $p$ to $p + \Delta$ requires recomputing attention keys across all shifted tokens:
$$k_{p+\Delta} = R_{\Theta, p+\Delta} W_k x$$
This forces the serving engine to either evict and re-encode the entire prompt prefix or trigger expensive GPU kernel re-computations.

## 2. Irminsul Delta-Rotation Mechanics
Irminsul eliminates recomputation by exploiting the group-homomorphic structure of RoPE orthogonal matrices:
$$R_{\Theta, p+\Delta} = R_{\Theta, \Delta} R_{\Theta, p}$$
Because the 2D block-diagonal rotation satisfies $R(\alpha + \beta) = R(\alpha) R(\beta)$, positional shifts can be applied directly to cached key vectors via a closed-form delta-rotation:
$$k_{p+\Delta} = R_{\Theta, \Delta} k_p$$
Crucially, in architectures utilizing Multi-Head Latent Attention (MLA), Irminsul applies this delta-rotation exclusively to the decoupled 64-dimensional RoPE slice $k_t^{\text{R}}$. The heavy, position-free latent vector $c_t^{\text{KV}}$ (e.g., 512 dimensions) remains entirely untouched in VRAM.

## 3. Paged Memory and Zero-Copy Virtual Block Allocation
Irminsul structures GPU memory into virtual pages (typically 16 tokens per block), analogous to OS paged virtual memory. When a conversational turn or tool execution injects tokens into the middle of the context window:
1. Irminsul allocates new virtual blocks for the injected segment without memory fragmentation.
2. The subsequent blocks in the sequence have their logical offsets updated.
3. A lightweight CUDA kernel executes an in-place delta-rotation $R_{\Theta, \Delta}$ on the 64-dim RoPE slice across the shifted blocks in under 12 microseconds.
4. Total latency is completely decoupled from model parameter size and sequence length.

