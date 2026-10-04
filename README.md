# my_llm_research
The ideas presented here were developed in collaboration with AI.

## H-RWKV (Hamiltonian RWKV)

> **Constant-Memory $\mathcal{O}(1)$ Iterative Reasoning via Phase-Space Attractor Dynamics and Implicit Function Theorem**

#### Abstract (English)

This proposal specifies **H-RWKV (Hamiltonian RWKV)**, an architecture that integrates **Hamiltonian phase-space dynamics** and **Deep Equilibrium Models (DEQ / Implicit Function Theorem)** into the hidden state space of pre-trained RWKV (RWKV-6/7/8) backbones.

Traditional test-time compute and iterative reasoning models suffer from a **BPTT (Backpropagation Through Time) memory wall**, where training memory scales linearly with thinking steps $K$ ($\mathcal{O}(K)$). H-RWKV resolves this bottleneck by treating iterative thinking loops as a search for equilibrium states (attractors) in a phase space, enabling **strictly constant memory $\mathcal{O}(1)$ training** independent of the number of reasoning steps $K$.

The architecture introduces three mathematical and systems-level innovations:
1. **Hamiltonian Phase-Space Projection**: Maps hidden state $h_t \in \mathbb{R}^d$ into position $q$ and momentum $p$ coordinates under a potential field $V(q; \Theta_{\text{adapter}})$ representing conceptual inconsistency:
   $$H(q, p) = \frac{1}{2} \Vert p \Vert^2 + V(q; \Theta_{\text{adapter}})$$
   $$\frac{dp}{d\tau} = -\left( \frac{\partial V(q)}{\partial q} + \gamma p \right), \quad \frac{dq}{d\tau} = p$$
2. **Implicit Function Theorem (DEQ) Backpropagation**: Computes analytical gradients directly from the converged attractor point $z^{\ast} = [q^{\ast}, p^{\ast}]^T$ via Vector-Jacobian Products (VJP) without saving intermediate computational graphs ($\tau = 0, \dots, K$):
   $$\frac{\partial \mathcal{L}}{\partial \theta} = -\frac{\partial \mathcal{L}}{\partial z^{\ast}} \left( J_f(z^{\ast}) \right)^{-1} \frac{\partial f(z^{\ast}; \theta)}{\partial \theta}$$
3. **100% Parameter Reuse & Zero-Distortion Adapter**: Fully freezes the pre-trained RWKV backbone and attaches a lightweight **Phase Engine Adapter** (~0.5%–2.0% total parameters), allowing small models (1B–3B) to achieve high "intelligence density" on complex reasoning, mathematics, and code generation tasks.

By harmonizing symplectic phase-space integration with implicit differentiation, H-RWKV enables deep iterative reasoning with minimal memory consumption, zero context window degradation, and stable gradient flow.

[Full Document](./idea_3.md)

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.23105008.svg)](https://doi.org/10.5281/zenodo.23105008)
