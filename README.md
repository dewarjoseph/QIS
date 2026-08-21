# QIS: Quantum Inference Symbiogenesis & Thermodynamic Physics Engine

[![Python Version](https://img.shields.io/badge/Python-3.10%20%7C%203.11%20%7C%203.12%20%7C%203.13%20%7C%203.14-3776ab?style=for-the-badge&logo=python)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.0%2B-ee4c2c?style=for-the-badge&logo=pytorch)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache%202.0-yellow?style=for-the-badge)](https://opensource.org/licenses/Apache-2.0)
[![MoMoA Integration](https://img.shields.io/badge/Orchestrator-MoMoA%20Overseer-blue?style=for-the-badge)](https://github.com/dewarjoseph/MoMoA-Antigravitish)
[![Spectral Rigidity](https://img.shields.io/badge/Chaos%20Theory-Wigner--Dyson%20GUE-purple?style=for-the-badge)](https://en.wikipedia.org/wiki/Wigner_surmise)

**QIS (Quantum Inference Symbiogenesis)** is a continuous thermodynamic physics engine and topological neural memory framework. Based on the Free Energy Principle, non-ergodic extended (NEE) glass states, and Wigner-Dyson random matrix theory, the network dynamically warps its adjacency topology to extract emergent ground-truth conceptual grammars from high-dimensional semantic spaces.

---

## 🔬 Mathematical & Theoretical Foundations

### 1. Continuous Thermodynamic Glass Dynamics
Unlike discrete backpropagation, QIS operates continuously in continuous time. Prediction errors generate *internal heat* ($E_{\text{int}}$), which drives stochastic velocity noise and quantum-like decoherence:

$$\frac{d \mathbf{s}}{dt} = -\nabla_{\mathbf{s}} \mathcal{F}(\mathbf{s}, \mathbf{W}) + \sqrt{2 T(t)} \, \boldsymbol{\xi}(t)$$

Where $\mathcal{F}$ represents variational free energy, and $T(t) = T_0 \cdot \gamma^t$ represents thermal cooling rate.

### 2. Topological Warping ($\lambda$-Wormholes)
Distant nodes that exhibit thermodynamic phase synchronization form direct $\lambda$-connections, warping the Riemannian manifold to reflect semantic affinities:

$$W_{ij}^{(t+1)} = W_{ij}^{(t)} + \eta \cdot \left( \text{Cov}(s_i, s_j) - \text{Decay}(W_{ij}) \right)$$

### 3. Wigner-Dyson Spectral Rigidity & Riemann Zeta Zero Distribution
In the chaotic ergodic regime, the unfolded nearest-neighbor eigenvalue spacing distribution $P(s)$ of the symmetrized Hamiltonian $\mathbf{H} = \frac{1}{2}(\mathbf{W} + \mathbf{W}^T)$ converges to the Wigner-Dyson distributions:

- **Gaussian Orthogonal Ensemble (GOE, $\beta = 1$):**
  $$P_{\text{GOE}}(s) = \frac{\pi}{2} s \exp\left(-\frac{\pi}{4} s^2\right)$$

- **Gaussian Unitary Ensemble (GUE, $\beta = 2$, Riemann Zero Universality):**
  $$P_{\text{GUE}}(s) = \frac{32}{\pi^2} s^2 \exp\left(-\frac{4}{\pi} s^2\right)$$

QIS continuously monitors the Kullback-Leibler divergence $D_{\text{KL}}(P_{\text{emp}} \parallel P_{\text{GUE}})$ and $D_{\text{KL}}(P_{\text{emp}} \parallel P_{\text{GOE}})$ to detect macroscopic coherence and symbiogenesis transitions.

---

## 🏛️ System Architecture

```mermaid
graph TD
    subgraph ClientLayer ["Client & Ingestion Layer"]
        InferenceClient["CLI Inference Client (inference_client.py)"]
        StreamlitDash["Streamlit Mobile Telemetry Dashboard (dashboard.py)"]
        MoMoMCP["MoMo Overseer MCP Daemon (IPC Watcher)"]
    end

    subgraph ServerLayer ["Thermodynamic Engine Daemon (train_server.py)"]
        FastAPI["FastAPI / IPC Polling Engine"]
        SentenceTransformer["SentenceTransformer (all-MiniLM-L6-v2)"]
        QISAgent["QISAgent (Continuous Active Inference)"]
        GlassEngine["QuantumGlassEnergeticEngine (1024-Node Topology)"]
        EpiphanyAnalyzer["Riemann Spectral Epiphany Analyzer (GUE/GOE)"]
    end

    InferenceClient -->|HTTP/REST| FastAPI
    StreamlitDash -->|State Poll| FastAPI
    MoMoMCP <-->|Sub-ms IPC Filesystem| FastAPI
    FastAPI --> SentenceTransformer
    SentenceTransformer -->|384-dim Embeddings| QISAgent
    QISAgent --> GlassEngine
    GlassEngine --> EpiphanyAnalyzer
    EpiphanyAnalyzer -->|.swarm/frames JSON Telemetry| MoMoMCP
```

---

## 📦 Getting Started

### 1. Installation
```bash
git clone https://github.com/dewarjoseph/QIS.git
cd QIS
pip install -r requirements.txt
```

### 2. Launching the Thermodynamic Server
```bash
python train_server.py
```

### 3. Launching the Telemetry Dashboard
```bash
streamlit run dashboard.py
```

---

## 📄 License

Licensed under the [Apache-2.0 License](LICENSE).