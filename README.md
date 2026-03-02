# QIS: Agentic Thermodynamic Physics Engine

Welcome to the **Agentic Thermodynamic Physics Engine**.
This project has fundamentally evolved from a standard vectorized neural engine into a continuous, topology-warping ecosystem. Based heavily on the Free Energy Principle, the network natively seeks low-energy (low-surprise) states to explain its environment, physically evolving its internal structure to discover non-trivial ground truth.

## The 3 Core Pillars

### Continuous Thermodynamics
The network is not trained through traditional discrete backpropagation. Instead, it "lives" in continuous time. Prediction errors generate *heat* (`internal_energy`), which drives exploration (velocity noise) and causes quantum-like decoherence. Over time, the network naturally dissipates this heat via `THERMAL_COOLING` to settle into thermodynamic equilibrium.

### Topological Warping (λ-Connections)
Traditional neural networks are bound by rigid layer structures. In this engine, distant nodes that exhibit thermodynamic resonance form "wormholes" (λ-connections). These strong edges physically pull correlated concepts together, warping the topology to naturally reflect the intrinsic structure of the observed data space, bypassing simple distance similarity.

### Virtual Symbiogenesis
As the network achieves equilibrium, the system detects stable sub-graphs of "Cold" (low-energy, highly-predictable) nodes. To conserve structural free energy, the engine virtually commodifies these stable nodes into robust *Committee* or *Worker* Nodes. This structural collapse extracts a new conceptual vocabulary, outputting it as a non-trivial "New Grammar" (Ground Truth) to the observer.

## Getting Started

### Prerequisites

Ensure you have installed the required dependencies from the `requirements.txt` file:

```bash
pip install -r requirements.txt
```

This includes standard scientific libraries like `numpy`, `scikit-learn`, `matplotlib`, and `networkx`.

### Execution, Demonstration & Visualization

To witness the network discover abstractions in real-time, run the standalone agent script:

```bash
python run_agent.py
```

This execution environment initializes the continuous physics engine with 2 input nodes and 50 hidden nodes. It processes a continuous stream of noisy, structured data (`sklearn.datasets.make_moons`).

**What happens when you run this:**
1. The engine observes the environment one single data point at a time.
2. It settles to a thermodynamic equilibrium to explain the new data.
3. The internal topology structurally evolves (weights grow, decay, or warp via wormholes).
4. When stable "Committees" form, a *Symbiogenesis Event* logs the extracted "Ground Truth" grammar to the console.
5. The execution script will save a visualization of the new physical topology as `symbiogenesis_topology.png`.

The visualization will feature nodes colored by thermodynamic heat (Blue = Cold/Stable, Red = Hot/High-Error). Standard edges are thin solid lines, while strong λ-connections are thick dashed lines, naturally pulling semantic clusters into tight bounding boxes.
