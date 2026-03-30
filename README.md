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

## Cloud-Native & Distributed Architecture

The system utilizes a 3-tier, scalable architecture designed for high availability and distributed compute:

1. **Training Server (`train_server.py`):** A FastAPI backend that hosts the continuous physics engine and manages data injection, asynchronous background processing loops, and telemetry streaming.
2. **Streamlit Dashboard (`dashboard.py`):** The primary user interface. A mobile-friendly web application for real-time telemetry, live configuration tuning, visual galleries, and controlling the engine.
3. **Inference Client (`inference_client.py`):** A CLI-based tool or service intended for interacting with the semantic engine without the need for a web GUI.
4. **Deep Learning & Core Logic (`dl/trainer.py` & `core/`):** The underlying engine that powers the thermodynamic physics simulation. The `core/` module includes `agent.py`, `engine.py`, and `viz.py` for mathematical operations and topology graphing. `dl/trainer.py` bridges the gap between traditional ML and the new thermodynamic model.

### Kubernetes Deployment (Cloud)

The system is fully containerized and orchestration-ready for Kubernetes (e.g., GCP/AWS/EKS), found within the `k8s/` directory. By deploying to k8s, the Dashboard, Train Server, and Inference Client are decoupled, scaling independently to handle complex mathematical loads and concurrent users.

1. Build your Docker images:
```bash
docker build -t thermodynamic-server:latest -f Dockerfile.server .
docker build -t thermodynamic-dashboard:latest -f Dockerfile.dashboard .
```

2. Deploy the server and dashboard to Kubernetes:
```bash
kubectl apply -f k8s/train-server-deployment.yaml
kubectl apply -f k8s/train-server-service.yaml
kubectl apply -f k8s/dashboard-deployment.yaml
kubectl apply -f k8s/dashboard-service.yaml
```

3. Access the Dashboard:
The dashboard service is configured as a `LoadBalancer`. Find your external IP:
```bash
kubectl get services
```
Then visit `http://<EXTERNAL-IP>` in your browser.

## Getting Started

### Prerequisites

Ensure you have installed the required dependencies from the `requirements.txt` file:

```bash
pip install -r requirements.txt
```

This includes standard scientific libraries like `numpy`, `scikit-learn`, `matplotlib`, and `streamlit` for the new mobile-responsive dashboard.

### Usage & Execution

#### 1. Start the Server
First, run the FastAPI backend which houses the continuous physics engine:

```bash
python3 train_server.py
```
This binds to `127.0.0.1:8000` by default. It waits in the background for semantic embeddings (user data) to be injected.

#### 2. Start the Mobile Dashboard
Open a new terminal and start the Streamlit dashboard to interact with the engine:

```bash
streamlit run dashboard.py
```

The Dashboard allows you to interact with all major features:

![Streamlit Dashboard UI](docs/images/dashboard_ui.png)

- **Control Panel & Telemetry:** View benchmark outputs and trigger optimization scripts.
- **Visualizations (Gallery):** View generated topology plots.
- **Config Tuning:** Tune physics hyperparameters (`config.py`) dynamically using mobile-friendly sliders.
- **AI Inference Chat:** Inject string data into the engine via a chat UI, and wait for topological collapse and grammar extraction.

![Inference Controls](docs/images/inference_ui.png)

#### 3. Local Mobile Testing (Tunneling)
To access your locally running dashboard from your mobile device while developing, use the provided helper scripts:

On Linux/Mac:
```bash
./run_mobile_tunnel.sh
```

On Windows:
```cmd
run_mobile_tunnel.bat
```

This automatically starts Streamlit and opens a secure **Pinggy** tunnel. It will provide you with a temporary public URL and a QR code in your terminal, which you can scan with your phone.

## Benchmarking & Testing

The project includes a comprehensive suite of tests and performance evaluators.

- **`benchmarks/`:** Scripts for generating baseline and optimized performance benchmarks.
  - To generate the optimization landscape visualization: `python -m benchmarks.benchmark_classifiers` or use the dashboard UI.
- **`tests/`:** Unit and integration tests for engine mechanics, API endpoints, and inference capabilities.

### Visualizations

The engine can produce various performance metrics:

**Thermodynamic Efficiency**
![Thermodynamic Efficiency](docs/images/thermodynamic_efficiency.png)

**Optimization Landscape**
![Optimization Landscape](docs/images/optimization_landscape.png)

**Tuning Landscape**
![Tuning Landscape](docs/images/tuning_landscape.png)