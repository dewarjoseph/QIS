import numpy as np
import torch
import logging
from sentence_transformers import SentenceTransformer
import config
from core.engine import VectorizedEnergeticEngine
from core.agent import ActiveInferenceEnvironment
from core.viz import plot_network_topology

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    logger.info("Initializing Agentic Thermodynamic Physics Engine (PyTorch + LLM Embeddings)...")

    # The SentenceTransformer outputs 384-dimensional embeddings
    n_input = 384
    n_hidden = 1000
    total_nodes = n_input + n_hidden

    engine = VectorizedEnergeticEngine(n_nodes=total_nodes)

    logger.info(f"Engine instantiated. Detected device: {engine.device}")
    logger.info(f"Topology configured with {n_input} input nodes and {n_hidden} hidden nodes.")

    # Setup initial symmetric random weights for the hidden pool and inputs to hidden pool
    input_ids = np.arange(0, n_input)
    hidden_ids = np.arange(n_input, total_nodes)
    output_ids = np.array([], dtype=int) # No predefined outputs

    engine.init_layered_topology(input_ids, hidden_ids, output_ids)

    # Wrap engine in ActiveInferenceEnvironment
    env = ActiveInferenceEnvironment(engine)

    # Load embedding model
    logger.info("Loading SentenceTransformer model 'all-MiniLM-L6-v2'...")
    model = SentenceTransformer('all-MiniLM-L6-v2')

    # Mock chat messages with distinct themes
    chat_messages = [
        # Theme 1: Coffee/Morning routines
        "I need a strong cup of coffee to start the day.",
        "Brewing some espresso in the morning is the best feeling.",
        "A dark roast really wakes me up.",
        "My morning routine revolves around grinding fresh coffee beans.",
        "Nothing beats a hot latte on a cold morning.",

        # Theme 2: Quantum physics
        "Quantum entanglement implies action at a distance.",
        "Schrödinger's cat is a thought experiment about superposition.",
        "Heisenberg's uncertainty principle limits measurement precision.",
        "Wave-function collapse occurs upon observation.",
        "Quantum tunneling allows particles to pass through barriers.",

        # Theme 3: Debugging code
        "I've been staring at this segmentation fault for hours.",
        "A simple print statement usually helps me find the logic error.",
        "My python script keeps throwing a null pointer exception.",
        "Time to write some unit tests to catch these edge cases.",
        "Stack traces are essential for tracking down software bugs."
    ]

    # Agentic Loop
    logger.info("Starting Agentic Loop...")

    max_iterations = len(chat_messages) * 10  # Stream multiple times to allow topology to settle
    for i in range(max_iterations):
        # Pick a chat message (looping over the list)
        msg_idx = i % len(chat_messages)
        message = chat_messages[msg_idx]

        # We don't want to over-saturate log
        if i % len(chat_messages) == 0:
            logger.info(f"--- Epoch {i // len(chat_messages) + 1} ---")

        logger.info(f"Injecting message: '{message}'")

        # Get embedding
        embedding = model.encode(message)
        # Convert embedding to tensor on correct device
        data_point = torch.tensor(embedding, dtype=torch.float32, device=engine.device)

        # Optional: Normalize embedding to better map to tanh [-1, 1] range?
        # all-MiniLM-L6-v2 outputs are already L2 normalized (unit length vectors).
        # We'll just multiply by a small scalar if needed to drive activation
        # (unit vector max element is at most 1, usually smaller, so it fits nicely in [-1, 1])

        # Social Laser Theory: The Social Pump
        # Inject continuous 'Pump Energy' into all nodes
        pump_energy = 0.5
        env.engine.internal_energy += pump_energy

        # Population Inversion: Monitor Hot vs Cold nodes
        hot_nodes = (env.engine.internal_energy > 2.0).sum().item()
        cold_nodes = (env.engine.internal_energy <= 2.0).sum().item()
        inversion_ratio = hot_nodes / max(1, cold_nodes)
        logger.info(f"Population Inversion Ratio: {inversion_ratio:.2f} (Hot: {hot_nodes}, Cold: {cold_nodes})")

        # Inject the embedding vector into the input nodes
        env.inject_data(input_ids, data_point)

        # Let the engine settle to thermodynamic equilibrium
        env.settle()

        # Social Laser Theory: The Lasing Threshold & Resonance
        lasing_threshold = 2.0

        # Calculate degrees of all nodes to find hubs
        degrees = torch.sum(torch.abs(env.engine.W), dim=1)
        # Find top 10% hub nodes
        k = max(1, int(0.1 * total_nodes))
        hub_indices = torch.topk(degrees, k).indices

        # Calculate resonance: average absolute activation of hub nodes
        hub_activations = torch.tanh(env.engine.s[:, hub_indices])
        resonance = torch.mean(torch.abs(hub_activations)).item()

        logger.info(f"Hub Resonance: {resonance:.4f}")

        if inversion_ratio > lasing_threshold and resonance > 0.5:
            logger.info("💥 INFORMATION TSUNAMI TRIGGERED! Catastrophic macroscopic coherence! 💥")

            # Phase Transition: Force massive, instantaneous formation of λ-connections
            original_threshold = config.EQUILIBRIUM_THRESHOLD
            config.EQUILIBRIUM_THRESHOLD = 0.0  # Temporarily override

            # Fully connected graph with strong connections
            env.engine.W.fill_(0.5)
            env.engine.W.fill_diagonal_(0.0)

            # Align the phase of all nodes to the seed data
            # Determine alignment based on embedding properties
            # We will repeatedly tile the embedding to cover all nodes
            repeats = int(np.ceil(total_nodes / n_input))
            tiled_embedding = data_point.repeat(repeats)[:total_nodes]
            # Map embedding to valid node states [-1, 1] range using tanh
            env.engine.s = torch.atanh(torch.clamp(torch.tanh(tiled_embedding), -0.99, 0.99))

            logger.info("Phase Transition Complete: Global Collapse Logged.")

            # Restore EQUILIBRIUM_THRESHOLD
            config.EQUILIBRIUM_THRESHOLD = original_threshold

        # Evolve the topology and check for symbiogenesis
        valid_committees = env.action_evolution()

        # Check if a Symbiogenesis Event (New Grammar) occurred
        if valid_committees:
            logger.info("Symbiogenesis Event Detected! Extracted committees.")

            # Convert valid_committees (list of numpy arrays) to list of lists for visualization
            committees_list = [c.tolist() if hasattr(c, 'tolist') else list(c) for c in valid_committees]

            logger.info("Generating network visualization...")
            # Visualize the network's physical structure
            plot_network_topology(
                W=env.engine.W,
                internal_energy=env.engine.internal_energy,
                committees=committees_list,
                fisher_metric=getattr(env.engine, 'fisher_metric', None),
                filename="symbiogenesis_topology.png"
            )

            logger.info("Visualization saved to symbiogenesis_topology.png. Terminating gracefully.")
            break

    else:
        logger.warning(f"Reached maximum iterations ({max_iterations}) without a Symbiogenesis Event.")

if __name__ == "__main__":
    main()
