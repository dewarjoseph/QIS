import numpy as np
import torch
import logging
from sentence_transformers import SentenceTransformer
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

        # Inject the embedding vector into the input nodes
        env.inject_data(input_ids, data_point)

        # Let the engine settle to thermodynamic equilibrium
        env.settle()

        # Evolve the topology and check for symbiogenesis
        valid_committees = env.action_evolution()

        # Check if a Symbiogenesis Event (New Grammar) occurred
        if valid_committees:
            logger.info("Symbiogenesis Event Detected! Extracted committees.")

            # Convert valid_committees (list of numpy arrays) to list of lists for visualization
            committees_list = [c.tolist() for c in valid_committees]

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
