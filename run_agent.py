import numpy as np
import logging
from sklearn.datasets import make_moons
from core.engine import VectorizedEnergeticEngine
from core.agent import ActiveInferenceEnvironment
from core.viz import plot_network_topology

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def main():
    logger.info("Initializing Agentic Thermodynamic Physics Engine...")

    # Initialize VectorizedEnergeticEngine: 2 Input Nodes, 50 Hidden Nodes, 0 Output Nodes
    # The total number of nodes is 52. Nodes 0, 1 will be inputs.
    n_input = 2
    n_hidden = 50
    total_nodes = n_input + n_hidden

    engine = VectorizedEnergeticEngine(n_nodes=total_nodes)

    # Setup initial symmetric random weights for the hidden pool and inputs to hidden pool
    input_ids = np.array([0, 1])
    hidden_ids = np.arange(2, total_nodes)
    output_ids = np.array([], dtype=int) # No predefined outputs

    engine.init_layered_topology(input_ids, hidden_ids, output_ids)

    # Wrap engine in ActiveInferenceEnvironment
    env = ActiveInferenceEnvironment(engine)

    # Generate continuous stream of noisy, structured data
    logger.info("Generating streaming data (make_moons)...")
    X, _ = make_moons(n_samples=5000, noise=0.1, random_state=42)

    # Normalize data to fall within tanh ranges [-1, 1] ideally, or at least smaller magnitudes
    # make_moons is roughly in [-1.5, 2.5] and [-1, 1.5]
    # Multiply by higher scale to drive more activation / thermodynamics
    X = (X - np.mean(X, axis=0)) / np.std(X, axis=0) * 1.5


    # Agentic Loop
    logger.info("Starting Agentic Loop...")

    max_iterations = 5000
    for i in range(max_iterations):
        # Batch Size = 1. Process one environmental stimulus at a time.
        data_point = X[i]

        logger.info(f"Iteration {i+1}/{max_iterations}: Injecting data point {data_point}")

        # Inject the single data point into the input nodes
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
                filename="symbiogenesis_topology.png"
            )

            logger.info("Visualization saved to symbiogenesis_topology.png. Terminating gracefully.")
            break

    else:
        logger.warning(f"Reached maximum iterations ({max_iterations}) without a Symbiogenesis Event.")

if __name__ == "__main__":
    main()
