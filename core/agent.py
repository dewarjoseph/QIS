import numpy as np
import logging
from QIS import config
from QIS.core.engine import VectorizedEnergeticEngine, _rho

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ActiveInferenceEnvironment:
    """
    Agentic wrap for VectorizedEnergeticEngine.
    This system constantly monitors global entropy and natively seeks
    equilibrium states before allowing structural topological changes.
    """

    def __init__(self, engine: VectorizedEnergeticEngine):
        self.engine = engine
        self.input_ids = None
        self.current_data = None

    def inject_data(self, input_ids: np.ndarray, data: np.ndarray):
        """
        Observes new data by clamping it to input nodes.
        """
        self.input_ids = input_ids
        self.current_data = data
        self.engine.clamp_nodes(self.input_ids, self.current_data)

    def settle(self, max_steps: int = 1000):
        """
        Wait for the thermal noise and velocities to settle.
        The Free Energy Principle dictates that biological systems act to
        minimize surprise (entropy/free energy).
        """
        steps_taken = 0
        # Check equilibrium state
        while self.engine.total_entropy() > config.EQUILIBRIUM_THRESHOLD and steps_taken < max_steps:
            # Inject thermal noise to find better minima
            self.engine.step(inject_thermal_noise=True)

            # Re-clamp the nodes to their data inputs
            if self.input_ids is not None and self.current_data is not None:
                self.engine.clamp_nodes(self.input_ids, self.current_data)

            steps_taken += 1

        logger.info(f"System settled in {steps_taken} steps with total entropy {self.engine.total_entropy():.4f}")

    def action_evolution(self):
        """
        Once the system has settled into a low-energy state (explained the data),
        trigger structural updates.
        """
        self.engine.evolve_topology()
        self.check_symbiogenesis()

    def check_symbiogenesis(self):
        """
        Placeholder for Symbiogenesis logic (collapsing highly resonant groups
        into Committee Nodes).

        Currently detects and logs conditions for collapse, but doesn't resize arrays.
        Roadmap (v3): Pre-allocate large arrays (N=1000) and mask dormant nodes.
        When symbiogenesis occurs, activate a dormant node, wire it to the group,
        and deactivate the constituent nodes.
        """
        rho_s = _rho(self.engine.s)

        # Simple detection heuristic:
        # Find pairs of nodes with very similar states, very low internal energy,
        # and high connection weights between them.

        # Tolerance thresholds
        STATE_SIMILARITY_TOLERANCE = 0.05
        ENERGY_THRESHOLD = 0.01
        WEIGHT_THRESHOLD = 0.5

        detected_cliques = set()

        for i in range(self.engine.N):
            for j in range(i + 1, self.engine.N):
                # Check for strong connection
                if abs(self.engine.W[i, j]) > WEIGHT_THRESHOLD:
                    # Check for similar states and low energy
                    state_diff = abs(rho_s[i] - rho_s[j])
                    if state_diff < STATE_SIMILARITY_TOLERANCE:
                        if self.engine.internal_energy[i] < ENERGY_THRESHOLD and self.engine.internal_energy[j] < ENERGY_THRESHOLD:
                            detected_cliques.add((i, j))

        if detected_cliques:
            logger.info(f"Symbiogenesis Event Detected! Potential Committee Node candidates: {detected_cliques}")
            # In a future iteration (v3), we would perform structural collapse here.
