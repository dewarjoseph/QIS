import numpy as np

class HarmonicOscillatorNode:
    """
    Biological node modeling a mass on a spring (damped harmonic oscillator).
    Separates 'State' ($x$) and 'Error' ($\epsilon$).
    Dynamics:
        F_spring = -epsilon (Restoring force from top-down prediction)
        F_err_down = +sum(w * e_down) (Driving force from bottom-up errors)
        m * a = F_spring + F_err_down - c * v
    """
    def __init__(self, node_id, initial_state=0.0, mass=1.0, damping=0.5):
        self.node_id = node_id
        
        # State Neuron (Representation)
        self.state = initial_state
        self.velocity = 0.0
        self.mass = mass
        self.damping = damping
        
        # Error Neuron (Comparison)
        self.prediction = 0.0
        self.error = 0.0 # epsilon = state - prediction
        
        # Simulation State
        self.last_update_time = 0.0
        
    def schedule_next_update(self, current_sim_time):
        # Adaptive time-step based on velocity (Relativistic)
        # Fast moving nodes need finer resolution
        speed = abs(self.velocity)
        dt = 0.1 / (1.0 + speed) 
        return current_sim_time + dt

    def update(self, prediction_input, feedback_force=0.0, current_time=0.0):
        """
        Integrates the equation of motion.
        prediction_input: Top-down prediction (sets the setpoint).
        feedback_force: Bottom-up error signals (driving force).
        """
        dt = current_time - self.last_update_time
        if dt <= 0: return self.state
        
        # 1. Update Error Neuron
        # epsilon = x - pred
        self.prediction = prediction_input
        self.error = self.state - self.prediction
        
        # 2. Calculate Forces
        # Spring Force (Restoring) = -k * error. Let k=1 (precision)
        f_spring = -1.0 * self.error 
        
        # Total Force
        # The node feels the spring pulling it to prediction,
        # AND the errors from below pushing it.
        force = f_spring + feedback_force
        
        # 3. Integrate Dynamics (Symplectic Euler)
        # a = (F - cv) / m
        acceleration = (force - self.damping * self.velocity) / self.mass
        
        self.velocity += acceleration * dt
        self.state += self.velocity * dt
        
        self.last_update_time = current_time
        return self.state

    def get_energy(self):
        # Hamiltonian = Kinetic + Potential
        ek = 0.5 * self.mass * self.velocity**2
        ep = 0.5 * (self.error**2)
        return ek + ep
