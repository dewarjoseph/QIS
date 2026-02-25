import numpy as np

class FiniteHarmonicNode:
    """
    A Harmonic Oscillator on a Finite Field F_p.
    State space is discrete and toroidal (modular arithmetic).
    Forces are calculated using the Lee Distance (shortest path on the torus).
    """
    def __init__(self, node_id, p=31, initial_state=None):
        self.node_id = node_id
        self.p = p # Prime number for the field
        
        if initial_state is None:
            self.state = int(np.random.randint(0, p))
        else:
            self.state = int(initial_state) % p
            
        self.velocity = 0 # Integer velocity
        
        self.prediction = 0
        self.error = 0
        
        # Scheduling
        self.last_update_time = 0.0

    def lee_distance(self, a, b):
        """Shortest distance on the ring Z_p"""
        diff = (a - b) % self.p
        return min(diff, self.p - diff)

    def signed_distance(self, a, b):
        """
        Directional distance.
        If moving + is shorter, return positive.
        If moving - is shorter, return negative.
        """
        diff = (a - b) % self.p
        if diff <= self.p // 2:
            return diff # Positive direction
        else:
            return diff - self.p # Negative direction

    def schedule_next_update(self, current_sim_time):
        # Discrete time steps.
        # But we can still skip steps if velocity is 0 and error is 0.
        # "Activity dependent time"
        activity = abs(self.velocity) + abs(self.error)
        if activity == 0:
            dt = 1.0 # Slow clock
        else:
            dt = 0.1 # Fast clock
        return current_sim_time + dt

    def update(self, prediction_input, feedback_force, current_time):
        dt = current_time - self.last_update_time
        if dt <= 0: return self.state
        
        # 1. Prediction (Nearest Integer)
        # prediction_input might be float from weighted sum. 
        # Round it to nearest field element? or Keep it float/probabilistic?
        # Let's simple round for 'Hard Finite'
        self.prediction = int(round(prediction_input)) % self.p
        
        # 2. Error (Signed Distance on Torus)
        # error = state - prediction
        self.error = self.signed_distance(self.state, self.prediction)
        
        # 3. Force
        # Spring = -error
        f_spring = -self.error
        
        # Feedback Force input is likely float sum. Cast to int?
        f_feedback = int(round(feedback_force))
        
        force = f_spring + f_feedback
        
        # 4. Discrete Symplectic Euler
        # v = v + F * dt (assume dt=1 step for logic, separate from sim time)
        # But we act *when* the schedule fires.
        
        # We model 'dt' as 'number of quantum jumps'.
        jumps = max(1, int(dt * 10)) # Heuristic
        
        for _ in range(jumps):
             self.velocity = (self.velocity + force) % self.p
             # Apply damping? v = v // 2 ?
             if np.random.rand() < 0.1: # Probabilistic damping
                 self.velocity = (self.velocity * 0.9) // 1 
                 
             self.state = int((self.state + self.velocity) % self.p)
             
        self.last_update_time = current_time
        return self.state

    def get_energy(self):
        # Discrete Energy: 0.5 * k * dist^2
        dist = self.lee_distance(self.state, self.prediction)
        return 0.5 * (dist ** 2)
