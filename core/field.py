import numpy as np

class BackgroundField:
    """
    The Unified Field (Quantum Vacuum + Social Zeitgeist).
    
    Implements:
    1. **Quantum Potential**: Bohmian pilot wave influence (Local).
    2. **Social Laser**: Population inversion and stimulated emission (Global).
    """
    def __init__(self):
        self.strength = 0.0
        self.coherence_target = 0.0 # The 'Opinion' or 'Phase' the field promotes
        
        # --- SOCIAL LASER PARAMETERS ---
        self.pump_energy = 0.0     # External driving force (Media/Propaganda)
        self.gain_medium_state = 0.0 # Aggregate excitation level of the population
        self.lasing_threshold = 5.0 # Critical mass for viral cascade

    def pump(self, energy_injection):
        """
        Injects energy into the Gain Medium (Society/Network).
        Equivalent to 'Breaking News' or 'Viral Meme'.
        """
        self.pump_energy += energy_injection
        # Energy leaks over time (Dissipation)
        self.pump_energy *= 0.95 

    def calculate_stimulated_emission(self, nodes):
        """
        Checks if the population is inverted and if a signal triggers a cascade.
        """
        # Calculate Population Inversion: How many nodes are 'Excited' (High Energy/Error)?
        excited_count = sum(1 for n in nodes if n.internal_energy > 0.8) # Arbitrary high energy
        total_nodes = len(nodes)
        
        inversion_ratio = excited_count / max(1, total_nodes)
        
        # Lasing Condition: High Inversion + Coherent Seed
        if inversion_ratio > 0.5 and self.pump_energy > self.lasing_threshold:
            # LASING! 
            # Field strength spikes massively due to coherent alignment
            return 2.0 * inversion_ratio # Strong field force
        
        return 0.0

    def exert_influence(self, nodes):
        """
        Returns the field vector acting on nodes.
        Includes both static background and dynamic Stimulated Emission.
        """
        # 1. Base Influence (Zeitgeist)
        field_force = self.strength * self.coherence_target
        
        # 2. Stimulated Emission (Social Laser)
        laser_boost = self.calculate_stimulated_emission(nodes)
        if laser_boost > 0:
            # profound amplification of the signal
            field_force += laser_boost * (1.0 if self.coherence_target > 0 else -1.0)
            
        return field_force
