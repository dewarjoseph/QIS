import random
import time
import json
import numpy as np
import sys
import pathlib

# Add parent directory to path so we can import QIS
current_dir = pathlib.Path(__file__).parent.absolute()
parent_dir = current_dir.parent
sys.path.insert(0, str(parent_dir))

from QIS import config
from QIS.benchmarks.benchmark_classifiers import benchmark_energetic_only

# Parameters that the optimizer can tune
TUNABLE_PARAMS = {
    'PLASTICITY_SCALE': (0.05, 2.0),
    'THERMAL_COOLING': (0.005, 0.2),
    'DECOHERENCE_FACTOR': (0.01, 0.5),
    'CONNECTION_GROWTH': (0.001, 0.1),
    'CONNECTION_DECAY': (0.001, 0.05),
    'DAMPING': (0.3, 1.5),
    'NUDGE_STRENGTH': (0.05, 2.0),
    'DT': (0.01, 0.2),
}

def auto_optimize(generations=20):
    print(f"Starting Evolutionary Optimization for {generations} runs...")
    
    # Baseline — read from config
    current_params = {k: getattr(config, k) for k in TUNABLE_PARAMS}
    
    best_params = current_params.copy()
    best_score = 0.0
    
    history = []
    
    for gen in range(generations):
        # Mutate from best
        mutated_params = best_params.copy()
        for k, (lo, hi) in TUNABLE_PARAMS.items():
            if random.random() < 0.5:
                change = random.uniform(0.8, 1.2)
                mutated_params[k] = np.clip(mutated_params[k] * change, lo, hi)
                
        # Apply to config module
        for k, v in mutated_params.items():
            setattr(config, k, v)
        
        # Run Benchmark
        try:
            score = benchmark_energetic_only()
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Run failed: {e}")
            score = 0.0
            
        print(f"Gen {gen}: Acc={score:.3f} | Params={json.dumps({k: round(v, 4) for k, v in mutated_params.items()})}")
        
        history.append({'gen': gen, 'score': score, 'params': mutated_params.copy()})
        
        # Hill Climbing Selection
        if score > best_score:
            best_score = score
            best_params = mutated_params
            print(f"  >>> NEW BEST! {best_score:.3f}")
            
    print("\nOptimization Complete.")
    print(f"Best Accuracy: {best_score:.3f}")
    print("Best Parameters:")
    print(json.dumps({k: round(v, 4) for k, v in best_params.items()}, indent=2))
    
    # Save optimized config
    with open('optimized_params.json', 'w') as f:
        json.dump({k: round(v, 6) for k, v in best_params.items()}, f, indent=2)

if __name__ == "__main__":
    auto_optimize()
