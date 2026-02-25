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

def auto_optimize(generations=20):
    print(f"Starting Evolutionary Optimization for {generations} runs...")
    
    # Baseline
    current_params = {
        'DECOHERENCE_FACTOR': config.DECOHERENCE_FACTOR,
        'PLASTICITY_SCALE': config.PLASTICITY_SCALE,
        'THERMAL_COOLING': config.THERMAL_COOLING,
        'CONNECTION_GROWTH': config.CONNECTION_GROWTH,
        'CONNECTION_DECAY': config.CONNECTION_DECAY
    }
    
    best_params = current_params.copy()
    best_score = 0.0
    
    history = []
    
    for gen in range(generations):
        # Mutate
        mutated_params = best_params.copy()
        for k in mutated_params:
            if random.random() < 0.5:
                # Multiplicative mutation
                change = random.uniform(0.8, 1.2)
                mutated_params[k] *= change
                
        # Apply config
        config.DECOHERENCE_FACTOR = mutated_params['DECOHERENCE_FACTOR']
        config.PLASTICITY_SCALE = mutated_params['PLASTICITY_SCALE']
        config.THERMAL_COOLING = mutated_params['THERMAL_COOLING']
        config.CONNECTION_GROWTH = mutated_params['CONNECTION_GROWTH']
        config.CONNECTION_DECAY = mutated_params['CONNECTION_DECAY']
        
        # Run Benchmark
        try:
            score = benchmark_energetic_only()
        except KeyboardInterrupt:
            break
        except Exception as e:
            print(f"Run failed: {e}")
            score = 0.0
            
        print(f"Gen {gen}: Acc={score:.2f} | Params={json.dumps(mutated_params, indent=None)}")
        
        history.append({'gen': gen, 'score': score, 'params': mutated_params.copy()})
        
        # Hill Climbing Selection
        if score > best_score:
            best_score = score
            best_params = mutated_params
            print(f"  >>> NEW BEST! {best_score:.2f}")
        else:
            # Revert (Metropolis-Hastings could verify here, but simple HC for now)
            pass
            
    print("\noptimization Complete.")
    print(f"Best Accuracy: {best_score}")
    print("Best Parameters:")
    print(json.dumps(best_params, indent=2))
    
    # Save optimized config for the user
    with open('optimized_params.json', 'w') as f:
        json.dump(best_params, f, indent=2)

if __name__ == "__main__":
    auto_optimize()
