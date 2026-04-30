import os
import sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Ensure imports work whether run from inside QIS/ or its parent
_qis_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _qis_root not in sys.path:
    sys.path.insert(0, _qis_root)

from dl.trainer import EnergeticClassifier

def insight_generator(results):
    """
    Generates philosophical insights based on the physics of the results.
    """
    best_acc = 0
    best_params = {}
    
    print("\n--- PHILOSOPHICAL ANALYSIS OF HYPERPARAMETERS ---")
    for r in results:
        t = r['temp']
        g = r['gravity']
        acc = r['acc']
        ent = r['entropy']
        
        if acc > best_acc:
            best_acc = acc
            best_params = r
            
        if t > 0.5 and acc < 0.6:
            print(f"[T={t}, G={g}] State: DELIRIUM. High thermal noise disrupts coherence. Thoughts are fleeting.")
        elif g > 0.8 and acc < 0.6:
            print(f"[T={t}, G={g}] State: OBSESSION. High gravity creates deep wells (prejudice) that prevent learning new data.")
        elif t < 0.3 and g > 0.3 and acc > 0.7:
            print(f"[T={t}, G={g}] State: FLOW. Optimal balance of exploration (T) and focus (G).")
            
    print(f"\nOptimal Constitution found: T={best_params.get('temp', '?')}, G={best_params.get('gravity', '?')}")
    return best_params

def run_tuning():
    # Dataset
    X, y = make_moons(n_samples=200, noise=0.3, random_state=42)
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    temperatures = [0.1, 0.3, 0.5, 1.0]
    gravities = [0.2, 0.5, 0.8, 1.2]
    
    results = []
    
    print(f"Starting Grid Search on {len(temperatures)*len(gravities)} configurations...")
    
    heatmap_acc = np.zeros((len(temperatures), len(gravities)))
    heatmap_ent = np.zeros((len(temperatures), len(gravities)))
    
    for i, t in enumerate(temperatures):
        for j, g in enumerate(gravities):
            print(f"Testing T={t}, G={g}...")
            clf = EnergeticClassifier(
                epochs=5,
                num_hidden=12,
                temperature=t,
                gravity=g,
                settle_steps=20,
                nudge_strength=0.5,
            )
            clf.fit(X_train, y_train)
            score = clf.score(X_test, y_test)
            energy = clf.total_energy_dissipated_
            
            print(f"  -> Acc: {score:.3f}")
            
            heatmap_acc[i, j] = score
            heatmap_ent[i, j] = energy
            
            results.append({'temp': t, 'gravity': g, 'acc': score, 'entropy': energy})
            
    # Visualize Heatmaps
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    im1 = ax1.imshow(heatmap_acc, origin='lower', cmap='viridis', vmin=0.4, vmax=1.0)
    ax1.set_xticks(range(len(gravities)))
    ax1.set_xticklabels(gravities)
    ax1.set_yticks(range(len(temperatures)))
    ax1.set_yticklabels(temperatures)
    ax1.set_xlabel('Gravity (Coupling Strength)')
    ax1.set_ylabel('Temperature (Initial Energy)')
    ax1.set_title('Accuracy Landscape')
    plt.colorbar(im1, ax=ax1)
    
    im2 = ax2.imshow(heatmap_ent, origin='lower', cmap='magma')
    ax2.set_xticks(range(len(gravities)))
    ax2.set_xticklabels(gravities)
    ax2.set_yticks(range(len(temperatures)))
    ax2.set_yticklabels(temperatures)
    ax2.set_xlabel('Gravity')
    ax2.set_ylabel('Temperature')
    ax2.set_title('Entropy Production (Cost)')
    plt.colorbar(im2, ax=ax2)
    
    plt.tight_layout()
    plt.savefig('tuning_landscape.png', dpi=150)
    plt.close()
    
    insight_generator(results)

if __name__ == "__main__":
    run_tuning()
