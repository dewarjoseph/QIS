import os
import sys
import time
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, make_circles
from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# Ensure imports work whether run from inside QIS/ or its parent
_qis_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _qis_root not in sys.path:
    sys.path.insert(0, _qis_root)

from dl.trainer import EnergeticClassifier

def plot_decision_boundary(clf, X, y, ax, title):
    h = .08  # mesh step size
    x_min, x_max = X[:, 0].min() - .5, X[:, 0].max() + .5
    y_min, y_max = X[:, 1].min() - .5, X[:, 1].max() + .5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    Z = clf.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    ax.contourf(xx, yy, Z, alpha=0.8, cmap=plt.cm.coolwarm)
    ax.scatter(X[:, 0], X[:, 1], c=y, edgecolors='k', cmap=plt.cm.coolwarm)
    ax.set_title(title)

def run_benchmarks():
    # 1. Dataset
    X, y = make_moons(n_samples=200, noise=0.3, random_state=42)
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )
    
    classifiers = {
        "Energetic Topology v2": EnergeticClassifier(
            epochs=10,
            num_hidden=12,
            temperature=0.5,
            gravity=0.5,
            learning_rate=0.05,
            settle_steps=20,
            nudge_strength=0.5,
        ),
        "Linear SVM": SVC(kernel="linear", C=0.025),
        "RBF SVM": SVC(gamma=2, C=1),
        "Random Forest": RandomForestClassifier(max_depth=5, n_estimators=10),
        "MLP (Neural Net)": MLPClassifier(alpha=1, max_iter=1000),
    }
    
    results = {}
    
    fig, axes = plt.subplots(1, len(classifiers), figsize=(22, 4))
    
    for idx, (name, clf) in enumerate(classifiers.items()):
        print(f"Benchmarking {name}...")
        start_time = time.time()
        clf.fit(X_train, y_train)
        elapsed = time.time() - start_time
        
        score = clf.score(X_test, y_test)
        
        energy = getattr(clf, 'total_energy_dissipated_', 0.0)
        results[name] = {'acc': score, 'time': elapsed, 'energy': energy}
        
        print(f"  -> Accuracy: {score:.3f}  |  Time: {elapsed:.2f}s")
        
        plot_decision_boundary(
            clf, X_test, y_test, axes[idx],
            f"{name}\nAcc: {score:.2f} | {elapsed:.1f}s"
        )
        
    plt.tight_layout()
    plt.savefig('optimization_landscape.png', dpi=150)
    plt.close()
    
    return results

def benchmark_energetic_only():
    """
    Run only the EnergeticClassifier for optimization.
    Returns: accuracy (float)
    """
    X, y = make_moons(n_samples=200, noise=0.3, random_state=42)
    X = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    clf = EnergeticClassifier(
        epochs=10,
        num_hidden=12,
        settle_steps=20,
        nudge_strength=0.5,
    )
    clf.fit(X_train, y_train)
    score = clf.score(X_test, y_test)
    return score
    
def plot_metrics(results):
    names = list(results.keys())
    accs = [r['acc'] for r in results.values()]
    times = [r['time'] for r in results.values()]
    energies = [r['energy'] for r in results.values()]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))
    
    # Accuracy vs Time
    ax1.scatter(times, accs, s=100, c='blue')
    for i, txt in enumerate(names):
        ax1.annotate(txt, (times[i], accs[i]), fontsize=8)
    ax1.set_xlabel('Training Time (s)')
    ax1.set_ylabel('Accuracy')
    ax1.set_title('Performance Trade-off')
    
    # Energy bar chart
    ax2.bar(names, [max(e, 1e-3) for e in energies], color='orange')
    ax2.set_ylabel('Thermodynamic Entropy (J/K)')
    ax2.set_title('Cognitive Cost')
    ax2.set_yscale('log')
    ax2.tick_params(axis='x', rotation=30)
    
    plt.tight_layout()
    plt.savefig('thermodynamic_efficiency.png', dpi=150)
    plt.close()

if __name__ == "__main__":
    results = run_benchmarks()
    plot_metrics(results)
