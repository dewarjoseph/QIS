from core.viz import plot_network_topology
import numpy as np

print("Generating dummy W...")
W = np.random.randn(50, 50)
internal = np.random.rand(50)
metrics = {'epoch': 1, 'kl_gue': 0.1, 'kl_goe': 0.9, 'valid_eigenvalues': 25, 'pink_noise': 0.3}
comm = [[0,1,2], [3,4,5]]

try:
    plot_network_topology(W, internal, comm, fisher_metric=internal, filename="test_viz_hud.png", epiphany_metrics=metrics)
    print("Plot successful!")
except Exception as e:
    import traceback
    traceback.print_exc()
