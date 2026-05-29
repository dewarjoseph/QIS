import torch
import numpy as np
import time
from dl.trainer import EnergeticClassifier
from sklearn.datasets import make_classification

X, y = make_classification(n_samples=200, n_features=10, random_state=42)

clf = EnergeticClassifier(epochs=2, batch_size=32)

t0 = time.time()
clf.fit(X, y)
t1 = time.time()

print("Time taken:", t1 - t0)
preds = clf.predict(X)
print("Predictions:", preds[:10])
