## 2026-06-19 - Remove scipy and networkx Dependencies

**Learning:** Removed heavy, unnecessary dependencies (`scipy` and `networkx`) to streamline the project and enforce digital sovereignty, replacing `scipy.stats.entropy` with manual NumPy KL divergence computation.

**Action:** Before committing, ensure to remove dependencies from `requirements.txt` and replace any `scipy.stats` functionality with mathematically equivalent NumPy logic to maintain mathematical correctness while dropping the dependency.
