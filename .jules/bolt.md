## YYYY-MM-DD - Remove Scipy and NetworkX Dependencies
**Learning:** Using `scipy.stats.entropy` pulls in large external libraries which can block the event loop and bloat the system. Hand-rolling mathematical operations (like KL divergence) strictly in NumPy enforces continuous thermodynamics and digital sovereignty.
**Action:** Manually compute KL divergence by normalizing both distributions and applying a boolean mask.
