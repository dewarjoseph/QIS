import re

with open("core/engine.py", "r") as f:
    content = f.read()

# Let's perform a careful diff replacement
content = content.replace("def __init__(self, n_nodes: int, *, dt: float | None = None):",
                          "def __init__(self, n_nodes: int, *, dt: float | None = None, batch_size: int = 1):")
content = content.replace("self.N = n_nodes", "self.N = n_nodes\n        self.batch_size = batch_size")

content = content.replace("self.s = torch.empty(n_nodes, device=self.device).uniform_(-0.1, 0.1)",
                          "self.s = torch.empty((batch_size, n_nodes), device=self.device).uniform_(-0.1, 0.1)")
content = content.replace("self.velocities = torch.zeros(n_nodes, device=self.device)",
                          "self.velocities = torch.zeros((batch_size, n_nodes), device=self.device)")
content = content.replace("self.internal_energy = torch.full((n_nodes,), 0.5, device=self.device)",
                          "self.internal_energy = torch.full((batch_size, n_nodes), 0.5, device=self.device)")

with open("core/engine.py", "w") as f:
    f.write(content)
