with open("core/engine.py", "r") as f:
    content = f.read()

def replace_exact(search, replace, count=1):
    global content
    if content.count(search) != count:
        print(f"Warning: Expected {count} occurrences of {repr(search)}, found {content.count(search)}")
    content = content.replace(search, replace, count)

replace_exact(
'''    def energy(self) -> float:
        """Hopfield energy: E = 0.5*s^T@s - 0.5*rho(s)^T@W@rho(s) - b^T@s"""
        rho_s = _rho(self.s)
        e = (
            0.5 * torch.dot(self.s, self.s)
            - 0.5 * torch.dot(rho_s, self.W @ rho_s)
            - torch.dot(self.biases, self.s)
        )
        return e.item()''',
'''    def energy(self) -> torch.Tensor:
        """Hopfield energy (batched): E = 0.5*s^T@s - 0.5*rho(s)^T@W@rho(s) - b^T@s"""
        rho_s = _rho(self.s)
        # Compute energy per sample in the batch
        # s: (batch_size, N), W: (N, N), b: (N)
        term1 = 0.5 * torch.sum(self.s * self.s, dim=1)
        term2 = 0.5 * torch.sum(rho_s * (rho_s @ self.W), dim=1)
        term3 = torch.sum(self.biases.unsqueeze(0) * self.s, dim=1)
        return term1 - term2 - term3'''
)

replace_exact(
'''        self.s[node_ids] = torch.atanh(vals)''',
'''        # Support clamping across the batch or specific samples
        if vals.dim() == 1 and vals.shape[0] == len(node_ids):
            self.s[:, node_ids] = torch.atanh(vals).unsqueeze(0)
        elif vals.dim() == 2 and vals.shape[0] == self.batch_size:
            self.s[:, node_ids] = torch.atanh(vals)
        else:
            self.s[:, node_ids] = torch.atanh(vals)'''
)

with open("core/engine.py", "w") as f:
    f.write(content)
