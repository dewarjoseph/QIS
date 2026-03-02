with open("core/engine.py", "r") as f:
    text = f.read()

text = text.replace("self.W[idx_hid, idx_in] = w_ih.T", "self.W[idx_hid, idx_in] = w_ih.T  # Wait, idx_hid and idx_in meshgrid size: idx_hid x idx_in is needed for W[idx_hid, idx_in] but wait...")
