import re

with open("core/engine.py", "r") as f:
    content = f.read()

# Make sure we use torch.tensor, etc. I'll just rewrite core/engine.py using a python script.
