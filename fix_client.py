import re

with open("inference_client.py", "r") as f:
    text = f.read()

text = text.replace('SERVER_URL = "http://localhost:8000"', 'import os\nSERVER_URL = os.getenv("SERVER_URL", "http://localhost:8000")')

with open("inference_client.py", "w") as f:
    f.write(text)
