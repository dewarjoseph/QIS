import httpx
import time

print("Forcing 50 data injections into QIS Engine to trigger Symbiogenesis mapping...")
for i in range(50):
    try:
        res = httpx.post("http://127.0.0.1:8000/inject_text", json={"text_input": f"Forced anomaly mapping epoch {i} data injection testing the boundary."}, timeout=5.0)
        print(f"Injection {i}: {res.status_code}")
    except Exception as e:
        print(f"Failed {i}: {e}")
    time.sleep(1) # Engine processes in background

print("Done. Check history_frames/ directory for outputs.")
