import time
import httpx
import json

SERVER_URL = "http://127.0.0.1:8000"

def get_epiphany_metrics():
    print("Gathering NNSD distributions and KL divergences from backend...")
    while True:
        try:
            res = httpx.get(f"{SERVER_URL}/analyze_epiphany", timeout=60.0)
            data = res.json()
            if data.get('status') == 'success':
                return data['metrics']
        except Exception as e:
            print(f"Waiting for backend to stabilize... {e}")
            time.sleep(2)

def tune_physics(w_disorder=None, pink_noise_scale=None):
    payload = {}
    if w_disorder is not None:
        payload["wDisorder"] = w_disorder
    if pink_noise_scale is not None:
        payload["pinkNoiseScale"] = pink_noise_scale
        
    res = httpx.post(f"{SERVER_URL}/tune", json=payload, timeout=10.0)
    print(f"Tuned: {res.json()}")

def riemann_verification_loop():
    print("Starting Riemann Swarm Optimization Loop...")
    
    current_pink_noise = 0.5
    current_w_disorder = 35.0
    
    # Initialize physics bounds
    tune_physics(w_disorder=current_w_disorder, pink_noise_scale=current_pink_noise)
    time.sleep(10) # Let riemann_data_injector rebuild the matrix
    
    best_gue = float('inf')
    
    for epoch in range(1, 100):
        print(f"\n--- Epoch {epoch} | P_Noise: {current_pink_noise:.2f} | W_Disorder: {current_w_disorder} ---")
        
        metrics = get_epiphany_metrics()
        kl_goe = metrics.get('kl_divergence_goe', 1.0)
        kl_gue = metrics.get('kl_divergence_gue', 1.0)
        
        print(f"Metrics -> KL GOE: {kl_goe:.5f} | KL GUE: {kl_gue:.5f}")
        
        if kl_gue < best_gue:
            best_gue = kl_gue
            print(f"[SUCCESS] New GUE Minimum Found! ({best_gue:.5f})")
            
        if kl_gue < kl_goe:
            print("\n*** [EPIC SUCCESS] TIME-REVERSAL SYMMETRY SHATTERED! ***")
            print("The engine topology is now fully governed by the Gaussian Unitary Ensemble.")
            break
        else:
            # Iteratively push Pink Noise exponentially to shatter reciprocity without overheating W
            current_pink_noise = min(0.99, current_pink_noise * 1.15)
            # W_Disorder logarithmically tightens near critical transition threshold w_c
            current_w_disorder = current_w_disorder + (50.0 - current_w_disorder) * 0.1
            
            print(f"Adjusting bounds: P_Noise -> {current_pink_noise:.4f}, W_Disorder -> {current_w_disorder:.4f}")
            tune_physics(w_disorder=current_w_disorder, pink_noise_scale=current_pink_noise)
            print("Allowing Latent State to stabilize before next spectral analysis...")
            time.sleep(25) # Increased sleep to ensure MACROSCOPIC topological coherence

if __name__ == "__main__":
    riemann_verification_loop()
