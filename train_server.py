import asyncio
import logging
import os
import re
import torch
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional, Dict, Any

from core.viz import plot_network_topology
from core.agent import QISAgent
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global Variables
LATEST_GRAMMAR: Optional[str] = None
agent = None
embedding_queue = asyncio.Queue()
background_task = None

# Pydantic models
class EmbeddingData(BaseModel):
    embedding: List[float]

class TextData(BaseModel):
    text_input: str

class TuneParams(BaseModel):
    decoherenceFactor: Optional[float] = None
    plasticityScale: Optional[float] = None
    thermalCooling: Optional[float] = None
    wDisorder: Optional[float] = None
    pinkNoiseAlpha: Optional[float] = None
    pinkNoiseScale: Optional[float] = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    # Startup
    global background_task
    background_task = asyncio.create_task(background_processing_loop())
    yield
    # Shutdown
    if background_task:
        background_task.cancel()
        try:
            await background_task
        except asyncio.CancelledError:
            pass

app = FastAPI(title="Quantum Glass Predictive Engine", lifespan=lifespan)

# Security: Define allowed origins for CORS to prevent unauthorized cross-origin access.
origins = [
    "http://localhost:8501",
    "http://127.0.0.1:8501",
    "http://localhost:8000",
    "http://127.0.0.1:8000",
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["GET", "POST"],
    allow_headers=["Content-Type"],
)

# Lazy-loaded sentence embedder for /inject_text
_embedder = None

def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer('all-MiniLM-L6-v2')
        logger.info("SentenceTransformer loaded for /inject_text endpoint")
    return _embedder

async def background_processing_loop():
    global LATEST_GRAMMAR, agent
    logger.info("Background processing loop started.")

    # Initialize the sovereign QISAgent with Quantum Glass Engine
    n_input = 384
    # Ensure TOPOLOGY_SIZE is large enough for the inputs
    if config.TOPOLOGY_SIZE < n_input:
        config.TOPOLOGY_SIZE = n_input + 100

    agent = QISAgent(input_dim=n_input, output_dim=0)
    logger.info(f"Agent initialized with Topology Size: {config.TOPOLOGY_SIZE}")

    while True:
        try:
            # Wait for next embedding to arrive
            embedding_list = await embedding_queue.get()
            logger.info("Processing new embedding injection...")

            # Decentralized, Asynchronous Agentic Loop offloaded to prevent blocking the async event loop
            valid_committees, extracted_text = await asyncio.to_thread(agent.perceive_and_adapt, embedding_list)

            if valid_committees is not None:
                logger.info("Macroscopic Coherence (Symbiogenesis) Reached!")
                
                # Expose the raw structural grammar to disk for Dark Matter Epistemology
                try:
                    await asyncio.to_thread(agent.engine.export_latent_state, "latent_state.npz")
                    logger.info("Latent structural grammar exported to latent_state.npz")
                except Exception as e:
                    logger.warning(f"Failed to export latent grammar: {e}")

                LATEST_GRAMMAR = extracted_text if extracted_text else "Committees formed but no grammar extracted."

                # Optional: generate visualization
                try:
                    # Collect NNSD Epiphany telemetry
                    epiphany_res = await analyze_epiphany()
                    metrics_data = epiphany_res.get('metrics', {})
                    
                    import os
                    os.makedirs("history_frames", exist_ok=True)
                    
                    global epoch_counter
                    if 'epoch_counter' not in globals():
                        epoch_counter = 0
                    epoch_counter += 1

                    # Construct HUD metadata
                    metrics = {
                        'epoch': epoch_counter,
                        'kl_gue': metrics_data.get('kl_divergence_gue', 1.0),
                        'kl_goe': metrics_data.get('kl_divergence_goe', 1.0),
                        'valid_eigenvalues': metrics_data.get('valid_eigenvalues', 0),
                        'pink_noise': getattr(config, 'PINK_NOISE_SCALE', 'N/A')
                    }

                    committees_list = [c if isinstance(c, list) else c.tolist() if hasattr(c, 'tolist') else list(c) for c in valid_committees]
                    await asyncio.to_thread(
                        plot_network_topology,
                        W=agent.engine.W,
                        internal_energy=agent.engine.error.abs(),
                        committees=committees_list,
                        filename=f"history_frames/frame_{epoch_counter:04d}.png",
                        epiphany_metrics=metrics
                    )
                except Exception as viz_err:
                    logger.warning(f"Could not generate plot: {viz_err}")
                    with open("viz_err.txt", "a") as f:
                        f.write(f"Viz error: {str(viz_err)}\n")

            embedding_queue.task_done()

        except Exception as e:
            logger.error(f"Error in background asynchronous loop: {e}")
            embedding_queue.task_done()

        # Continuous passive cooling/diffusion phase between events
        await asyncio.sleep(0.01)

@app.post("/inject", status_code=status.HTTP_202_ACCEPTED)
async def inject_embedding(data: EmbeddingData):
    await embedding_queue.put(data.embedding)
    return {"status": "Accepted"}

@app.post("/inject_text", status_code=status.HTTP_202_ACCEPTED)
async def inject_text(data: TextData):
    """
    Accepts raw text, embeds it server-side using sentence-transformers,
    and injects the embedding into the QIS engine. Designed for MCP tool callers
    (e.g., MoMoA Swarm agents) that don't have local embedding capability.
    """
    try:
        embedder = get_embedder()
        embedding = embedder.encode(data.text_input).tolist()
        await embedding_queue.put(embedding)
        return {"status": "Accepted", "embedding_dim": len(embedding)}
    except Exception as e:
        logger.error(f"Failed to embed text: {e}")
        return {"status": "Error", "detail": str(e)}

@app.get("/grammar")
async def get_grammar():
    global LATEST_GRAMMAR
    if LATEST_GRAMMAR is not None:
        grammar = LATEST_GRAMMAR
        LATEST_GRAMMAR = None
        return {"grammar": grammar}
    return {"grammar": None}

@app.get("/status")
async def get_status():
    """
    Returns current engine telemetry and quantum glass phase diagnostics.
    Used by MoMoA swarm agents to determine if the system is in the optimal
    NEE phase or stuck in MBL/ergodic extremes.
    """
    if agent is None:
        return {"status": "not_initialized", "detail": "Agent not yet initialized"}
    
    glass_telemetry = agent.engine.get_glass_telemetry()
    
    return {
        "status": "running",
        "topology_size": config.TOPOLOGY_SIZE,
        "w_disorder": getattr(config, 'W_DISORDER', 10.0),
        "pink_noise_alpha": getattr(config, 'PINK_NOISE_ALPHA', 0.9),
        "pink_noise_scale": getattr(config, 'PINK_NOISE_SCALE', 0.1),
        "glass_phase": glass_telemetry,
        "has_grammar": LATEST_GRAMMAR is not None,
    }

@app.post("/tune")
async def tune_physics(params: TuneParams):
    """
    Live hyperparameter adjustment endpoint. Writes changes to config.py
    and updates the runtime config module. Enables autonomous swarm tuning
    to drive the engine into the optimal NEE glass phase.
    """
    updates: Dict[str, Any] = {}
    
    # Map API params to config.py variable names
    param_map = {
        'decoherenceFactor': ('DECOHERENCE_FACTOR', params.decoherenceFactor),
        'plasticityScale': ('PLASTICITY_SCALE', params.plasticityScale),
        'thermalCooling': ('THERMAL_COOLING', params.thermalCooling),
        'wDisorder': ('W_DISORDER', params.wDisorder),
        'pinkNoiseAlpha': ('PINK_NOISE_ALPHA', params.pinkNoiseAlpha),
        'pinkNoiseScale': ('PINK_NOISE_SCALE', params.pinkNoiseScale),
    }
    
    for api_key, (config_key, value) in param_map.items():
        if value is not None:
            updates[config_key] = value
            # Update runtime config immediately
            setattr(config, config_key, value)
    
    if not updates:
        return {"status": "no_changes", "detail": "No parameters provided"}
    
    # Persist to config.py on disk
    try:
        config_path = os.path.join(os.path.dirname(__file__), 'config.py')
        with open(config_path, 'r') as f:
            content = f.read()
        
        for key, val in updates.items():
            # Replace existing parameter or append if not found
            pattern = rf"^{key}\s*=\s*[0-9.]+.*$"
            replacement = f"{key} = {val}"
            new_content, count = re.subn(pattern, replacement, content, flags=re.MULTILINE)
            if count > 0:
                content = new_content
            else:
                # Append the new parameter
                content += f"\n{key} = {val}\n"
        
        with open(config_path, 'w') as f:
            f.write(content)
        
        logger.info(f"Config updated: {updates}")
    except Exception as e:
        logger.warning(f"Failed to persist config changes to disk: {e}")
        return {"status": "partial", "detail": f"Runtime updated but disk write failed: {e}", "updates": updates}
    
    return {"status": "success", "updates": updates}

@app.get("/analyze_epiphany")
async def analyze_epiphany():
    """
    Extracts the latent_state.npz adjacency matrix, computes the Nearest Neighbor Spacing 
    Distribution (NNSD) of its eigenvalues, and calculates the Riemann Loss (KL Divergence 
    against GUE and GOE theoretical distributions).
    """
    import scipy.stats as stats
    try:
        if not os.path.exists("latent_state.npz"):
            return {"status": "error", "detail": "latent_state.npz not found. Wait for symbiogenesis."}
        
        # 1. Load the latent grammar
        data = np.load("latent_state.npz")
        W = data['W']
        
        # 2. Symmetrize to form a Hermitian-like matrix for real eigenvalues
        H = (W + W.T) / 2.0
        
        # 3. Compute eigenvalues
        evals = np.linalg.eigvalsh(H)
        evals = np.sort(evals)
        
        # 4. Calculate Nearest Neighbor Spacings
        spacings = np.diff(evals)
        # Filter out trivial zero-spacings (disconnected nodes)
        spacings = spacings[spacings > 1e-8]
        
        if len(spacings) == 0:
             return {"status": "error", "detail": "No valid interconnected eigenvalues found. Graph may be collapsed."}
             
        # 5. Unfold the spectrum (normalize to mean spacing of 1.0)
        s = spacings / np.mean(spacings)
        
        # 6. Generate empirical distribution
        hist, bin_edges = np.histogram(s, bins=50, density=True)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        # Avoid zeros for KL divergence
        hist = np.where(hist == 0, 1e-10, hist)
        
        # 7. Theoretical Distributions
        # Gaussian Orthogonal Ensemble (GOE) Wigner Surmise
        p_goe = (np.pi / 2.0) * bin_centers * np.exp(- (np.pi / 4.0) * (bin_centers ** 2))
        p_goe = np.where(p_goe == 0, 1e-10, p_goe)
        
        # Gaussian Unitary Ensemble (GUE) Wigner Surmise (The Riemann Match)
        p_gue = (32.0 / (np.pi ** 2)) * (bin_centers ** 2) * np.exp(- (4.0 / np.pi) * (bin_centers ** 2))
        p_gue = np.where(p_gue == 0, 1e-10, p_gue)
        
        # 8. Calculate Kullback-Leibler (KL) Divergence (Riemann Loss)
        kl_goe = stats.entropy(hist, p_goe)
        kl_gue = stats.entropy(hist, p_gue)
        
        logger.info(f"Epiphany Analysis Complete. GUE Loss: {kl_gue:.4f} | GOE Loss: {kl_goe:.4f}")
        
        return {
            "status": "success",
            "metrics": {
                "kl_divergence_goe": float(kl_goe),
                "kl_divergence_gue": float(kl_gue),
                "mean_level_spacing": float(np.mean(spacings)),
                "valid_eigenvalues": len(s) + 1,
            },
            "distributions": {
                "empirical_spacing_bins": bin_centers.tolist(),
                "empirical_density": hist.tolist()
            }
        }
        
    except Exception as e:
        logger.error(f"Analysis failed: {e}")
        return {"status": "error", "detail": str(e)}

if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "127.0.0.1")
    uvicorn.run("train_server:app", host=host, port=8000, reload=False)
