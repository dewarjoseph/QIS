import asyncio
import logging
import os
import torch
import numpy as np
from fastapi import FastAPI, status
from pydantic import BaseModel
from typing import List, Optional

from core.viz import plot_network_topology

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Thermodynamic Core Physics Engine")

# Global Variables
LATEST_GRAMMAR: Optional[str] = None
engine = None
env = None
embedding_queue = asyncio.Queue()

# Pydantic models
class EmbeddingData(BaseModel):
    embedding: List[float]

@app.on_event("startup")
async def background_processing_loop():
    global LATEST_GRAMMAR
    logger.info("Background processing loop started.")
    n_input = 384
    input_ids = np.arange(0, n_input)

    while True:
        try:
            # Wait for next embedding to arrive
            embedding_list = await embedding_queue.get()
            logger.info("Processing new embedding...")

            # Convert to tensor and inject
            data_point = torch.tensor(embedding_list, dtype=torch.float32, device=env.engine.device)
            env.inject_data(input_ids, data_point)

            # Decentralized, Asynchronous Agentic Loop
            # Instead of a strict batch loop, allow continuous topological diffusion

            # The "biological settle cycle" operates as an ongoing energy dissipation
            env.settle()
            
            valid_committees, extracted_text = env.action_evolution()

            if valid_committees is not None:
                logger.info("Macroscopic Coherence (Symbiogenesis) Reached!")
                
                # Expose the raw structural grammar to disk for Dark Matter Epistemology
                try:
                    env.engine.export_latent_state("latent_state.npz")
                    logger.info("Latent structural grammar exported to latent_state.npz")
                except Exception as e:
                    logger.warning(f"Failed to export latent grammar: {e}")

                # Safely grab the text we stored during check_symbiogenesis
                LATEST_GRAMMAR = extracted_text if extracted_text else "Committees formed but no grammar extracted."

                # Optional: generate visualization
                try:
                    committees_list = [c if isinstance(c, list) else c.tolist() if hasattr(c, 'tolist') else list(c) for c in valid_committees]
                    plot_network_topology(
                        W=env.engine.W,
                        internal_energy=env.engine.internal_energy,
                        committees=committees_list,
                        filename="server_symbiogenesis_topology.png"
                    )
                except Exception as viz_err:
                    logger.warning(f"Could not generate plot: {viz_err}")

            # Allow the agent loop to unblock instantly
            embedding_queue.task_done()

        except Exception as e:
            logger.error(f"Error in background asynchronous loop: {e}")
            # MUST mark task done even on error, otherwise the queue freezes forever
            embedding_queue.task_done()

        # Continuous passive cooling/diffusion phase between events
        await asyncio.sleep(0.01)

@app.post("/inject", status_code=status.HTTP_202_ACCEPTED)
async def inject_embedding(data: EmbeddingData):
    await embedding_queue.put(data.embedding)
    return {"status": "Accepted"}

@app.get("/grammar")
async def get_grammar():
    global LATEST_GRAMMAR
    if LATEST_GRAMMAR is not None:
        grammar = LATEST_GRAMMAR
        LATEST_GRAMMAR = None
        return {"grammar": grammar}
    return {"grammar": None}

if __name__ == "__main__":
    import uvicorn
    host = os.getenv("HOST", "127.0.0.1")
    uvicorn.run("train_server:app", host=host, port=8000, reload=True)
