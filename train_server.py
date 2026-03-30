import asyncio
import logging
import os
import torch
import numpy as np
from contextlib import asynccontextmanager
from fastapi import FastAPI, status
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional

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

app = FastAPI(title="Predictive Coding Core Engine", lifespan=lifespan)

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

async def background_processing_loop():
    global LATEST_GRAMMAR, agent
    logger.info("Background processing loop started.")

    # Initialize the sovereign QISAgent with Predictive Coding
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

            # Decentralized, Asynchronous Agentic Loop
            # The agent perceives the incoming environmental data, calculates local prediction error,
            # diffuses energy across the topology, and immediately applies Thermodynamic Plasticity.
            valid_committees, extracted_text = agent.perceive_and_adapt(embedding_list)

            if valid_committees is not None:
                logger.info("Macroscopic Coherence (Symbiogenesis) Reached!")
                
                # Expose the raw structural grammar to disk for Dark Matter Epistemology
                try:
                    agent.engine.export_latent_state("latent_state.npz")
                    logger.info("Latent structural grammar exported to latent_state.npz")
                except Exception as e:
                    logger.warning(f"Failed to export latent grammar: {e}")

                # Safely grab the text we stored during check_symbiogenesis
                LATEST_GRAMMAR = extracted_text if extracted_text else "Committees formed but no grammar extracted."

                # Optional: generate visualization
                try:
                    committees_list = [c if isinstance(c, list) else c.tolist() if hasattr(c, 'tolist') else list(c) for c in valid_committees]
                    plot_network_topology(
                        W=agent.engine.W,
                        internal_energy=agent.engine.error.abs(), # Heat mapping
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
