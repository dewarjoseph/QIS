import asyncio
import logging
import torch
import numpy as np
from fastapi import FastAPI, BackgroundTasks, status
from pydantic import BaseModel
from typing import List, Optional

from core.engine import VectorizedEnergeticEngine
from core.agent import ActiveInferenceEnvironment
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
async def startup_event():
    global engine, env
    logger.info("Initializing GPU Engine...")
    n_input = 384
    n_hidden = 1000
    total_nodes = n_input + n_hidden

    engine = VectorizedEnergeticEngine(n_nodes=total_nodes)

    input_ids = np.arange(0, n_input)
    hidden_ids = np.arange(n_input, total_nodes)
    output_ids = np.array([], dtype=int)

    engine.init_layered_topology(input_ids, hidden_ids, output_ids)
    env = ActiveInferenceEnvironment(engine)
    logger.info(f"Engine instantiated on {engine.device}")

    # Start background loop
    asyncio.create_task(background_processing_loop())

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

            # Run physics
            env.settle()
            valid_committees, grammar_text = env.action_evolution()

            if grammar_text is not None:
                logger.info("Symbiogenesis Event Detected!")
                LATEST_GRAMMAR = grammar_text

                # Optional: generate visualization
                committees_list = [c.tolist() for c in valid_committees]
                plot_network_topology(
                    W=env.engine.W,
                    internal_energy=env.engine.internal_energy,
                    committees=committees_list,
                    filename="server_symbiogenesis_topology.png"
                )

            embedding_queue.task_done()

        except Exception as e:
            logger.error(f"Error in background processing loop: {e}")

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
    uvicorn.run("train_server:app", host="0.0.0.0", port=8000, reload=True)
