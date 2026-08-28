import asyncio
import logging
import os
import re
import json
import uuid
import time
import traceback
from threading import Thread

import torch
import numpy as np
from watchdog.observers import Observer
from watchdog.events import FileSystemEventHandler

from core.viz import plot_network_topology
from core.agent import QISAgent
import config

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Global Variables
LATEST_GRAMMAR = None
agent = QISAgent(input_dim=384, output_dim=0)
embedding_queue = asyncio.Queue()
SWARM_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), '../MoMoA-Antigravitish/.swarm'))
IPC_DIR = os.path.join(SWARM_DIR, 'ipc')
QIS_CONFIG_FILE = os.path.join(SWARM_DIR, 'qis_config.json')

os.makedirs(IPC_DIR, exist_ok=True)

_embedder = None
def get_embedder():
    global _embedder
    if _embedder is None:
        from sentence_transformers import SentenceTransformer
        _embedder = SentenceTransformer('all-MiniLM-L6-v2')
        logger.info("SentenceTransformer loaded for text injection")
    return _embedder

async def analyze_epiphany():
    global agent
    try:
        W = None
        if agent is not None and hasattr(agent, 'engine') and hasattr(agent.engine, 'W') and agent.engine.W is not None:
            if isinstance(agent.engine.W, torch.Tensor):
                W = agent.engine.W.detach().cpu().numpy()
            else:
                W = np.array(agent.engine.W)
        elif os.path.exists("latent_state.npz"):
            data = np.load("latent_state.npz")
            W = data['W']
        elif os.path.exists(os.path.join(SWARM_DIR, "latent_state.npz")):
            data = np.load(os.path.join(SWARM_DIR, "latent_state.npz"))
            W = data['W']
        else:
            return {"status": "error", "detail": "latent_state.npz not found. Wait for symbiogenesis."}
        
        H = (W + W.T) / 2.0
        evals = np.linalg.eigvalsh(H)
        evals = np.sort(evals)
        spacings = np.diff(evals)
        spacings = spacings[spacings > 1e-8]
        
        if len(spacings) == 0:
             return {"status": "error", "detail": "No valid interconnected eigenvalues found. Graph may be collapsed."}
             
        s = spacings / np.mean(spacings)
        hist, bin_edges = np.histogram(s, bins=50, density=True)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
        
        hist = np.where(hist == 0, 1e-10, hist)
        
        p_goe = (np.pi / 2.0) * bin_centers * np.exp(- (np.pi / 4.0) * (bin_centers ** 2))
        p_goe = np.where(p_goe == 0, 1e-10, p_goe)
        
        p_gue = (32.0 / (np.pi ** 2)) * (bin_centers ** 2) * np.exp(- (4.0 / np.pi) * (bin_centers ** 2))
        p_gue = np.where(p_gue == 0, 1e-10, p_gue)
        
        def manual_entropy(P, Q):
            P = P / np.sum(P)
            Q = Q / np.sum(Q)
            valid = (P > 0) & (Q > 0)
            return np.sum(P[valid] * np.log(P[valid] / Q[valid]))

        kl_goe = manual_entropy(hist, p_goe)
        kl_gue = manual_entropy(hist, p_gue)
        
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

async def background_processing_loop():
    global LATEST_GRAMMAR, agent
    logger.info("Background processing loop started.")

    n_input = 384
    if config.TOPOLOGY_SIZE < n_input:
        config.TOPOLOGY_SIZE = n_input + 100

    agent = QISAgent(input_dim=n_input, output_dim=0)
    logger.info(f"Agent initialized with Topology Size: {config.TOPOLOGY_SIZE}")

    while True:
        try:
            embedding_list = await embedding_queue.get()
            logger.info("Processing new embedding injection...")

            valid_committees, extracted_text = await asyncio.to_thread(agent.perceive_and_adapt, embedding_list)

            if valid_committees is not None:
                logger.info("Macroscopic Coherence (Symbiogenesis) Reached!")
                
                try:
                    await asyncio.to_thread(agent.engine.export_latent_state, "latent_state.npz")
                    logger.info("Latent structural grammar exported to latent_state.npz")
                except Exception as e:
                    logger.warning(f"Failed to export latent grammar: {e}")

                LATEST_GRAMMAR = extracted_text if extracted_text else "Committees formed but no grammar extracted."

                try:
                    epiphany_res = await analyze_epiphany()
                    metrics_data = epiphany_res.get('metrics', {})
                    
                    os.makedirs("history_frames", exist_ok=True)
                    
                    global epoch_counter
                    if 'epoch_counter' not in globals():
                        epoch_counter = 0
                    epoch_counter += 1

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
            try:
                embedding_queue.task_done()
            except ValueError:
                pass

        await asyncio.sleep(0.01)

def apply_tuning_params(params):
    updates = {}
    param_map = {
        'decoherenceFactor': ('DECOHERENCE_FACTOR', params.get('decoherenceFactor')),
        'plasticityScale': ('PLASTICITY_SCALE', params.get('plasticityScale')),
        'thermalCooling': ('THERMAL_COOLING', params.get('thermalCooling')),
        'wDisorder': ('W_DISORDER', params.get('wDisorder')),
        'pinkNoiseAlpha': ('PINK_NOISE_ALPHA', params.get('pinkNoiseAlpha')),
        'pinkNoiseScale': ('PINK_NOISE_SCALE', params.get('pinkNoiseScale')),
    }
    
    for api_key, (config_key, value) in param_map.items():
        if value is not None:
            updates[config_key] = value
            setattr(config, config_key, value)
    
    if not updates:
        return
    
    try:
        config_path = os.path.join(os.path.dirname(__file__), 'config.py')
        with open(config_path, 'r') as f:
            content = f.read()
        
        for key, val in updates.items():
            pattern = rf"^{key}\s*=\s*[0-9.]+.*$"
            replacement = f"{key} = {val}"
            new_content, count = re.subn(pattern, replacement, content, flags=re.MULTILINE)
            if count > 0:
                content = new_content
            else:
                content += f"\n{key} = {val}\n"
        
        with open(config_path, 'w') as f:
            f.write(content)
        
        logger.info(f"Config updated from file watcher: {updates}")
    except Exception as e:
        logger.warning(f"Failed to persist config changes to disk: {e}")

PROCESSED_REQUESTS = set()

class SwarmHandler(FileSystemEventHandler):
    def __init__(self, loop):
        self.loop = loop

    def on_created(self, event):
        if not event.is_directory:
            self.handle_file(event.src_path)

    def on_modified(self, event):
        if not event.is_directory:
            self.handle_file(event.src_path)

    def handle_file(self, filepath):
        if not filepath:
            return
        norm_path = os.path.normcase(os.path.abspath(filepath))
        norm_config = os.path.normcase(os.path.abspath(QIS_CONFIG_FILE))
        norm_ipc = os.path.normcase(os.path.abspath(IPC_DIR))
        filename = os.path.basename(filepath)

        if norm_path == norm_config:
            self.handle_config_change(filepath)
            return

        if norm_path.startswith(norm_ipc) and filename.startswith("req_") and filename.endswith(".json"):
            self.handle_ipc_request(filepath, filename)

    def handle_config_change(self, filepath):
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            apply_tuning_params(data)
        except Exception as e:
            logger.error(f"Error parsing {filepath}: {e}")

    def handle_ipc_request(self, filepath, filename):
        if filename in PROCESSED_REQUESTS:
            return
        PROCESSED_REQUESTS.add(filename)
        if len(PROCESSED_REQUESTS) > 10000:
            PROCESSED_REQUESTS.clear()

        if not os.path.exists(filepath):
            return
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                req_data = json.load(f)
        except Exception as e:
            return

        # Extract type and UUID: req_TYPE_UUID.json
        match = re.match(r'^req_(.+)_(.+)\.json$', filename, re.IGNORECASE)
        if not match:
            return
            
        req_type = match.group(1)
        req_id = match.group(2)
            
        res_file = os.path.join(IPC_DIR, f"res_{req_id}.json")

        async def process_request():
            global LATEST_GRAMMAR, agent
            response_data = {"status": "error", "detail": "Unknown request type"}

            try:
                if req_type == "inject":
                    embedding = req_data.get("embedding")
                    if embedding:
                        await embedding_queue.put(embedding)
                        response_data = {"status": "success", "detail": "Accepted"}
                    else:
                        response_data = {"status": "error", "detail": "No embedding provided"}

                elif req_type == "inject_text":
                    text = req_data.get("text_input")
                    if text:
                        embedder = get_embedder()
                        embedding = embedder.encode(text).tolist()
                        await embedding_queue.put(embedding)
                        response_data = {"status": "success", "detail": "Accepted", "embedding_dim": len(embedding)}
                    else:
                        response_data = {"status": "error", "detail": "No text provided"}

                elif req_type == "grammar":
                    if LATEST_GRAMMAR is not None:
                        grammar = LATEST_GRAMMAR
                        LATEST_GRAMMAR = None
                        response_data = {"grammar": grammar}
                    else:
                        response_data = {"grammar": None}

                elif req_type == "status":
                    if agent is None:
                        response_data = {"status": "not_initialized", "detail": "Agent not yet initialized"}
                    else:
                        glass_telemetry = agent.engine.get_glass_telemetry()
                        response_data = {
                            "status": "running",
                            "topology_size": config.TOPOLOGY_SIZE,
                            "w_disorder": getattr(config, 'W_DISORDER', 10.0),
                            "pink_noise_alpha": getattr(config, 'PINK_NOISE_ALPHA', 0.9),
                            "pink_noise_scale": getattr(config, 'PINK_NOISE_SCALE', 0.1),
                            "glass_phase": glass_telemetry,
                            "has_grammar": LATEST_GRAMMAR is not None,
                        }

                elif req_type == "analyze":
                    response_data = await analyze_epiphany()

                elif req_type == "clear_state":
                    while not embedding_queue.empty():
                        try:
                            embedding_queue.get_nowait()
                            embedding_queue.task_done()
                        except asyncio.QueueEmpty:
                            break
                    if os.path.exists("latent_state.npz"):
                        try:
                            os.remove("latent_state.npz")
                        except Exception:
                            pass
                    LATEST_GRAMMAR = None
                    global epoch_counter
                    epoch_counter = 0
                    if agent is not None and hasattr(agent, 'engine'):
                        n_input = 384
                        if config.TOPOLOGY_SIZE < n_input:
                            config.TOPOLOGY_SIZE = n_input + 100
                        agent = QISAgent(input_dim=n_input, output_dim=0)
                    response_data = {"status": "success", "detail": "QIS state cleared and reset."}

                elif req_type == "shutdown":
                    response_data = {"status": "success", "detail": "QIS Server shutting down."}
                    with open(res_file, 'w') as f:
                        json.dump(response_data, f)
                    try:
                        os.remove(filepath)
                    except Exception:
                        pass
                    logger.info("Shutdown requested via IPC. Exiting.")
                    os._exit(0)


            except Exception as e:
                logger.error(f"IPC Request processing failed for {req_type} ({filename}): {e}\n{traceback.format_exc()}")
                response_data = {"status": "error", "detail": str(e)}

            for attempt in range(5):
                try:
                    with open(res_file, 'w', encoding='utf-8') as f:
                        json.dump(response_data, f)
                    break
                except Exception as write_err:
                    if attempt == 4:
                        logger.error(f"Failed to write res file {res_file}: {write_err}")
                    time.sleep(0.02)
            
            try:
                if os.path.exists(filepath):
                    os.remove(filepath)
            except Exception:
                pass

        asyncio.run_coroutine_threadsafe(process_request(), self.loop)

async def ipc_polling_loop(handler):
    in_flight = set()
    while True:
        try:
            if os.path.exists(IPC_DIR):
                for fname in os.listdir(IPC_DIR):
                    if fname.startswith("req_") and fname.endswith(".json") and fname not in in_flight:
                        in_flight.add(fname)
                        fpath = os.path.join(IPC_DIR, fname)
                        handler.handle_ipc_request(fpath, fname)
                        in_flight.discard(fname)
        except Exception:
            pass
        await asyncio.sleep(0.04)

async def main():
    logger.info(f"Watching SWARM_DIR: {SWARM_DIR}")
    
    loop = asyncio.get_running_loop()
    
    event_handler = SwarmHandler(loop)
    observer = Observer()
    observer.schedule(event_handler, path=SWARM_DIR, recursive=True)
    observer.start()

    bg_task = asyncio.create_task(background_processing_loop())
    ipc_task = asyncio.create_task(ipc_polling_loop(event_handler))

    try:
        while True:
            await asyncio.sleep(3600)
    except asyncio.CancelledError:
        pass
    finally:
        observer.stop()
        observer.join()
        bg_task.cancel()
        ipc_task.cancel()

LOCK_FILE = os.path.join(IPC_DIR, "train_server.pid")

def acquire_pid_lock():
    os.makedirs(IPC_DIR, exist_ok=True)
    if os.path.exists(LOCK_FILE):
        try:
            with open(LOCK_FILE, 'r') as f:
                old_pid = int(f.read().strip())
            if old_pid != os.getpid():
                import ctypes
                kernel32 = ctypes.windll.kernel32
                PROCESS_QUERY_INFORMATION = 0x0400
                handle = kernel32.OpenProcess(PROCESS_QUERY_INFORMATION, False, old_pid)
                if handle != 0:
                    kernel32.CloseHandle(handle)
                    logger.info(f"Another train_server.py instance (PID {old_pid}) is already active. Exiting.")
                    sys.exit(0)
        except Exception:
            pass
    try:
        with open(LOCK_FILE, 'w') as f:
            f.write(str(os.getpid()))
    except Exception:
        pass

if __name__ == "__main__":
    acquire_pid_lock()
    asyncio.run(main())
