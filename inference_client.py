import torch
import requests
import time
import logging
from sentence_transformers import SentenceTransformer
from transformers import pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SERVER_URL = "http://127.0.0.1:8000"

def main():
    logger.info("Initializing Interactive Inference Client...")

    # 1. Load Embedding Model
    logger.info("Loading SentenceTransformer...")
    embedding_model = SentenceTransformer('all-MiniLM-L6-v2')

    # 2. Load Generative LLM (Mouthpiece)
    logger.info("Loading Generative LLM 'TinyLlama-1.1B-Chat-v1.0'...")
    device = 0 if torch.cuda.is_available() else -1
    chat_pipeline = pipeline(
        "text-generation",
        model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        torch_dtype=torch.float16 if device == 0 else torch.float32,
        device=device
    )

    # ANSI Color Codes for better CLI UX
    CYAN = '\033[96m'
    GREEN = '\033[92m'
    BLUE = '\033[94m'
    MAGENTA = '\033[95m'
    RED = '\033[91m'
    RESET = '\033[0m'
    DIM = '\033[2m'

    print(f"\n{CYAN}======================================================={RESET}")
    print(f"   {CYAN}THERMODYNAMIC AI CHAT TERMINAL INITIALIZED{RESET}")
    print(f"   {DIM}Type your messages. The matrix will absorb them.{RESET}")
    print(f"   {DIM}Type 'exit' or 'quit' to stop.{RESET}")
    print(f"{CYAN}======================================================={RESET}\n")

    while True:
        # Get user input
        user_text = input(f"{GREEN}You: {RESET}")
        if user_text.lower() in ['exit', 'quit']:
            break
        if not user_text.strip():
            continue

        # Convert to 384-d tensor and send to GPU Server
        embedding = embedding_model.encode(user_text)
        try:
            requests.post(f"{SERVER_URL}/inject", json={"embedding": embedding.tolist()})
        except requests.exceptions.ConnectionError:
            print(f"{RED}[Error: Cannot connect to train_server. Is it running?]{RESET}")
            continue

        # Poll the server to see if this message triggered a topological collapse
        grammar_found = False
        print(f"{DIM}[Matrix absorbing data...]{RESET}")
        
        for _ in range(3): # Poll 3 times
            time.sleep(1.5)
            resp = requests.get(f"{SERVER_URL}/grammar")
            if resp.status_code == 200:
                data = resp.json()
                if data and data.get("grammar"):
                    grammar_text = data["grammar"]
                    print(f"\n{MAGENTA}[SYMBIOGENESIS DETECTED in the Physics Engine]{RESET}\n{MAGENTA}{grammar_text}{RESET}")

                    # Use the LLM to explain the physics
                    prompt = f"<|system|>\nYou are a thermodynamic AI. You just formed these physical abstractions: {grammar_text}. Explain what semantic connection you just made regarding the user's messages. Keep it brief.<|user|>\n{user_text}<|assistant|>\n"
                    
                    response = chat_pipeline(prompt, max_new_tokens=150, truncation=True)
                    clean_response = response[0]['generated_text'].split("<|assistant|>\n")[-1]
                    
                    print(f"\n{BLUE}AI: {clean_response}{RESET}\n")
                    grammar_found = True
                    break
        
        if not grammar_found:
            print(f"{DIM}[Data absorbed into the heat bath. No new abstractions formed yet.]{RESET}\n")

if __name__ == "__main__":
    main()
