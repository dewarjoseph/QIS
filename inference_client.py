import torch
import requests
import time
import sys
import logging
from sentence_transformers import SentenceTransformer
from transformers import pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

SERVER_URL = "http://127.0.0.1:8000"

class Colors:
    HEADER = '\033[95m'
    OKBLUE = '\033[94m'
    OKCYAN = '\033[96m'
    OKGREEN = '\033[92m'
    WARNING = '\033[93m'
    FAIL = '\033[91m'
    ENDC = '\033[0m'
    BOLD = '\033[1m'
    UNDERLINE = '\033[4m'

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

    print(f"\n{Colors.HEADER}{Colors.BOLD}======================================================={Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}   THERMODYNAMIC AI CHAT TERMINAL INITIALIZED{Colors.ENDC}")
    print(f"{Colors.OKCYAN}   Type your messages. The matrix will absorb them.{Colors.ENDC}")
    print(f"{Colors.OKCYAN}   Type 'exit' or 'quit' to stop.{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}======================================================={Colors.ENDC}\n")

    while True:
        # Get user input
        user_text = input(f"{Colors.OKGREEN}{Colors.BOLD}You:{Colors.ENDC} ")
        if user_text.lower() in ['exit', 'quit']:
            break
        if not user_text.strip():
            continue

        # Convert to 384-d tensor and send to GPU Server
        embedding = embedding_model.encode(user_text)
        try:
            requests.post(f"{SERVER_URL}/inject", json={"embedding": embedding.tolist()})
        except requests.exceptions.ConnectionError:
            print(f"{Colors.FAIL}[Error: Cannot connect to train_server. Is it running?]{Colors.ENDC}")
            continue

        # Poll the server to see if this message triggered a topological collapse
        grammar_found = False

        spinner = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏']
        spinner_idx = 0

        print(f"{Colors.OKCYAN}[Matrix absorbing data...] {Colors.ENDC}", end="", flush=True)
        
        for _ in range(3): # Poll 3 times
            # Break 1.5s sleep into 15 chunks of 0.1s for the spinner
            for _ in range(15):
                print(f"\b{Colors.OKCYAN}{spinner[spinner_idx % len(spinner)]}{Colors.ENDC}", end="", flush=True)
                spinner_idx += 1
                time.sleep(0.1)

            resp = requests.get(f"{SERVER_URL}/grammar")
            if resp.status_code == 200:
                data = resp.json()
                if data and data.get("grammar"):
                    # Clear the spinner line before printing new info
                    sys.stdout.write('\r\033[K')

                    grammar_text = data["grammar"]
                    print(f"\n{Colors.WARNING}{Colors.BOLD}[SYMBIOGENESIS DETECTED in the Physics Engine]{Colors.ENDC}\n{Colors.WARNING}{grammar_text}{Colors.ENDC}")

                    # Use the LLM to explain the physics
                    prompt = f"<|system|>\nYou are a thermodynamic AI. You just formed these physical abstractions: {grammar_text}. Explain what semantic connection you just made regarding the user's messages. Keep it brief.<|user|>\n{user_text}<|assistant|>\n"
                    
                    response = chat_pipeline(prompt, max_new_tokens=150, truncation=True)
                    clean_response = response[0]['generated_text'].split("<|assistant|>\n")[-1]
                    
                    print(f"\n{Colors.HEADER}{Colors.BOLD}AI:{Colors.ENDC} {clean_response}\n")
                    grammar_found = True
                    break
        
        if not grammar_found:
            # Clear the spinner line
            sys.stdout.write('\r\033[K')
            print(f"{Colors.OKBLUE}[Data absorbed into the heat bath. No new abstractions formed yet.]{Colors.ENDC}\n")

if __name__ == "__main__":
    main()
