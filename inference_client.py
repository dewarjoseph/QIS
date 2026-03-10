import torch
import requests
import sys
import time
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
    print(f"{Colors.OKCYAN}   Type 'exit', 'quit', or press Ctrl+C to stop.{Colors.ENDC}")
    print(f"{Colors.HEADER}{Colors.BOLD}======================================================={Colors.ENDC}\n")

    while True:
        # Get user input
        try:
            user_text = input(f"{Colors.OKGREEN}{Colors.BOLD}You:{Colors.ENDC} ")
        except (KeyboardInterrupt, EOFError):
            print(f"\n{Colors.WARNING}[Connection Terminated. The matrix slumbers.]{Colors.ENDC}")
            break

        if user_text.lower() in ['exit', 'quit']:
            print(f"{Colors.WARNING}[Connection Terminated. The matrix slumbers.]{Colors.ENDC}")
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

        spinner_chars = ['⠋', '⠙', '⠹', '⠸', '⠼', '⠴', '⠦', '⠧', '⠇', '⠏']
        spinner_idx = 0
        
        # Poll up to 45 times (total 4.5 seconds maximum)
        for _ in range(45):
            sys.stdout.write(f"\r\033[K{Colors.OKCYAN}{spinner_chars[spinner_idx]} [Matrix absorbing data...]{Colors.ENDC}")
            sys.stdout.flush()
            spinner_idx = (spinner_idx + 1) % len(spinner_chars)

            try:
                resp = requests.get(f"{SERVER_URL}/grammar")
                if resp.status_code == 200:
                    data = resp.json()
                    if data and data.get("grammar"):
                        sys.stdout.write(f"\r\033[K")
                        sys.stdout.flush()
                        grammar_text = data["grammar"]
                        print(f"{Colors.WARNING}{Colors.BOLD}[SYMBIOGENESIS DETECTED in the Physics Engine]{Colors.ENDC}\n{Colors.WARNING}{grammar_text}{Colors.ENDC}")

                        # Use the LLM to explain the physics
                        prompt = f"<|system|>\nYou are a thermodynamic AI. You just formed these physical abstractions: {grammar_text}. Explain what semantic connection you just made regarding the user's messages. Keep it brief.<|user|>\n{user_text}<|assistant|>\n"

                        response = chat_pipeline(prompt, max_new_tokens=150, truncation=True)
                        clean_response = response[0]['generated_text'].split("<|assistant|>\n")[-1]

                        print(f"\n{Colors.HEADER}{Colors.BOLD}AI:{Colors.ENDC} ", end="")
                        for char in clean_response:
                            sys.stdout.write(char)
                            sys.stdout.flush()
                            time.sleep(0.015)  # Slight delay for typing effect
                        print("\n")
                        grammar_found = True
                        break
            except requests.exceptions.ConnectionError:
                pass

            try:
                time.sleep(0.1)
            except KeyboardInterrupt:
                print(f"\n{Colors.WARNING}[Polling Terminated. The matrix slumbers.]{Colors.ENDC}")
                return
        
        if not grammar_found:
            sys.stdout.write(f"\r\033[K")
            sys.stdout.flush()
            print(f"{Colors.OKBLUE}[Data absorbed into the heat bath. No new abstractions formed yet.]{Colors.ENDC}\n")

if __name__ == "__main__":
    main()
