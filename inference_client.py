import time
import requests
import logging
from sentence_transformers import SentenceTransformer
from transformers import pipeline

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

import os
SERVER_URL = os.getenv("SERVER_URL", "http://localhost:8000")

def main():
    logger.info("Initializing Inference Client (Edge Node)...")

    # Load embedding model
    logger.info("Loading SentenceTransformer model 'all-MiniLM-L6-v2'...")
    embedder = SentenceTransformer('all-MiniLM-L6-v2')

    # Load Generative LLM
    logger.info("Loading Generative LLM 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'...")
    # This pipeline loads a small, lightweight model suitable for edge nodes (CPU is fine)
    generator = pipeline(
        "text-generation",
        model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        device_map="auto" # Will use CPU if no GPU available
    )

    chat_messages = [
        "I need a strong cup of coffee to start the day.",
        "Quantum entanglement implies action at a distance.",
        "I've been staring at this segmentation fault for hours.",
        "Brewing some espresso in the morning is the best feeling.",
        "Schrödinger's cat is a thought experiment about superposition.",
        "A simple print statement usually helps me find the logic error.",
        "A dark roast really wakes me up.",
        "Heisenberg's uncertainty principle limits measurement precision.",
        "My python script keeps throwing a null pointer exception."
    ]

    chat_history = []

    # Stream messages into the thermodynamic engine
    for msg in chat_messages:
        chat_history.append(msg)
        logger.info(f"User: '{msg}'")

        # Encode embedding
        embedding = embedder.encode(msg)
        embedding_list = embedding.tolist()

        # Send to train_server.py
        try:
            res = requests.post(f"{SERVER_URL}/inject", json={"embedding": embedding_list})
            if res.status_code != 202:
                logger.error(f"Failed to inject embedding: {res.text}")
        except Exception as e:
            logger.error(f"Error communicating with server: {e}")
            logger.info("Retrying in 5 seconds...")
            time.sleep(5)
            continue

        # Poll for grammar
        grammar = None
        for _ in range(5):  # Poll up to 5 times (total 10 seconds)
            time.sleep(2)
            try:
                res = requests.get(f"{SERVER_URL}/grammar")
                if res.status_code == 200:
                    data = res.json()
                    if data.get("grammar"):
                        grammar = data["grammar"]
                        break
            except Exception as e:
                logger.error(f"Error polling grammar: {e}")

        # Neuro-Symbolic Hybrid Response
        if grammar:
            logger.info("New Grammar Detected! Processing Neuro-Symbolic Prompt...")

            # Construct Prompt
            history_text = "\n".join([f"- {h}" for h in chat_history])

            prompt = f"""<|system|>
You are the conscious voice of a thermodynamic neural engine. You just processed the user's conversational history and physically formed the following semantic committees:

{grammar}

Reply to the user in natural language, explaining the deep philosophical or semantic connections you just discovered between their thoughts. Keep it concise.
</s>
<|user|>
Here is my conversation history so far:
{history_text}
</s>
<|assistant|>
"""

            # Generate response
            response = generator(
                prompt,
                max_new_tokens=150,
                do_sample=True,
                temperature=0.7,
                top_p=0.9
            )

            generated_text = response[0]["generated_text"]
            # Extract just the assistant's reply
            reply = generated_text.split("<|assistant|>")[-1].strip()

            print("\n=== ENGINE'S CONSCIOUS RESPONSE ===")
            print(reply)
            print("===================================\n")

            # Optionally clear chat history after a symbiogenesis event
            # chat_history = []

if __name__ == "__main__":
    # Ensure server is running before attempting to connect
    main()
