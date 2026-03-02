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

    print("\n=======================================================")
    print("   THERMODYNAMIC AI CHAT TERMINAL INITIALIZED")
    print("   Type your messages. The matrix will absorb them.")
    print("   Type 'exit' or 'quit' to stop.")
    print("=======================================================\n")

    while True:
        # Get user input
        user_text = input("You: ")
        if user_text.lower() in ['exit', 'quit']:
            break
        if not user_text.strip():
            continue

        # Convert to 384-d tensor and send to GPU Server
        embedding = embedding_model.encode(user_text)
        try:
            requests.post(f"{SERVER_URL}/inject", json={"embedding": embedding.tolist()})
        except requests.exceptions.ConnectionError:
            print("[Error: Cannot connect to train_server. Is it running?]")
            continue

        # Poll the server to see if this message triggered a topological collapse
        grammar_found = False
        print("[Matrix absorbing data...]")
        
        for _ in range(3): # Poll 3 times
            time.sleep(1.5)
            resp = requests.get(f"{SERVER_URL}/grammar")
            if resp.status_code == 200:
                data = resp.json()
                if data and data.get("grammar"):
                    grammar_text = data["grammar"]
                    print(f"\n[SYMBIOGENESIS DETECTED in the Physics Engine]\n{grammar_text}")

                    # Use the LLM to explain the physics
                    prompt = f"<|system|>\nYou are a thermodynamic AI. You just formed these physical abstractions: {grammar_text}. Explain what semantic connection you just made regarding the user's messages. Keep it brief.<|user|>\n{user_text}<|assistant|>\n"
                    
                    response = chat_pipeline(prompt, max_new_tokens=150, truncation=True)
                    clean_response = response[0]['generated_text'].split("<|assistant|>\n")[-1]
                    
                    print(f"\nAI: {clean_response}\n")
                    grammar_found = True
                    break
        
        if not grammar_found:
            print("[Data absorbed into the heat bath. No new abstractions formed yet.]\n")

if __name__ == "__main__":
    main()

# import time
# import requests
# import logging
# from sentence_transformers import SentenceTransformer
# from transformers import pipeline

# logging.basicConfig(level=logging.INFO)
# logger = logging.getLogger(__name__)

# import os
# SERVER_URL = os.getenv("SERVER_URL", "http://localhost:8000")

# def main():
#     logger.info("Initializing Inference Client (Edge Node)...")

#     # Load embedding model
#     logger.info("Loading SentenceTransformer model 'all-MiniLM-L6-v2'...")
#     embedder = SentenceTransformer('all-MiniLM-L6-v2')

#     # Load Generative LLM
#     logger.info("Loading Generative LLM 'TinyLlama/TinyLlama-1.1B-Chat-v1.0'...")
#     # This pipeline loads a small, lightweight model suitable for edge nodes (CPU is fine)
#     generator = pipeline(
#         "text-generation",
#         model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
#         device_map="auto" # Will use CPU if no GPU available
#     )

#     chat_messages = [
#         "I need a strong cup of coffee to start the day.",
#         "Quantum entanglement implies action at a distance.",
#         "I've been staring at this segmentation fault for hours.",
#         "Brewing some espresso in the morning is the best feeling.",
#         "Schrödinger's cat is a thought experiment about superposition.",
#         "A simple print statement usually helps me find the logic error.",
#         "A dark roast really wakes me up.",
#         "Heisenberg's uncertainty principle limits measurement precision.",
#         "My python script keeps throwing a null pointer exception."
#     ]

#     chat_history = []

#     # Stream messages into the thermodynamic engine
#     for msg in chat_messages:
#         chat_history.append(msg)
#         logger.info(f"User: '{msg}'")

#         # Encode embedding
#         embedding = embedder.encode(msg)
#         embedding_list = embedding.tolist()

#         # Send to train_server.py
#         try:
#             res = requests.post(f"{SERVER_URL}/inject", json={"embedding": embedding_list})
#             if res.status_code != 202:
#                 logger.error(f"Failed to inject embedding: {res.text}")
#         except Exception as e:
#             logger.error(f"Error communicating with server: {e}")
#             logger.info("Retrying in 5 seconds...")
#             time.sleep(5)
#             continue

#         # Poll for grammar
#         grammar = None
#         for _ in range(5):  # Poll up to 5 times (total 10 seconds)
#             time.sleep(2)
#             try:
#                 res = requests.get(f"{SERVER_URL}/grammar")
#                 if res.status_code == 200:
#                     data = res.json()
#                     if data.get("grammar"):
#                         grammar = data["grammar"]
#                         break
#             except Exception as e:
#                 logger.error(f"Error polling grammar: {e}")

#         # Neuro-Symbolic Hybrid Response
#         if grammar:
#             logger.info("New Grammar Detected! Processing Neuro-Symbolic Prompt...")

#             # Construct Prompt
#             history_text = "\n".join([f"- {h}" for h in chat_history])

#             prompt = f"""<|system|>
# You are the conscious voice of a thermodynamic neural engine. You just processed the user's conversational history and physically formed the following semantic committees:

# {grammar}

# Reply to the user in natural language, explaining the deep philosophical or semantic connections you just discovered between their thoughts. Keep it concise.
# </s>
# <|user|>
# Here is my conversation history so far:
# {history_text}
# </s>
# <|assistant|>
# """

#             # Generate response
#             response = generator(
#                 prompt,
#                 max_new_tokens=150,
#                 do_sample=True,
#                 temperature=0.7,
#                 top_p=0.9
#             )

#             generated_text = response[0]["generated_text"]
#             # Extract just the assistant's reply
#             reply = generated_text.split("<|assistant|>")[-1].strip()

#             print("\n=== ENGINE'S CONSCIOUS RESPONSE ===")
#             print(reply)
#             print("===================================\n")

#             # Optionally clear chat history after a symbiogenesis event
#             # chat_history = []

# if __name__ == "__main__":
#     # Ensure server is running before attempting to connect
#     main()
