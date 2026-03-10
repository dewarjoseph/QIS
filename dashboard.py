import streamlit as st
import os
import re
import subprocess
import requests
import time
from PIL import Image

st.set_page_config(page_title="QIS Dashboard", layout="wide", initial_sidebar_state="expanded")

SERVER_URL = os.getenv("SERVER_URL", "http://127.0.0.1:8000")

# ---------------------------------------------------------
# Helper Functions for Config Tuning
# ---------------------------------------------------------
def read_config():
    config_vals = {
        "DECOHERENCE_FACTOR": 0.1,
        "PLASTICITY_SCALE": 0.5,
        "THERMAL_COOLING": 0.05,
        "CONNECTION_GROWTH": 0.02,
        "CONNECTION_DECAY": 0.005,
        "DT": 0.05
    }
    try:
        with open("config.py", "r") as f:
            content = f.read()
            for key in config_vals.keys():
                match = re.search(rf"^{key}\s*=\s*([0-9.]+)", content, re.MULTILINE)
                if match:
                    config_vals[key] = float(match.group(1))
    except FileNotFoundError:
        pass
    return config_vals

def save_config(new_vals):
    try:
        with open("config.py", "r") as f:
            lines = f.readlines()

        with open("config.py", "w") as f:
            for line in lines:
                matched = False
                for key, val in new_vals.items():
                    if line.startswith(f"{key} =") or line.startswith(f"{key}="):
                        # Keep the comment if it exists
                        parts = line.split("#", 1)
                        comment = f" #{parts[1]}" if len(parts) > 1 else "\n"
                        f.write(f"{key} = {val}{comment}")
                        matched = True
                        break
                if not matched:
                    f.write(line)
        return True
    except Exception as e:
        st.error(f"Failed to save config: {e}")
        return False

# ---------------------------------------------------------
# UI Layout
# ---------------------------------------------------------
st.title("Thermodynamic AI Dashboard")

tab1, tab2, tab3, tab4 = st.tabs(["Control Panel & Telemetry", "Visualizations (Gallery)", "Config Tuning", "AI Inference Chat"])

# --- TAB 1: Control Panel & Telemetry ---
with tab1:
    st.header("System Controls")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Start Auto-Optimizer", use_container_width=True):
            with st.spinner("Starting auto_optimizer.py..."):
                subprocess.Popen(["python3", "auto_optimizer.py"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            st.success("Auto-Optimizer triggered in the background!")

    with col2:
        if st.button("Start Train Server", use_container_width=True):
            with st.spinner("Starting train_server.py..."):
                subprocess.Popen(["python3", "train_server.py"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            st.success("Train Server started in the background!")

    st.divider()

    st.header("Telemetry & Benchmarks")
    col_b1, col_b2 = st.columns(2)

    with col_b1:
        st.subheader("Baseline Benchmark")
        try:
            with open("baseline_benchmark.txt", "r") as f:
                st.code(f.read(), language="text")
        except FileNotFoundError:
            st.info("baseline_benchmark.txt not found.")

    with col_b2:
        st.subheader("Optimized Benchmark")
        try:
            with open("optimized_benchmark.txt", "r") as f:
                st.code(f.read(), language="text")
        except FileNotFoundError:
            st.info("optimized_benchmark.txt not found.")

# --- TAB 2: Visualizations (Gallery) ---
with tab2:
    st.header("Topology Gallery")

    images_to_show = [
        "server_symbiogenesis_topology.png",
        "symbiogenesis_topology.png",
        "optimization_landscape.png",
        "thermodynamic_efficiency.png",
        "tuning_landscape.png"
    ]

    found_images = [img for img in images_to_show if os.path.exists(img)]

    if not found_images:
        st.info("No visualizations generated yet. Run the engine or optimizers to generate plots.")
    else:
        for img_path in found_images:
            st.subheader(img_path)
            st.image(Image.open(img_path), use_container_width=True)

# --- TAB 3: Config Tuning ---
with tab3:
    st.header("Physics Hyperparameters")

    current_config = read_config()

    with st.form("config_tuning_form"):
        st.markdown("Adjust the engine parameters below. These will overwrite `config.py`.")

        new_dec = st.slider("Decoherence Factor", min_value=0.0, max_value=1.0, value=current_config.get("DECOHERENCE_FACTOR", 0.1), step=0.01)
        new_plast = st.slider("Plasticity Scale", min_value=0.0, max_value=1.0, value=current_config.get("PLASTICITY_SCALE", 0.5), step=0.01)
        new_thermal = st.slider("Thermal Cooling", min_value=0.0, max_value=1.0, value=current_config.get("THERMAL_COOLING", 0.05), step=0.01)
        new_growth = st.slider("Connection Growth", min_value=0.0, max_value=1.0, value=current_config.get("CONNECTION_GROWTH", 0.02), step=0.001)
        new_decay = st.slider("Connection Decay", min_value=0.0, max_value=1.0, value=current_config.get("CONNECTION_DECAY", 0.005), step=0.001)

        submitted = st.form_submit_button("Save Config")
        if submitted:
            updated_vals = {
                "DECOHERENCE_FACTOR": new_dec,
                "PLASTICITY_SCALE": new_plast,
                "THERMAL_COOLING": new_thermal,
                "CONNECTION_GROWTH": new_growth,
                "CONNECTION_DECAY": new_decay
            }
            if save_config(updated_vals):
                st.success("Config saved successfully! New server runs will use these parameters.")

# --- TAB 4: AI Inference Chat ---
with tab4:
    st.header("Matrix Interface")

    # Initialize chat history
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = []

    # Lazy load embedder for the chat to save memory if not used
    @st.cache_resource
    def get_embedder():
        from sentence_transformers import SentenceTransformer
        return SentenceTransformer('all-MiniLM-L6-v2')

    # Display chat history
    for message in st.session_state.chat_messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])

    if prompt := st.chat_input("Inject data into the thermodynamic engine..."):
        # Display user message
        with st.chat_message("user"):
            st.markdown(prompt)
        st.session_state.chat_messages.append({"role": "user", "content": prompt})

        embedder = get_embedder()
        embedding = embedder.encode(prompt).tolist()

        try:
            requests.post(f"{SERVER_URL}/inject", json={"embedding": embedding})
        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to train_server. Please start the Train Server from the Control Panel.")
            st.stop()

        with st.spinner("Matrix absorbing data..."):
            grammar_found = False
            grammar_text = ""
            for _ in range(45):
                try:
                    resp = requests.get(f"{SERVER_URL}/grammar")
                    if resp.status_code == 200:
                        data = resp.json()
                        if data and data.get("grammar"):
                            grammar_text = data["grammar"]
                            grammar_found = True
                            break
                except requests.exceptions.ConnectionError:
                    pass
                time.sleep(0.1)

        with st.chat_message("assistant"):
            if grammar_found:
                st.warning(f"**SYMBIOGENESIS DETECTED:**\n\n{grammar_text}")
                msg = f"**Symbiogenesis:**\n{grammar_text}\n\nThe system has reached thermodynamic equilibrium and formed new macroscopic structures based on your input."
                st.session_state.chat_messages.append({"role": "assistant", "content": msg})
            else:
                msg = "Data absorbed into the heat bath. No new abstractions formed yet."
                st.markdown(msg)
                st.session_state.chat_messages.append({"role": "assistant", "content": msg})