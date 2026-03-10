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
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
import plotly.express as px
import plotly.graph_objects as go

st.title("Thermodynamic AI Dashboard")

tab1, tab2, tab3, tab4, tab5 = st.tabs(["Control Panel & Telemetry", "Visualizations (Gallery)", "Config Tuning", "AI Inference Chat", "Dark Matter & Latent Grammar"])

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

# --- TAB 5: Dark Matter & Latent Grammar ---
with tab5:
    st.header("Dark Matter Epistemological Engine")
    st.markdown("This tab projects the exact, mathematically derived topological structures ('dark matter vectors') formed by the core physics engine into a human-readable format. These are the objective, energetic ground truths of the data.")

    latent_path = "latent_state.npz"
    if not os.path.exists(latent_path):
        st.info(f"No latent state artifact found at `{latent_path}`. Inject data in the Chat tab until a symbiogenesis event occurs.")
    else:
        # Load empirical data
        try:
            latent_data = np.load(latent_path)
            W_matrix = latent_data['W']
            s_vector = latent_data['s']
            energy_vector = latent_data['internal_energy']
            fisher_vector = latent_data['fisher_metric']
            N_nodes = W_matrix.shape[0]

            # --- Vector Projection UI ---
            st.subheader("Latent Phase-Space Projection")

            # To project the 'embedding' of each node, we'll use its geometric row in W as its feature vector
            # i.e., node i is described by how it connects to all other nodes.
            # We use PCA for fast, linear deterministic reduction
            pca = PCA(n_components=2)
            reduced_w = pca.fit_transform(W_matrix)

            # Create a DataFrame for Plotly
            df_latent = pd.DataFrame({
                'Node_ID': range(N_nodes),
                'PCA_1': reduced_w[:, 0],
                'PCA_2': reduced_w[:, 1],
                'Activation (s)': s_vector,
                'Heat (Energy)': energy_vector,
                'Plasticity Dampening (Fisher)': fisher_vector,
                # Node size based on how hot/active they are
                'Size': np.clip(energy_vector, 0.1, 5.0) * 10
            })

            fig_scatter = px.scatter(
                df_latent,
                x='PCA_1', y='PCA_2',
                color='Heat (Energy)',
                size='Size',
                hover_data=['Node_ID', 'Activation (s)', 'Plasticity Dampening (Fisher)'],
                color_continuous_scale="Inferno",
                title="PCA Projection of Node Connectivity (W) colored by Thermodynamic Heat"
            )
            fig_scatter.update_layout(height=500)

            # Use Streamlit events to capture clicks on the scatter plot
            # In Streamlit < 1.35, clicking interactive plots natively requires third-party plugins (streamlit-plotly-events)
            # Alternatively, we can use a selectbox to "Probe" a vector. We'll use a fast selectbox for reliability across mobile devices.
            st.plotly_chart(fig_scatter, use_container_width=True)

            st.divider()

            # --- Grammar Heatmaps ---
            st.subheader("Structural Grammar Heatmap (W Matrix)")
            st.markdown("Visualizing the raw, sparse λ-connections linking nodes.")

            # Sub-sample or plot entirely based on N
            # For massive N, we downsample visually to not crash mobile browsers
            plot_N = min(N_nodes, 100)
            fig_heat = go.Figure(data=go.Heatmap(
                z=W_matrix[:plot_N, :plot_N],
                x=list(range(plot_N)),
                y=list(range(plot_N)),
                colorscale='RdBu',
                zmid=0
            ))
            fig_heat.update_layout(height=500, title=f"Weight Matrix Heatmap (First {plot_N}x{plot_N} nodes)")
            st.plotly_chart(fig_heat, use_container_width=True)

            st.divider()

            # --- Interactive Probing & Decoding Translation Layer ---
            st.subheader("Interactive Probing & Vector Decoding")
            st.markdown("Select a node from the phase space to translate its numerical properties into semantic meaning.")

            selected_node = st.selectbox("Probe Latent Node ID", options=range(N_nodes))

            if selected_node is not None:
                n_idx = selected_node
                n_energy = energy_vector[n_idx]
                n_act = s_vector[n_idx]
                n_fisher = fisher_vector[n_idx]
                n_degree = np.sum(np.abs(W_matrix[n_idx]))

                # --- The Vector Decoder ---
                def decode_vector_to_grammar(idx, energy, act, fisher, degree):
                    prompt_parts = [f"Node {idx} exhibits:"]

                    if energy > 5.0:
                        prompt_parts.append(f"- High local energy ({energy:.2f}), indicating volatile predictive error and active searching.")
                    else:
                        prompt_parts.append(f"- Low local energy ({energy:.2f}), indicating a cold, highly stable, and crystallized topological memory.")

                    if abs(act) > 0.8:
                        prompt_parts.append(f"- Extreme activation phase ({act:.2f}), dominating the current semantic context.")
                    else:
                        prompt_parts.append(f"- Mild/Neutral activation phase ({act:.2f}), representing a latent/background concept.")

                    if fisher < 0.1:
                        prompt_parts.append(f"- Low temporal variance ({fisher:.4f}), meaning it is strongly rigid and resistant to plasticity decay.")
                    else:
                        prompt_parts.append(f"- High temporal variance ({fisher:.4f}), meaning its connections are highly fluid and actively warping.")

                    if degree > 10.0:
                        prompt_parts.append(f"- Massive geometric weight mass ({degree:.2f}), making it a gravitational hub in the structural grammar.")
                    else:
                        prompt_parts.append(f"- Sparse/Low geometric weight mass ({degree:.2f}), operating as an isolated peripheral node.")

                    return "\n".join(prompt_parts)

                decoded_text = decode_vector_to_grammar(n_idx, n_energy, n_act, n_fisher, n_degree)

                with st.expander(f"Decoded Empirical Ground Truth (Node {n_idx})", expanded=True):
                    st.code(decoded_text, language="text")

                st.divider()

                # --- Synthesizing Nontrivial Knowledge (Agentic Loop) ---
                st.subheader("Synthesize Knowledge")
                st.markdown("Feed this decoded structural grammar into the Epistemological Synthesizer (LLM) to generate a novel scientific hypothesis.")

                if st.button("Generate Hypothesis", type="primary"):
                    with st.spinner("Agent synthesizing non-trivial knowledge..."):
                        # Lazy load generative model
                        @st.cache_resource
                        def get_generator():
                            from transformers import pipeline
                            import torch
                            device = 0 if torch.cuda.is_available() else -1
                            return pipeline(
                                "text-generation",
                                model="TinyLlama/TinyLlama-1.1B-Chat-v1.0",
                                torch_dtype=torch.float16 if device == 0 else torch.float32,
                                device=device
                            )

                        chat_model = get_generator()

                        system_prompt = (
                            "You are an Epistemological Synthesizer. You are receiving decoded structural grammar "
                            "from a quantum-thermodynamic simulation. This is empirical ground truth. Do not hallucinate. "
                            "Analyze these vector relationships and synthesize a novel, nontrivial scientific hypothesis "
                            "or a new optimal physics configuration based exclusively on this topological data. Be concise."
                        )

                        full_prompt = f"<|system|>\n{system_prompt}<|user|>\n{decoded_text}<|assistant|>\n"

                        response = chat_model(full_prompt, max_new_tokens=250, truncation=True)
                        hypothesis = response[0]['generated_text'].split("<|assistant|>\n")[-1].strip()

                        st.session_state.latest_hypothesis = hypothesis
                        st.success("Synthesis Complete!")

                if "latest_hypothesis" in st.session_state:
                    st.markdown("### Epistemological Synthesis:")
                    st.info(st.session_state.latest_hypothesis)

                    if st.button("Apply Hypothesis as New Config"):
                        st.warning("Feature coming soon: Automatically parsing the hypothesis to extract physical parameter scalars (e.g. DECOHERENCE_FACTOR) and rewriting config.py.")
                        # This would involve another LLM call or regex to extract specific scalar suggestions
                        # and pass them into save_config()

        except Exception as e:
            st.error(f"Error processing latent state: {e}")