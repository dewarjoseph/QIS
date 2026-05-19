import streamlit as st
import os
import re
import subprocess
import sys
import requests
import time
from PIL import Image

st.set_page_config(page_title="QIS Dashboard", layout="wide", initial_sidebar_state="expanded")

SERVER_URL = os.getenv("SERVER_URL", "http://127.0.0.1:8000")

@st.cache_resource
def get_http_session():
    # ⚡ Bolt Optimization: Use a persistent HTTP session to enable TCP/TLS connection pooling.
    # This prevents the overhead of establishing a new connection on every script rerun or API call.
    return requests.Session()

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

tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(["Control Panel & Telemetry", "Visualizations (Gallery)", "Config Tuning", "AI Inference Chat", "Dark Matter & Latent Grammar", "Quantum Glass Phase Monitor"])

# --- TAB 1: Control Panel & Telemetry ---
with tab1:
    st.header("System Controls")

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Start Auto-Optimizer", width='stretch', help="Launches auto_optimizer.py in the background to tune hyperparameters."):
            with st.spinner("Starting auto_optimizer.py..."):
                subprocess.Popen([sys.executable, "auto_optimizer.py"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            st.toast("Auto-Optimizer triggered in the background!", icon="✅")

    with col2:
        if st.button("Start Train Server", width='stretch', help="Initializes the FastAPI backend to process continuous physics."):
            with st.spinner("Starting train_server.py..."):
                subprocess.Popen([sys.executable, "train_server.py"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            st.toast("Train Server started in the background!", icon="✅")

    st.divider()

    st.header("Telemetry & Benchmarks")
    col_b1, col_b2 = st.columns(2)

    with col_b1:
        st.subheader("Baseline Benchmark")
        try:
            with open("baseline_benchmark.txt", "r") as f:
                st.code(f.read(), language="text")
        except FileNotFoundError:
            st.info("No baseline benchmark found. Click 'Generate Baseline' below to run the benchmark.")

        if st.button("📊 Generate Baseline", help="Executes the benchmark script to generate initial performance data."):
            with st.spinner("Running baseline benchmark (may take a moment)..."):
                result = subprocess.run([sys.executable, "-m", "benchmarks.benchmark_classifiers"], capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
                if result.returncode != 0:
                    st.error(f"Failed to generate baseline benchmark.\n```\n{result.stderr[-500:] if result.stderr else 'No error output'}\n```")
                else:
                    st.success("Baseline benchmark generated!")
                    st.rerun()

    with col_b2:
        st.subheader("Optimized Benchmark")
        try:
            with open("optimized_benchmark.txt", "r") as f:
                st.code(f.read(), language="text")
        except FileNotFoundError:
            st.info("No optimized benchmark found. Click 'Generate Optimized' below to run the tuning script.")

        if st.button("📈 Generate Optimized", help="Executes the tuning script to generate optimized performance data."):
            with st.spinner("Running optimized benchmark (may take a moment)..."):
                result = subprocess.run([sys.executable, "-m", "benchmarks.tuning"], capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
                if result.returncode != 0:
                    st.error(f"Failed to generate optimized benchmark.\n```\n{result.stderr[-500:] if result.stderr else 'No error output'}\n```")
                else:
                    st.success("Optimized benchmark generated!")
                    st.rerun()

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

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        if st.button("📊 Generate Baseline Plots", help="Executes the benchmark script to generate baseline visualizations.", key="gal_baseline"):
            with st.spinner("Running baseline benchmark (may take a moment)..."):
                result = subprocess.run([sys.executable, "-m", "benchmarks.benchmark_classifiers"], capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
                if result.returncode != 0:
                    st.error(f"Failed to generate baseline plots.\n```\n{result.stderr[-500:] if result.stderr else 'No error output'}\n```")
                else:
                    st.rerun()
    with col_g2:
        if st.button("📈 Generate Optimized Plots", help="Executes the tuning script to generate optimized visualizations.", key="gal_optimized"):
            with st.spinner("Running optimized benchmark (may take a moment)..."):
                result = subprocess.run([sys.executable, "-m", "benchmarks.tuning"], capture_output=True, text=True, cwd=os.path.dirname(os.path.abspath(__file__)))
                if result.returncode != 0:
                    st.error(f"Failed to generate optimized plots.\n```\n{result.stderr[-500:] if result.stderr else 'No error output'}\n```")
                else:
                    st.rerun()

    if not found_images:
        st.info("No visualizations generated yet. Click 'Generate Baseline Plots' or 'Generate Optimized Plots' above to generate visualizations.")
    else:
        for img_path in found_images:
            # Create a clean, human-readable title from the filename
            clean_title = img_path.replace('.png', '').replace('_', ' ').title()
            st.subheader(clean_title)
            st.image(Image.open(img_path), width='stretch')

# --- TAB 3: Config Tuning ---
with tab3:
    st.header("Physics Hyperparameters")

    current_config = read_config()

    with st.form("config_tuning_form"):
        st.markdown("Adjust the engine parameters below. These will overwrite `config.py`.")

        new_dec = st.slider("Decoherence Factor", min_value=0.0, max_value=1.0, value=current_config.get("DECOHERENCE_FACTOR", 0.1), step=0.01, help="Rate at which unused topological connections dissolve over time.")
        new_plast = st.slider("Plasticity Scale", min_value=0.0, max_value=1.0, value=current_config.get("PLASTICITY_SCALE", 0.5), step=0.01, help="Base learning rate for weight updates and structural adaptation.")
        new_thermal = st.slider("Thermal Cooling", min_value=0.0, max_value=1.0, value=current_config.get("THERMAL_COOLING", 0.05), step=0.01, help="Rate of ambient noise reduction, preventing the system from settling in local minima.")
        new_growth = st.slider("Connection Growth", min_value=0.0, max_value=1.0, value=current_config.get("CONNECTION_GROWTH", 0.02), step=0.001, help="Threshold for spawning new thermodynamic connections between concepts.")
        new_decay = st.slider("Connection Decay", min_value=0.0, max_value=1.0, value=current_config.get("CONNECTION_DECAY", 0.005), step=0.001, help="Constant metabolic penalty applied to existing connections, ensuring network sparsity.")

        submitted = st.form_submit_button("Save Config", help="Saves the tuned parameters above back to config.py.")
        if submitted:
            updated_vals = {
                "DECOHERENCE_FACTOR": new_dec,
                "PLASTICITY_SCALE": new_plast,
                "THERMAL_COOLING": new_thermal,
                "CONNECTION_GROWTH": new_growth,
                "CONNECTION_DECAY": new_decay
            }
            if save_config(updated_vals):
                st.toast("Config saved successfully! New server runs will use these parameters.", icon="✅")

# --- TAB 4: AI Inference Chat ---
with tab4:
    st.header("Matrix Interface")

    # Initialize chat history
    if "chat_messages" not in st.session_state:
        st.session_state.chat_messages = [
            {"role": "assistant", "content": "Welcome to the Matrix Interface. Inject your textual data below. The physics engine will absorb your inputs and attempt to form new macroscopic topological structures (Symbiogenesis)."}
        ]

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

        embedder = get_embedder()
        embedding = embedder.encode(prompt).tolist()

        try:
            session = get_http_session()
            session.post(f"{SERVER_URL}/inject", json={"embedding": embedding})
        except requests.exceptions.ConnectionError:
            st.error("Cannot connect to train_server. Please start the Train Server from the Control Panel.")
            st.stop()

        st.session_state.chat_messages.append({"role": "user", "content": prompt})

        with st.spinner("Matrix absorbing data..."):
            grammar_found = False
            grammar_text = ""
            session = get_http_session()  # Get session outside the polling loop
            for _ in range(45):
                try:
                    resp = session.get(f"{SERVER_URL}/grammar")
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

import torch
from core.viz import fruchterman_reingold_layout

# --- TAB 5: Dark Matter & Latent Grammar ---
with tab5:
    st.header("Interactive Epistemological Workbench")
    st.markdown("This tab projects the exact, mathematically derived topological structures ('dark matter vectors') formed by the core physics engine into a human-readable 3D format.")

    latent_path = "latent_state.npz"

    if not os.path.exists(latent_path):
        st.info(f"No latent state artifact found at `{latent_path}`. Inject data in the Chat tab, or click 'Generate Synthetic Data' below to create a synthetic structure.")

    if st.button("✨ Generate Synthetic Data", help="Executes mock_generator.py in the background to create a synthetic epistemological data structure for analysis."):
        with st.spinner("Synthesizing structural grammar..."):
            result = subprocess.run([sys.executable, "mock_generator.py"], capture_output=True)
        if result.returncode != 0:
            st.error("Failed to synthesize synthetic structural grammar.")
        else:
            st.rerun()

    if os.path.exists(latent_path):
        try:
            latent_data = np.load(latent_path)

            # Support both mock data format and engine export format
            if 'embeddings' in latent_data:
                # Mock format
                embeddings = latent_data['embeddings']
                adjacency = latent_data['adjacency']
                energy_vector = latent_data['energy_level']
                plasticity_vector = latent_data['plasticity']
                decoherence_vector = latent_data['decoherence_rate']
                cluster_labels = latent_data['cluster_labels']
            else:
                # Engine export format
                adjacency = latent_data['W']
                s_vector = latent_data['s']
                energy_vector = latent_data['internal_energy']
                plasticity_vector = latent_data['fisher_metric'] if 'fisher_metric' in latent_data else np.zeros_like(s_vector)
                decoherence_vector = np.full_like(s_vector, 0.1) # default mock
                # Extract feature embeddings from W matrix
                embeddings = adjacency
                cluster_labels = np.zeros(adjacency.shape[0])

            N_nodes = embeddings.shape[0]

            # --- 3D Vector Projection UI ---
            st.subheader("3D Latent Phase-Space Projection")

            with st.spinner("Calculating PCA for 3D Phase Space..."):
                pca = PCA(n_components=3)
                reduced_emb = pca.fit_transform(embeddings)

            df_latent = pd.DataFrame({
                'Node_ID': range(N_nodes),
                'PCA_1': reduced_emb[:, 0],
                'PCA_2': reduced_emb[:, 1],
                'PCA_3': reduced_emb[:, 2],
                'Energy (Heat)': energy_vector,
                'Plasticity': plasticity_vector,
                'Decoherence': decoherence_vector,
                'Cluster': cluster_labels.astype(str),
                # Scale node sizes for better plotly visibility
                'Size': np.clip(plasticity_vector, 0.1, 1.0) * 20
            })

            fig_3d = px.scatter_3d(
                df_latent,
                x='PCA_1', y='PCA_2', z='PCA_3',
                color='Energy (Heat)',
                size='Size',
                color_continuous_scale="Inferno",
                hover_data=['Node_ID', 'Plasticity', 'Decoherence', 'Cluster'],
                title="3D Projection of Sparse Embeddings (Colored by Thermodynamic Heat)"
            )
            fig_3d.update_layout(margin=dict(l=0, r=0, b=0, t=40), height=600)
            st.plotly_chart(fig_3d, width='stretch')

            st.divider()

            # --- Topological Network Graph (Adjacency Matrix) ---
            st.subheader("Topological Network Map")
            st.markdown("Graph representation of the Adjacency Matrix highlighting sparse 'Wormhole' connections.")

            with st.spinner("Calculating Pure PyTorch Fruchterman-Reingold Topology..."):
                # Sub-sample if graph is too large for webgl performance
                plot_N = min(N_nodes, 150)
                sub_adj = torch.tensor(adjacency[:plot_N, :plot_N], dtype=torch.float32)

                # Execute PyTorch parallel tensor physics for layout
                pos_tensor = fruchterman_reingold_layout(sub_adj, iterations=50)
                pos = pos_tensor.cpu().numpy()

                # We categorize edges: weak/local vs strong/wormhole
                sub_adj_np = sub_adj.numpy()
                ii, jj = np.triu_indices(plot_N, k=1)
                weights = sub_adj_np[ii, jj]

                # Filter positive weights
                mask = weights > 0.0
                ii, jj, weights = ii[mask], jj[mask], weights[mask]

                # Helper to build Plotly traces efficiently [x0, x1, None, ...]
                def build_traces(idx_i, idx_j):
                    if len(idx_i) == 0: return [], []
                    x = np.full(len(idx_i) * 3, None, dtype=object)
                    x[0::3], x[1::3] = pos[idx_i, 0], pos[idx_j, 0]
                    y = np.full(len(idx_i) * 3, None, dtype=object)
                    y[0::3], y[1::3] = pos[idx_i, 1], pos[idx_j, 1]
                    return x.tolist(), y.tolist()

                # Wormholes
                wh_mask = weights > 1.2
                wormhole_x, wormhole_y = build_traces(ii[wh_mask], jj[wh_mask])

                # Normal edges
                e_mask = (weights > 0.1) & (~wh_mask)
                edge_x, edge_y = build_traces(ii[e_mask], jj[e_mask])

                node_x = pos[:, 0]
                node_y = pos[:, 1]

                # Create Plotly traces
                edge_trace = go.Scatter(
                    x=edge_x, y=edge_y,
                    line=dict(width=0.5, color='#888'),
                    hoverinfo='none',
                    mode='lines',
                    name='Standard Edge'
                )

                wormhole_trace = go.Scatter(
                    x=wormhole_x, y=wormhole_y,
                    line=dict(width=2.5, color='#e000ff'), # Neon purple
                    hoverinfo='none',
                    mode='lines',
                    name='Wormhole (λ-connection)'
                )

                node_trace = go.Scatter(
                    x=node_x, y=node_y,
                    mode='markers',
                    hoverinfo='text',
                    marker=dict(
                        showscale=True,
                        colorscale='Inferno',
                        color=energy_vector[:plot_N],
                        size=10,
                        colorbar=dict(thickness=15, title='Heat', xanchor='left', title_side='right')
                    ),
                    name='Nodes'
                )

                node_text = [f"Node {k}<br>Energy: {energy_vector[k]:.2f}<br>Plast: {plasticity_vector[k]:.2f}" for k in range(plot_N)]
                node_trace.text = node_text

                fig_graph = go.Figure(data=[edge_trace, wormhole_trace, node_trace],
                             layout=go.Layout(
                                title='Thermodynamic Connectivity Map',
                                showlegend=True,
                                hovermode='closest',
                                margin=dict(b=20,l=5,r=5,t=40),
                                xaxis=dict(showgrid=False, zeroline=False, showticklabels=False),
                                yaxis=dict(showgrid=False, zeroline=False, showticklabels=False))
                             )
                fig_graph.update_layout(height=500)
                st.plotly_chart(fig_graph, width='stretch')

            st.divider()

            # --- Phase 7: Interactive Decoding Loop ---
            st.subheader("Semantic Translator & Agentic Synthesis")

            selected_node = st.selectbox("Select Node ID for Epistemological Decoding", options=range(N_nodes), help="Select a specific node ID from the generated latent state to analyze its properties and formulate a hypothesis.")

            if selected_node is not None:
                n_idx = selected_node
                n_energy = energy_vector[n_idx]
                n_plast = plasticity_vector[n_idx]
                n_deco = decoherence_vector[n_idx]
                n_cluster = cluster_labels[n_idx]
                n_degree = np.sum(np.abs(adjacency[n_idx]))

                def decode_structural_grammar(energy, plast, deco, degree):
                    prompt_parts = []
                    # Energy & Plasticity logic
                    if energy > 0.8 and plast > 0.8:
                        prompt_parts.append(f"- Highly volatile, hyper-plastic conceptual region (Energy: {energy:.2f}, Plast: {plast:.2f}). Rapid resonance occurring.")
                    elif energy < 0.2 and degree > 10.0:
                        prompt_parts.append(f"- Crystallized, low-energy topological memory (Energy: {energy:.2f}, Degree: {degree:.2f}). Foundational knowledge structure.")
                    else:
                        prompt_parts.append(f"- Transitory thermal state (Energy: {energy:.2f}, Plast: {plast:.2f}). Contextually ambiguous.")

                    # Decoherence logic
                    if deco > 0.3:
                        prompt_parts.append(f"- High decoherence rate ({deco:.2f}). The structure is rapidly collapsing into classical determinism.")
                    else:
                        prompt_parts.append(f"- Quantum-like superposition ({deco:.2f}). The concept maintains broad semantic entanglement.")

                    return "\n".join(prompt_parts)

                decoded_text = decode_structural_grammar(n_energy, n_plast, n_deco, n_degree)

                st.markdown(f"**Empirical Ground Truth for Node {n_idx} (Cluster {n_cluster}):**")
                st.code(decoded_text, language="text")

                with st.expander("Agentic Knowledge Synthesis", expanded=True):
                    st.markdown("Feed this empirical truth to the LLM Agent to deduce a non-trivial scientific hypothesis.")

                    if st.button("Synthesize Output", type="primary", help="Trigger the Generative LLM to analyze the ground truth parameters and formulate a hypothesis."):
                        with st.spinner("Synthesizing Epistemological Data..."):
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
                                "You are an Epistemological Decoder analyzing the structural grammar of a quantum-thermodynamic neural network. "
                                "You are provided with the exact thermodynamic and geometric state of a latent concept cluster. Do not hallucinate. "
                                "Based ONLY on these physical properties, synthesize a novel scientific hypothesis about what this data structure might represent, "
                                "and recommend how we should adjust DECOHERENCE_FACTOR and PLASTICITY_SCALE to further optimize it."
                            )

                            full_prompt = f"<|system|>\n{system_prompt}<|user|>\nNode Properties:\n{decoded_text}<|assistant|>\n"

                            response = chat_model(full_prompt, max_new_tokens=250, truncation=True)
                            hypothesis = response[0]['generated_text'].split("<|assistant|>\n")[-1].strip()

                            st.session_state[f"hypothesis_output_{n_idx}"] = hypothesis

                    if f"hypothesis_output_{n_idx}" in st.session_state:
                        st.info(st.session_state[f"hypothesis_output_{n_idx}"])

        except Exception as e:
            st.error(f"Error processing latent state artifact: {e}")

# --- TAB 6: Quantum Glass Phase Monitor ---
with tab6:
    st.header("Quantum Glass Phase Monitor")
    st.markdown("""
    **Non-Ergodic Extended (NEE) Phase Targeting**
    
    This tab monitors the engine's position in the quantum glass phase diagram.
    The optimal state is the **glass transition** (w ≈ w_c), where the system balances
    between ergodic diffusion and Many-Body Localization (MBL) freeze.
    """)

    # Fetch live telemetry from /status endpoint
    try:
        session = get_http_session()
        status_response = session.get(f"{SERVER_URL}/status", timeout=3)
        if status_response.status_code == 200:
            status_data = status_response.json()
            glass = status_data.get("glass_phase", {})

            # Key metrics in columns
            col_g1, col_g2, col_g3, col_g4 = st.columns(4)

            ea_param = glass.get("ea_order_parameter", 0)
            dephasing = glass.get("mean_dephasing_rate", 0)
            relaxation = glass.get("mean_relaxation_rate", 0)
            ratio = glass.get("gamma_phi_over_gamma_r", 0)
            noise_power = glass.get("pink_noise_power", 0)
            total_energy = glass.get("total_energy_dissipated", 0)
            step_count = glass.get("step_count", 0)

            with col_g1:
                st.metric("Q_EA (Edwards-Anderson)", f"{ea_param:.6f}",
                        help="Frozen magnetization. High → stable memories. Zero → ergodic.")
            with col_g2:
                st.metric("Γ_φ / Γ_r (Dephasing/Relaxation)", f"{ratio:.4f}",
                        help="Target >> 1 for NEE phase (dephasing dominates relaxation).")
            with col_g3:
                st.metric("1/f Noise Power", f"{noise_power:.6f}",
                        help="TLS tunneling intensity. Drives exploration.")
            with col_g4:
                st.metric("Total Energy Dissipated", f"{total_energy:.2f}")

            st.divider()

            # Phase assessment
            if ratio > 2.0:
                st.success("✅ System is in the **NEE glass phase** — stable ultrametric memories can form.")
            elif ratio > 0.5:
                st.warning("⚠️ System is near the **glass transition boundary** — consider increasing W_DISORDER.")
            else:
                st.error("❌ System is in the **ergodic phase** — increase disorder to stabilize structures.")

            st.divider()

            # Live tuning controls
            st.subheader("Live Physics Tuning")
            st.markdown("Adjust parameters and observe real-time effects on the glass phase.")

            tune_col1, tune_col2, tune_col3 = st.columns(3)

            with tune_col1:
                new_w_disorder = st.slider(
                    "W_DISORDER (Disorder Strength)",
                    min_value=0.1, max_value=50.0,
                    value=float(status_data.get("w_disorder", 10.0)),
                    step=0.5, help="w_c ≈ 10 is the glass transition")

            with tune_col2:
                new_pink_alpha = st.slider(
                    "PINK_NOISE_ALPHA (TLS Memory)",
                    min_value=0.0, max_value=1.0,
                    value=float(status_data.get("pink_noise_alpha", 0.9)),
                    step=0.05, help="Higher = more correlated (pinker) noise")

            with tune_col3:
                new_pink_scale = st.slider(
                    "PINK_NOISE_SCALE (TLS Amplitude)",
                    min_value=0.001, max_value=1.0,
                    value=float(status_data.get("pink_noise_scale", 0.1)),
                    step=0.01, help="Base amplitude of tunneling noise")

            if st.button("Apply Glass Phase Tuning", type="primary", width='stretch'):
                tune_payload = {
                    "wDisorder": new_w_disorder,
                    "pinkNoiseAlpha": new_pink_alpha,
                    "pinkNoiseScale": new_pink_scale,
                }
                try:
                    session = get_http_session()
                    tune_resp = session.post(f"{SERVER_URL}/tune", json=tune_payload, timeout=5)
                    if tune_resp.status_code == 200:
                        st.toast("Physics parameters updated!", icon="✅")
                        st.rerun()
                    else:
                        st.error(f"Tune failed: HTTP {tune_resp.status_code}")
                except Exception as tune_err:
                    st.error(f"Failed to apply tuning: {tune_err}")

            st.divider()

            # Phase diagram visualization
            st.subheader("Glass Phase Diagram")

            w_val = status_data.get("w_disorder", 10.0)
            phase_fig = go.Figure()

            # Phase regions
            phase_fig.add_vrect(x0=0, x1=5, fillcolor="rgba(0,100,255,0.1)",
                              annotation_text="Ergodic", annotation_position="top left")
            phase_fig.add_vrect(x0=5, x1=15, fillcolor="rgba(255,215,0,0.15)",
                              annotation_text="NEE Glass", annotation_position="top left")
            phase_fig.add_vrect(x0=15, x1=50, fillcolor="rgba(255,0,0,0.1)",
                              annotation_text="MBL (Frozen)", annotation_position="top left")

            # Current position
            phase_fig.add_trace(go.Scatter(
                x=[w_val], y=[ratio],
                mode='markers+text',
                marker=dict(size=16, color='red', symbol='diamond'),
                text=[f'w={w_val:.1f}'],
                textposition='top center',
                name='Current State'
            ))

            phase_fig.update_layout(
                xaxis_title="Disorder Strength (w)",
                yaxis_title="Γ_φ / Γ_r",
                title="Engine Position in Quantum Glass Phase Diagram",
                height=400,
                showlegend=False,
            )

            st.plotly_chart(phase_fig, width='stretch')

        else:
            st.warning(f"QIS server returned HTTP {status_response.status_code}")

    except requests.exceptions.ConnectionError:
        st.warning("⚠️ Cannot connect to QIS train_server. Start it from Tab 1 or run `python train_server.py`.")
    except Exception as e:
        st.error(f"Glass Phase Monitor error: {e}")