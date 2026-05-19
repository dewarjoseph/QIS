## 2024-05-19 - Persistent HTTP Connection Pooling in Streamlit
**Learning:** Calling `requests.get` or `requests.post` repeatedly inside Streamlit scripts establishes a new TCP/TLS connection on each rerun, which creates significant overhead when polling APIs or interacting frequently with local microservices (like `train_server.py`).
**Action:** Always wrap `requests.Session()` with `@st.cache_resource` and reuse the session object for all HTTP interactions to enable connection pooling, drastically reducing latency for backend calls.
