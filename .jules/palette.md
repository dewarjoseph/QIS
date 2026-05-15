## 2026-05-15 - Streamlit Tab Micro-UX
**Learning:** Verbose text labels on Streamlit `st.tabs` components cause overflow issues on mobile screens and create cognitive overload. Users perceive large text tabs as clunky, and they lack visual hierarchy.
**Action:** Always use short, emoji-prefixed labels for `st.tabs` (e.g., `['🎛️ Controls', '📊 Gallery']`). This micro-UX improvement prevents tab overflow, creates a scannable visual hierarchy, and makes the interface feel more polished and modern.
