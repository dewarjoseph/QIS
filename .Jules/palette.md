## 2024-05-24 - Streamlit Tab Mobile Scannability
**Learning:** Verbose text labels in `st.tabs` cause tab overflow and horizontal scrolling on mobile devices, which hides core navigation.
**Action:** Always use short, emoji-prefixed labels (e.g., "🎛️ Controls" instead of "Control Panel & Telemetry") for `st.tabs` to improve scannability, visual hierarchy, and mobile responsiveness.
