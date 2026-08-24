## 2024-08-24 - Enhance Empty States UX
**Learning:** Empty states in Streamlit dashboards can feel disjointed when they recommend clicking specific buttons but lack visual cues. Adding icons and bold formatting to the button names directly connects the instruction to the actionable UI elements.
**Action:** Consistently use the `icon` argument in `st.info()` or `st.warning()` for empty states and format button names in bold Markdown (`**'Button Name'**`) to improve visual hierarchy and user guidance.
