## 2025-03-03 - [Semantic ANSI colors for CLI readability and accessibility]
**Learning:** In terminal-based CLI tools, distinguishing between user input, system status, errors, and output text via plain text formatting is insufficient for optimal user experience and accessibility. Standardizing semantic ANSI color escape codes drastically reduces cognitive load by visually organizing information types and drawing attention exactly where it's needed in dense console outputs.
**Action:** Always apply semantic ANSI color escape codes (e.g., distinct colors for inputs, system messages, errors, and responses) to improve visual distinguishability and structure for text-based CLI tools in this codebase.

## 2025-03-03 - [Dynamic loading spinners for blocking operations in CLI]
**Learning:** Static messages like "[Matrix absorbing data...]" during blocking operations (like network polling) can lead to a poor user experience as the user cannot distinguish between active processing and a stalled or hanging application. Using dynamic, animated loading spinners provides continuous visual feedback that the system is active.
**Action:** Replace static waiting messages during blocking operations with dynamic animated loading spinners using `sys.stdout.write` and ANSI clear line escape sequences (`\r\033[K`) to provide continuous visual feedback.
## 2025-03-03 - [Delightful CLI interactions and graceful termination]
**Learning:** Raw Python tracebacks on `Ctrl+C` interrupt the flow of conversational CLI tools and look like errors to users. Furthermore, static text dumps for AI responses feel robotic. Catching `KeyboardInterrupt` provides a polished exit, while using a character-by-character typing animation (`sys.stdout.write` + `time.sleep`) makes the AI interaction feel significantly more organic and engaging.
**Action:** Always wrap blocking user inputs in `try...except (KeyboardInterrupt, EOFError)` blocks for clean exits, and use animated text rendering for AI responses to improve perceived conversational naturalness.

## 2025-03-03 - [Contextual Tooltips for Domain-Specific Terminology]
**Learning:** The dashboard interfaces heavily feature complex, domain-specific terminology (e.g., "Decoherence Factor", "Thermal Cooling"). Without context, this leads to a poor user experience and steep learning curve for non-experts. Streamlit's native `help` tooltips offer an excellent, unobtrusive pattern to explain these parameters directly where they are modified without cluttering the main UI text.
**Action:** Always include the `help=` parameter on Streamlit interactive widgets (like `st.slider`) that configure advanced or technical engine parameters to provide inline, accessible definitions.

## 2025-03-03 - [Contextual Tooltips for Interactive Action Elements]
**Learning:** Adding action buttons without contextual explanations can lead to user hesitation and confusion about what backend processes are triggered, especially in complex, domain-specific AI dashboards.
**Action:** Use Streamlit's native `help=` parameter on action elements like buttons (e.g., `st.button`) and form submits to clarify what happens when they are interacted with.

## 2025-03-03 - [Empty States for Domain-Specific Chat Interfaces]
**Learning:** In highly technical or domain-specific chat interfaces (like the "Thermodynamic AI Matrix"), a completely blank initial chat history causes severe user hesitation, as they lack context on what format or type of data to inject.
**Action:** Always provide a contextual introductory assistant message in domain-specific chat interfaces to establish the expected interaction model, explain the system's purpose, and guide the user's first action.

## 2026-03-17 - [Human-Readable Titles and Actionable Empty States in Dashboards]
**Learning:** Raw filenames (e.g., 'optimization_landscape.png') in UI galleries appear unpolished and technical, which degrades the user experience. Additionally, simple "not found" fallback states provide no guidance on how to fix the issue.
**Action:** Always format raw filenames into clean, title-cased labels (e.g., replacing underscores and extensions) when displaying them in visual galleries. Furthermore, ensure that all empty states (like `st.info` for missing files) provide actionable advice instructing the user on what action to take to generate the missing content.

## 2026-03-18 - [Context-Aware State Management for AI Outputs]
**Learning:** In interactive UI tools that generate text (like AI hypothesis generation) based on a selected context (e.g., a specific node or entity), storing the output in a single, global session variable causes stale data to be presented to the user when the context changes. This can lead to misleading information and a confusing UX, as the user might incorrectly attribute the previous output to the newly selected context.
**Action:** Always key session state variables storing context-dependent outputs by a unique identifier associated with that context (e.g., `st.session_state[f"output_{id}"]`). This ensures stale data is cleared upon context switching and beneficially caches previous outputs if the user returns to an already-visited context.

## 2026-03-20 - [Non-Disruptive Feedback for Transient Actions]
**Learning:** Using persistent, layout-shifting notification components (like `st.success`) for frequent, ephemeral actions (e.g., triggering background processes or saving config) disrupts the user's flow by causing vertical layout jitter and cluttering the UI until manually dismissed.
**Action:** Always prefer non-blocking, auto-dismissing toast notifications (`st.toast`) over persistent inline success messages for transient confirmations to maintain a stable, reactive interface.

## 2026-03-22 - [Graceful Error Handling in Streamlit Background Processes]
**Learning:** In Streamlit applications, when background operations are triggered by buttons (e.g., executing scripts via `subprocess.run`), unconditionally calling `st.rerun()` afterward immediately refreshes the page state. If an error occurred and a user-facing error message is generated, the reload happens so fast that the message is instantly wiped from the screen before the user can read it, leading to a confusing and broken UX.
**Action:** Always conditionally call `st.rerun()` only upon successful execution of the background task (e.g., checking `returncode == 0`). If an error occurs, halt the rerun and gracefully display the error using `st.error()` so the user is informed of the failure.

## 2026-03-23 - [Preventing False Positives in Chat UI State]
**Learning:** Appending user inputs to the global session state history *before* verifying successful transmission to the backend causes the UI to reflect a false reality if the network request fails. This leads to user confusion when they reload and see messages that were never actually processed.
**Action:** Always append user messages to the session state chat history *after* the backend request succeeds, ensuring the UI accurately reflects the true state of the system.

## 2026-03-24 - [Avoid Trapping Primary Actions in Empty States]
**Learning:** In Streamlit UIs, placing primary action buttons (like data generation or benchmark running) inside empty-state conditionals (e.g., `except FileNotFoundError` or `if not files:`) traps them. Once the initial content exists, the button disappears, preventing users from regenerating data or re-run workflows.
**Action:** Always place primary action buttons outside of empty-state blocks to ensure users can continuously re-run workflows to regenerate data or plots.
## 2026-03-24 - [Avoid Trapped Buttons in Empty-State Conditionals]
**Learning:** In Streamlit applications, placing action buttons (like data generation or benchmark running) inside empty-state conditionals (e.g., `except FileNotFoundError` or `if not files:`) creates a 'trapped button' anti-pattern. Once the data is generated and the empty state resolves, the button disappears, preventing users from rerunning the workflow to regenerate or update the data.
**Action:** Always place primary action buttons outside and alongside empty-state conditionals to ensure they remain accessible regardless of the data's existence, allowing continuous user control.
## 2024-05-24 - Do not trap primary action buttons in empty state conditionals
**Learning:** Hiding primary action buttons (like "Generate Baseline") inside `except FileNotFoundError` or `if not files:` conditionals creates single-use workflows. Once the files are generated, the empty state disappears, along with the button, trapping the user and preventing them from re-running the action.
**Action:** Always place primary actionable buttons outside of empty-state conditional blocks so they remain available for regenerating or updating data.

## 2026-03-24 - [Avoid Flickering Spinners with Non-Blocking Processes]
**Learning:** Wrapping non-blocking background tasks (like `subprocess.Popen`) inside Streamlit loading indicators (`st.spinner`) creates a severe UX anti-pattern. The spinner flashes for 1ms and disappears, providing false completion feedback while the task continues running in the background. This confuses users and can lead to them spamming the button, spinning up multiple unbounded background processes.
**Action:** When triggering background processes from an `st.button` wrapped in an `st.spinner`, prefer blocking calls like `subprocess.run()` over non-blocking `subprocess.Popen()`. This ensures the spinner remains active while the task runs (preventing a flickering UI), prevents users from spamming the button, and allows you to safely call `st.rerun()` to update the view upon completion. If a process *must* be long-running in the background (e.g., a server), omit the `st.spinner` entirely and just use an `st.toast` to notify the user it started.
