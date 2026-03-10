## 2025-03-03 - [Semantic ANSI colors for CLI readability and accessibility]
**Learning:** In terminal-based CLI tools, distinguishing between user input, system status, errors, and output text via plain text formatting is insufficient for optimal user experience and accessibility. Standardizing semantic ANSI color escape codes drastically reduces cognitive load by visually organizing information types and drawing attention exactly where it's needed in dense console outputs.
**Action:** Always apply semantic ANSI color escape codes (e.g., distinct colors for inputs, system messages, errors, and responses) to improve visual distinguishability and structure for text-based CLI tools in this codebase.

## 2025-03-03 - [Dynamic loading spinners for blocking operations in CLI]
**Learning:** Static messages like "[Matrix absorbing data...]" during blocking operations (like network polling) can lead to a poor user experience as the user cannot distinguish between active processing and a stalled or hanging application. Using dynamic, animated loading spinners provides continuous visual feedback that the system is active.
**Action:** Replace static waiting messages during blocking operations with dynamic animated loading spinners using `sys.stdout.write` and ANSI clear line escape sequences (`\r\033[K`) to provide continuous visual feedback.

## 2025-03-03 - [Graceful handling of KeyboardInterrupt in CLI]
**Learning:** Terminal applications that rely on `input()` or long-running loops often crash with an ugly stack trace when users naturally press `Ctrl+C` to exit. This breaks the immersion and feels like a bug. Catching `KeyboardInterrupt` and providing a clean, themed exit message drastically improves the professional feel and perceived stability of the tool.
**Action:** Wrap CLI `input()` prompts and main loops in a `try...except (KeyboardInterrupt, EOFError)` block to exit cleanly with a polite or themed message instead of throwing an unhandled exception stack trace.