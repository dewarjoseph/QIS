## 2025-03-03 - [Semantic ANSI colors for CLI readability and accessibility]
**Learning:** In terminal-based CLI tools, distinguishing between user input, system status, errors, and output text via plain text formatting is insufficient for optimal user experience and accessibility. Standardizing semantic ANSI color escape codes drastically reduces cognitive load by visually organizing information types and drawing attention exactly where it's needed in dense console outputs.
**Action:** Always apply semantic ANSI color escape codes (e.g., distinct colors for inputs, system messages, errors, and responses) to improve visual distinguishability and structure for text-based CLI tools in this codebase.
## 2025-03-03 - Dynamic Loading Spinners
**Learning:** Using static waiting messages during blocking operations (like network polling) can make a CLI feel frozen.
**Action:** Replace static waiting messages with dynamic animated loading spinners using `sys.stdout.write` and ANSI clear line escape sequences (`\r\033[K`) to provide continuous visual feedback.
