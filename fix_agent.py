import re

with open("core/agent.py", "r") as f:
    text = f.read()

# Replace `return valid_committees` at the end with `return valid_committees, extracted_grammar_text`
text = text.replace('return valid_committees', 'return valid_committees, extracted_grammar_text')

# We need to construct `extracted_grammar_text` from the `log_output`
# Find where it prints and define `extracted_grammar_text`
text = text.replace('print("\\n".join(log_output))', '''extracted_grammar_text = "\\n".join(log_output)
        print(extracted_grammar_text)''')

# In check_symbiogenesis where it returns early if no valid committees found:
# `return None` -> `return None, None`
text = text.replace('return None', 'return None, None')

with open("core/agent.py", "w") as f:
    f.write(text)
