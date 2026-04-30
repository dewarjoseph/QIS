import subprocess
r = subprocess.run(['git', 'show', 'a031eae:config.py'], capture_output=True, text=True)
print(r.stdout)
