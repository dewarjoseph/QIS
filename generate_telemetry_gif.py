from PIL import Image
import glob
import re
import os

print("Starting Epiphany telemetry compilation...")

frames = []
img_paths = glob.glob('history_frames/frame_*.png')
# Sort numerically by frame number
img_paths.sort(key=lambda f: int(re.findall(r'\d+', f)[0]))

print(f"Discovered {len(img_paths)} chronological phase frames.")

if len(img_paths) == 0:
    print("Error: No frames found in history_frames/. The engine might still be collecting telemetry bounds.")
    exit(1)

for path in img_paths:
    # Open and ensure image is loaded before we compile
    with Image.open(path) as img:
        frames.append(img.copy())

output_name = 'epiphany_evolution.gif'
frames[0].save(
    output_name, 
    format='GIF',
    append_images=frames[1:],
    save_all=True,
    duration=200, # 200 ms per frame (5 FPS)
    loop=0 # Infinite loop
)

print(f"\n=========================================")
print(f"✅ Success! Compiled dimensional timeline:")
print(f"-> {os.path.abspath(output_name)}")
print(f"=========================================")
