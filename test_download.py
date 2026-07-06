import os
from huggingface_hub import hf_hub_download

# Create models directory if it doesn't exist
model_dir = "models"
os.makedirs(model_dir, exist_ok=True)

# Try downloading a small file first - README.md
print("Testing download with README.md...")
try:
    file_path = hf_hub_download(
        repo_id="TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
        filename="README.md",
        local_dir=model_dir,
        local_dir_use_symlinks=False
    )
    print(f"README downloaded successfully to: {file_path}")
    # Show first few lines
    with open(file_path, 'r', encoding='utf-8') as f:
        content = f.read(500)
        print(f"First 500 chars:\n{content}")
except Exception as e:
    print(f"Error downloading README: {e}")

# Now try the actual model file
print("\nTrying to download model file...")
try:
    model_path = hf_hub_download(
        repo_id="TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
        filename="tinyllama-1.1b-chat-v1.0.q4_k_m.gguf",
        local_dir=model_dir,
        local_dir_use_symlinks=False
    )
    print(f"Model downloaded successfully to: {model_path}")
    print(f"File size: {os.path.getsize(model_path) / (1024*1024):.1f} MB")
except Exception as e:
    print(f"Error downloading model: {e}")