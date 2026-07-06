import os
from huggingface_hub import hf_hub_download

# Create models directory if it doesn't exist
model_dir = "models"
os.makedirs(model_dir, exist_ok=True)

# Download TinyLlama-1.1B-Chat-v1.0 Q4_K_M model
print("Downloading TinyLlama-1.1B-Chat-v1.0 Q4_K_M model...")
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
    # Try alternative filename
    try:
        model_path = hf_hub_download(
            repo_id="TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF",
            filename="tinyllama-1.1b-chat-v1.0.q4_K_M.gguf",
            local_dir=model_dir,
            local_dir_use_symlinks=False
        )
        print(f"Model downloaded successfully to: {model_path}")
        print(f"File size: {os.path.getsize(model_path) / (1024*1024):.1f} MB")
    except Exception as e2:
        print(f"Error downloading alternative filename: {e2}")