import os
from huggingface_hub import hf_hub_download

# Create models directory if it doesn't exist
model_dir = "models"
os.makedirs(model_dir, exist_ok=True)

# Download Phi-3-mini-4k-instruct Q4_K_M model
print("Downloading Phi-3-mini-4k-instruct Q4_K_M model...")
try:
    model_path = hf_hub_download(
        repo_id="microsoft/Phi-3-mini-4k-instruct",
        filename="ggml-model-q4_k_m.gguf",
        local_dir=model_dir,
        local_dir_use_symlinks=False
    )
    print(f"Model downloaded successfully to: {model_path}")
except Exception as e:
    print(f"Error downloading model: {e}")
    # Try alternative filename
    try:
        model_path = hf_hub_download(
            repo_id="microsoft/Phi-3-mini-4k-instruct",
            filename="phi-3-mini-4k-instruct-q4_k_m.gguf",
            local_dir=model_dir,
            local_dir_use_symlinks=False
        )
        print(f"Model downloaded successfully to: {model_path}")
    except Exception as e2:
        print(f"Error downloading alternative filename: {e2}")