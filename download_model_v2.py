import os
from huggingface_hub import hf_hub_download

# Create models directory if it doesn't exist
model_dir = "models"
os.makedirs(model_dir, exist_ok=True)

# Download Phi-3-mini-4k-instruct Q4_K_M model from bartowski repository
print("Downloading Phi-3-mini-4k-instruct Q4_K_M model from bartowski/Phi-3-mini-4k-instruct-GGUF...")
try:
    model_path = hf_hub_download(
        repo_id="bartowski/Phi-3-mini-4k-instruct-GGUF",
        filename="Phi-3-mini-4k-instruct-Q4_K_M.gguf",
        local_dir=model_dir,
        local_dir_use_symlinks=False
    )
    print(f"Model downloaded successfully to: {model_path}")
    print(f"File size: {os.path.getsize(model_path) / (1024*1024):.1f} MB")
except Exception as e:
    print(f"Error downloading model: {e}")
    # Try to list available files to help debug
    try:
        from huggingface_hub import list_repo_files
        files = list_repo_files("bartowski/Phi-3-mini-4k-instruct-GGUF")
        gguf_files = [f for f in files if '.gguf' in f.lower()]
        print(f"Available GGUF files in repository: {gguf_files[:5]}..." if len(ggguf_files) > 5 else f"Available GGUF files: {gguf_files}")
    except Exception as e2:
        print(f"Could not list repository files: {e2}")