from huggingface_hub import list_repo_files

try:
    files = list_repo_files("TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF")
    print("All files in TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF:")
    for f in sorted(files):
        print(f"  {f}")
except Exception as e:
    print(f"Error: {e}")