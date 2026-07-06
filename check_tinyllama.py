from huggingface_hub import list_repo_files

try:
    files = list_repo_files("TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF")
    gguf_files = [f for f in files if '.gguf' in f.lower()]
    print(f"Found {len(gguf_files)} GGUF files in TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF:")
    for f in sorted(gguf_files):
        print(f"  {f}")
except Exception as e:
    print(f"Error: {e}")