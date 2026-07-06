from huggingface_hub import list_repo_files

try:
    files = list_repo_files("bartowski/Phi-3-mini-4k-instruct-GGUF")
    print("All files in bartowski/Phi-3-mini-4k-instruct-GGUF:")
    gguf_files = [f for f in files if '.gguf' in f.lower()]
    print(f"\nFound {len(gguf_files)} GGUF files:")
    for f in sorted(gguf_files):
        print(f"  {f}")
except Exception as e:
    print(f"Error: {e}")