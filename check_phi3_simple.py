from huggingface_hub import list_repo_files
import sys

try:
    files = list_repo_files("bartowski/Phi-3-mini-4k-instruct-GGUF")
    gguf_files = [f for f in files if '.gguf' in f.lower()]
    print(f"Found {len(gguf_files)} GGUF files:")
    for f in sorted(gguf_files)[:10]:  # First 10
        print(f"  {f}")
    if len(gguf_files) > 10:
        print(f"  ... and {len(gguf_files) - 10} more")
except Exception as e:
    print(f"Error: {e}", file=sys.stderr)