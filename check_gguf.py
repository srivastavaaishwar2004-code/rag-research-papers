from huggingface_hub import list_repo_files
import traceback

def check_repo(repo_id):
    try:
        print(f"Checking {repo_id}...")
        files = list_repo_files(repo_id)
        ggfiles = [f for f in files if '.gguf' in f.lower()]
        if ggfiles:
            print(f"Found {len(ggfiles)} GGUF files:")
            for f in ggfiles[:10]:  # Show first 10
                print(f"  {f}")
            if len(ggfiles) > 10:
                print(f"  ... and {len(ggfiles) - 10} more")
            return ggfiles
        else:
            print("No GGUF files found")
            return []
    except Exception as e:
        print(f"Error checking {repo_id}: {e}")
        return []

# Try various repositories
repos = [
    "TheBloke/Phi-3-mini-4k-instruct-GGUF",
    "TheBloke/Phi-3-mini-4k-instruct-gguf",
    "bartowski/Phi-3-mini-4k-instruct-GGUF",
    "lmstudio-community/Phi-3-mini-4k-instruct-GGUF"
]

for repo in repos:
    check_repo(repo)
    print()