import time
from llama_cpp import Llama

print("Loading LLM CPU...")
start = time.time()
llm = Llama(
    model_path="../models/Phi-3-mini-4k-instruct-Q4_K_M.gguf",
    n_ctx=2048,
    n_gpu_layers=0,
    verbose=False
)
end = time.time()
print(f"Loaded in {end-start:.2f} seconds")

print("Generating...")
prompt = "What is modus ponens?"
start = time.time()
resp = llm(prompt, max_tokens=64, temperature=0.7, stop=["\n\n", "Question:", "Context:"], echo=False)
end = time.time()
print(f"Generated in {end-start:.2f} seconds")
print("Response:", resp)