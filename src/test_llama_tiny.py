from llama_cpp import Llama
llm = Llama(
    model_path="../models/Phi-3-mini-4k-instruct-Q4_K_M.gguf",
    n_ctx=256,
    n_gpu_layers=0,
    verbose=False
)
print("Model loaded")
resp = llm("Hello", max_tokens=8, temperature=0.0, echo=False)
print("Response:", resp)