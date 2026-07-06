from llama_cpp import Llama
llm = Llama(
    model_path="../models/Phi-3-mini-4k-instruct-Q4_K_M.gguf",
    n_ctx=256,
    n_batch=8,
    n_gpu_layers=20,
    verbose=False
)
print("Model loaded")
resp = llm("Hi", max_tokens=1, temperature=0.0, echo=False)
print("Response:", resp)