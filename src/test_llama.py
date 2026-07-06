from llama_cpp import Llama
print('Loading model...')
llm = Llama(model_path='../models/Phi-3-mini-4k-instruct-Q4_K_M.gguf', n_ctx=512, n_gpu_layers=0, verbose=False)
print('Model loaded.')
resp = llm('Hello, my name is', max_tokens=10, temperature=0.7)
print('Response:', resp)