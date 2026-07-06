from sentence_transformers import SentenceTransformer
print('Loading embedding model...')
embed = SentenceTransformer('BAAI/bge-small-en-v1.5')
print('Embedding model loaded.')
from llama_cpp import Llama
print('Loading LLM...')
llm = Llama(model_path='../models/Phi-3-mini-4k-instruct-Q4_K_M.gguf', n_ctx=512, n_gpu_layers=0, verbose=False)
print('LLM loaded.')
print('Generating...')
resp = llm('Hello', max_tokens=5)
print(resp)