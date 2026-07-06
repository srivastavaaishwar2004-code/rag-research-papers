import os
import sys
sys.path.insert(0, 'src')

from sentence_transformers import SentenceTransformer
from llama_cpp import Llama

print("Step 1: Loading sentence transformer...")
model = SentenceTransformer('BAAI/bge-small-en-v1.5')
print("Sentence transformer loaded.")

print("Step 2: Loading LLM...")
llm = Llama(
    model_path='../models/Phi-3-mini-4k-instruct-Q4_K_M.gguf',
    n_ctx=512,
    n_gpu_layers=0,
    verbose=False
)
print("LLM loaded.")