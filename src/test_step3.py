import os
import pickle
import faiss
import numpy as np
from sentence_transformers import SentenceTransformer
from llama_cpp import Llama

print("Step 1: Loading sentence transformer...", flush=True)
model = SentenceTransformer('BAAI/bge-small-en-v1.5')
print("Sentence transformer loaded.", flush=True)

print("Step 2: Loading FAISS index and data...", flush=True)
index_dir = "../vector_store"
index_path = os.path.join(index_dir, "faiss_index.bin")
index = faiss.read_index(index_path)
print(f"FAISS index loaded with {index.ntotal} vectors", flush=True)

chunks_path = os.path.join(index_dir, "chunks.pkl")
metadata_path = os.path.join(index_dir, "metadata.pkl")

with open(chunks_path, 'rb') as f:
    chunks = pickle.load(f)
with open(metadata_path, 'rb') as f:
    metadata = pickle.load(f)
print(f"Loaded {len(chunks)} chunks and metadata", flush=True)

print("Step 3: Loading LLM...", flush=True)
llm = Llama(
    model_path='../models/Phi-3-mini-4k-instruct-Q4_K_M.gguf',
    n_ctx=512,
    n_gpu_layers=0,
    verbose=False
)
print("LLM loaded.", flush=True)