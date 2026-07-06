import sys
sys.path.insert(0, '.')
from query_system import RAGQuerySystem
print('Initializing...')
qa = RAGQuerySystem('../vector_store', llm_model_path='../models/Phi-3-mini-4k-instruct-Q4_K_M.gguf', n_gpu_layers=0)
print('Initialized')
print('Searching...')
results = qa.search('Explain how modus ponens works', top_k=2)
print(f'Found {len(results)} results')
context_chunks = [r['chunk'] for r in results]
print('Generating answer...')
answer = qa.generate_answer('Explain how modus ponens works', context_chunks, max_tokens=256, temperature=0.7)
print('Answer:')
print(repr(answer))
if answer:
    print('---')
    print(answer)
else:
    print('None')