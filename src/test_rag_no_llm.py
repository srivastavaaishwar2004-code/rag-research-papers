import sys
sys.path.insert(0, '.')
from query_system import RAGQuerySystem
print('Creating RAG system (no LLM)...')
qa = RAGQuerySystem('../vector_store', llm_model_path=None)
print('Created.')
print('Searching...')
res = qa.search('test', top_k=2)
print(f'Found {len(res)} results')
for r in res[:1]:
    print(f"Score: {r['score']}")