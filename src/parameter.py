#!/usr/bin/env python3
"""
Query system for offline RAG system with optional answer generation.
Loads the FAISS index, retrieves relevant document chunks, and optionally
uses a local LLM to generate a natural-language answer.
"""
# Note: For long-running queries, consider using an external timeout (e.g., `timeout 300 python query_system.py ...`).

import os
import pickle
import numpy as np
import faiss
from sentence_transformers import SentenceTransformer
import argparse
import sys

# Optional LLM imports (lazy-loaded to avoid hard dependency)
try:
    from llama_cpp import Llama
    LLAMA_AVAILABLE = True
except ImportError:
    LLAMA_AVAILABLE = False

class RAGQuerySystem:
    def __init__(self, index_dir, model_name='BAAI/bge-small-en-v1.5',
                 llm_model_path=None, n_ctx=2048, n_gpu_layers=0, max_tokens=128, n_batch=8):
        """
        Initialize the RAG query system.

        Args:
            index_dir (str): Directory containing the FAISS index and data
            model_name (str): Name of sentence-transformers model for embeddings
            llm_model_path (str, optional): Path to a GGUF LLM model for generation.
                                            If None, retrieval-only mode is used.
            n_ctx (int): Context size for the LLM.
            n_gpu_layers (int): Number of layers to offload to GPU (0 = CPU only).
    parameter.add_argument('--n_batch', type=int, default=8,)
                            help='Batch size for token generation')
    parser.add_argument('--n_batch', type=int, default=8,)
                            help='Batch size for token generation')
            max_tokens (int): Maximum tokens to generate for answer
            n_batch (int): Batch size for token generation.
        """
        self.index_dir = index_dir
        self.model_name = model_name
        self.llm_model_path = llm_model_path
        self.n_ctx = n_ctx
        self.n_gpu_layers = n_gpu_layers
        self.max_tokens = max_tokens
        self.n_batch = n_batch

        # Load the sentence transformer model
        print(f"Loading embedding model: {model_name}", flush=True)
        self.model = SentenceTransformer(model_name)

        # Load FAISS index
        index_path = os.path.join(index_dir, "faiss_index.bin")
        if not os.path.exists(index_path):
            raise FileNotFoundError(f"FAISS index not found at {index_path}")
        self.index = faiss.read_index(index_path)
        print(f"Loaded FAISS index with {self.index.ntotal} vectors", flush=True)

        # Load chunks and metadata
        chunks_path = os.path.join(index_dir, "chunks.pkl")
        metadata_path = os.path.join(index_dir, "metadata.pkl")

        if not os.path.exists(chunks_path) or not os.path.exists(metadata_path):
            raise FileNotFoundError("Chunks or metadata files not found")

        with open(chunks_path, 'rb') as f:
            self.chunks = pickle.load(f)

        with open(metadata_path, 'rb') as f:
            self.metadata = pickle.load(f)

        print(f"Loaded {len(self.chunks)} text chunks", flush=True)

        # Initialize LLM if requested and available
        self.llm = None
        if self.llm_model_path:
            if not LLAMA_AVAILABLE:
                print("Warning: llama-cpp-python not installed. Install with:")
                print("  pip install llama-cpp-python")
                print("Running in retrieval-only mode.")
            elif not os.path.exists(self.llm_model_path):
                print(f"Warning: LLM model not found at {self.llm_model_path}")
                print("Running in retrieval-only mode.")
            else:
                print(f"Loading LLM from {self.llm_model_path}...", flush=True)
                print("About to create Llama instance...", flush=True)
                try:
                    self.llm = Llama(
                        model_path=self.llm_model_path,
                        n_ctx=self.n_ctx,
                        n_gpu_layers=self.n_gpu_layers,
                        verbose=False,
                        n_batch=self.n_batch
                    )
                    print("LLM loaded successfully.", flush=True)
                except Exception as e:
                    print(f"Failed to load LLM: {e}", flush=True)
                    print("Running in retrieval-only mode.", flush=True)

    def search(self, query, top_k=5):
        """
        Search for relevant chunks given a query.

        Args:
            query (str): Search query
            top_k (int): Number of top results to return

        Returns:
            list: List of dictionaries containing search results
        """
        # Encode the query
        query_embedding = self.model.encode([query])
        query_embedding = np.array(query_embedding).astype('float32')

        # Normalize for cosine similarity
        faiss.normalize_L2(query_embedding)

        # Search the index
        scores, indices = self.index.search(query_embedding, top_k)

        # Prepare results
        results = []
        for score, idx in zip(scores[0], indices[0]):
            if idx < len(self.chunks):  # Safety check
                result = {
                    'chunk': self.chunks[idx],
                    'score': float(score),
                    'metadata': self.metadata[idx]
                }
                results.append(result)

        return results

    def generate_answer(self, query, context_chunks, temperature=0.7):
        """
        Generate an answer using the LLM based on the query and retrieved context.

        Args:
            query (str): The user's question
            context_chunks (list): List of retrieved text chunks
            temperature (float): Sampling temperature

        Returns:
            str: Generated answer, or None if LLM not available
        """
        if not self.llm:
            return None

        # Combine context chunks (limit to avoid exceeding context window)
        context = "\n\n".join([chunk[:500] for chunk in context_chunks[:3]])  # Use top 3, truncate each
        prompt = f"""Answer the question based on the provided context. If the answer cannot be found in the context, say you don't have enough information.

Context:
{context}

Question: {query}

Answer:"""

        try:
            response = self.llm(
                prompt,
                max_tokens=self.max_tokens,
                temperature=temperature,
                stop=["\n\n", "Question:", "Context:"],
                echo=False
            )
            return response['choices'][0]['text'].strip()
        except Exception as e:
            print(f"Error during generation: {e}")
            return None

    def interactive_search(self):
        """
        Start an interactive query session.
        """
        print("\n=== RAG Query System ===", flush=True)
        if self.llm:
            print("Mode: Retrieval + Generation", flush=True)
        else:
            print("Mode: Retrieval only (no LLM loaded)", flush=True)
        print("Enter your questions to search the research papers.", flush=True)
        print("Type 'quit' or 'exit' to stop.\n", flush=True)

        while True:
            try:
                query = input("Query: ").strip()
                if query.lower() in ['quit', 'exit']:
                    print("Goodbye!")
                    break

                if not query:
                    continue

                print("Searching...", flush=True)
                results = self.search(query)

                print(f"\nFound {len(results)} relevant passages:\n", flush=True)
                for i, result in enumerate(results, 1):
                    print(f"{i}. Score: {result['score']:.4f}", flush=True)
                    print(f"   Source: {result['metadata']['source_file']} (Chunk {result['metadata']['chunk_index']})", flush=True)
                    # Print first 200 chars of chunk
                    preview = result['chunk'][:200].replace('\n', ' ')
                    # Handle Unicode characters that can't be displayed in Windows console
                    try:
                        print(f"   Text: {preview}...\n", flush=True)
                    except UnicodeEncodeError:
                        # Fallback: replace problematic characters
                        preview_safe = preview.encode('cp1252', errors='replace').decode('cp1252')
                        print(f"   Text: {preview_safe}...\n", flush=True)

                # Generate answer if LLM is available
                if self.llm and results:
                    print("Generating answer...", flush=True)
                    context_chunks = [r['chunk'] for r in results]
                    answer = self.generate_answer(query, context_chunks)
                    if answer:
                        print(f"\nGenerated Answer:\n{answer}\n", flush=True)
                    else:
                        print("\n(Failed to generate answer)\n", flush=True)

            except KeyboardInterrupt:
                print("\nGoodbye!", flush=True)
                break

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Query the RAG system')
    parser.add_argument('--index_dir', type=str, default='../vector_store',
                        help='Directory containing the FAISS index and data')
    parser.add_argument('--model', type=str, default='BAAI/bge-small-en-v1.5',
                        help='Sentence transformer model to use for embeddings')
    parser.add_argument('--llm_model', type=str, default=None,
                        help='Path to a GGUF LLM model for answer generation (e.g., phi-3-mini-4k-instruct.Q4_K_M.gguf)')
    parser.add_argument('--n_ctx', type=int, default=2048,
                        help='Context size for the LLM')
    parser.add_argument('--n_gpu_layers', type=int, default=0,
                        help='Number of layers to offload to GPU (0 = CPU only)')
    parser.add_argument('--query', type=str, default=None,
                        help='Query to process (if not provided, runs in interactive mode)')
    parser.add_argument('--top_k', type=int, default=5,
                        help='Number of top results to return')

    args = parser.parse_args()

    # Initialize and run the query system
    qa_system = RAGQuerySystem(
        args.index_dir,
        args.model,
        llm_model_path=args.llm_model,
        n_ctx=args.n_ctx,
        n_gpu_layers=args.n_gpu_layers,
        n_batch=args.n_batch
    )

    if args.query:
        # Non-interactive mode: process single query
        print(f"Processing query: {args.query}", flush=True)
        results = qa_system.search(args.query, args.top_k)

        print(f"\nFound {len(results)} relevant passages:\n", flush=True)
        for i, result in enumerate(results, 1):
            print(f"{i}. Score: {result['score']:.4f}", flush=True)
            print(f"   Source: {result['metadata']['source_file']} (Chunk {result['metadata']['chunk_index']})", flush=True)
            # Print first 200 chars of chunk
            preview = result['chunk'][:200].replace('\n', ' ')
            # Handle Unicode characters that can't be displayed in Windows console
            try:
                print(f"   Text: {preview}...\n", flush=True)
            except UnicodeEncodeError:
                # Fallback: replace problematic characters
                preview_safe = preview.encode('cp1252', errors='replace').decode('cp1252')
                print(f"   Text: {preview_safe}...\n", flush=True)

        # Generate answer if LLM is available
        if qa_system.llm and results:
            print("Generating answer...", flush=True)
            context_chunks = [r['chunk'] for r in results]
            answer = qa_system.generate_answer(args.query, context_chunks, temperature=0.7)
            if answer:
                try:
                    print(f"\nGenerated Answer:\n{answer}\n", flush=True)
                except UnicodeEncodeError:
                    # Fallback: replace problematic characters
                    answer_safe = answer.encode('cp1252', errors='replace').decode('cp1252')
                    print(f"\nGenerated Answer:\n{answer_safe}\n", flush=True)
            else:
                print("\n(Failed to generate answer)\n", flush=True)
        elif not qa_system.llm:
            print("\n(LLM not available - retrieval only mode)\n", flush=True)
    else:
        # Interactive mode
        qa_system.interactive_search()
