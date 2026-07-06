#!/usr/bin/env python3
"""
Document processing pipeline for offline RAG system.
Extracts text from PDF research papers, chunks text, generates embeddings,
and stores in FAISS vector store.
"""

import os
import fitz  # PyMuPDF
import numpy as np
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import re
from tqdm import tqdm
import argparse

def extract_text_from_pdf(pdf_path):
    """
    Extract text from a PDF file using PyMuPDF.

    Args:
        pdf_path (str): Path to the PDF file

    Returns:
        str: Extracted text from the PDF
    """
    doc = fitz.open(pdf_path)
    text = ""

    for page_num in range(len(doc)):
        page = doc.load_page(page_num)
        text += page.get_text()

    doc.close()
    return text

def clean_text(text):
    """
    Clean extracted text by removing extra whitespace, page numbers, etc.

    Args:
        text (str): Raw extracted text

    Returns:
        str: Cleaned text
    """
    # Remove multiple newlines
    text = re.sub(r'\n+', '\n', text)
    # Remove multiple spaces
    text = re.sub(r' +', ' ', text)
    # Remove header/footer patterns (simple approach)
    lines = text.split('\n')
    cleaned_lines = []
    for line in lines:
        # Skip very short lines that might be page numbers or headers
        if len(line.strip()) > 3:
            cleaned_lines.append(line.strip())
    return '\n'.join(cleaned_lines)

def chunk_text(text, chunk_size=500, overlap=50):
    """
    Split text into overlapping chunks.

    Args:
        text (str): Text to chunk
        chunk_size (int): Maximum characters per chunk
        overlap (int): Number of characters to overlap between chunks

    Returns:
        list: List of text chunks
    """
    # Split by sentences first for better coherence
    sentences = re.split(r'(?<=[.!?])\s+', text)
    chunks = []
    current_chunk = ""

    for sentence in sentences:
        # If adding this sentence would exceed chunk size, save current chunk and start new one
        if len(current_chunk) + len(sentence) + 1 > chunk_size and current_chunk:
            chunks.append(current_chunk.strip())
            # Start new chunk with overlap from previous chunk
            words = current_chunk.split()
            overlap_text = ' '.join(words[-min(len(words), overlap//5):]) if words else ""
            current_chunk = overlap_text + " " + sentence if overlap_text else sentence
        else:
            current_chunk += (" " if current_chunk else "") + sentence

    # Add the last chunk if it's not empty
    if current_chunk.strip():
        chunks.append(current_chunk.strip())

    return chunks

def process_research_papers(papers_dir, output_dir, model_name='BAAI/bge-small-en-v1.5'):
    """
    Process all PDF research papers in a directory.

    Args:
        papers_dir (str): Directory containing PDF files
        output_dir (str): Directory to save processed data
        model_name (str): Name of sentence-transformers model to use

    Returns:
        tuple: (chunks, embeddings, metadata)
    """
    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Initialize the embedding model
    print(f"Loading embedding model: {model_name}")
    model = SentenceTransformer(model_name)

    # Find all PDF files
    pdf_files = [f for f in os.listdir(papers_dir) if f.lower().endswith('.pdf')]
    print(f"Found {len(pdf_files)} PDF files to process")

    all_chunks = []
    all_metadata = []  # Store metadata for each chunk (source file, chunk index, etc.)

    # Process each PDF file
    for pdf_file in tqdm(pdf_files, desc="Processing PDFs"):
        pdf_path = os.path.join(papers_dir, pdf_file)

        try:
            # Extract text
            print("\nProcessing: [filename with special characters]")
            raw_text = extract_text_from_pdf(pdf_path)

            if not raw_text.strip():
                print("Warning: No text extracted from file")
                continue

            # Clean text
            cleaned_text = clean_text(raw_text)

            # Chunk text
            chunks = chunk_text(cleaned_text, chunk_size=500, overlap=50)

            # Store chunks with metadata
            for i, chunk in enumerate(chunks):
                if len(chunk.strip()) > 50:  # Only keep meaningful chunks
                    all_chunks.append(chunk)
                    all_metadata.append({
                        'source_file': pdf_file,
                        'chunk_index': i,
                        'char_count': len(chunk)
                    })

            print(f"  Extracted {len(chunks)} chunks from current file")

        except Exception as e:
            print("Error processing file (see logs for details)")
            continue

    print(f"\nTotal chunks extracted: {len(all_chunks)}")

    # Generate embeddings
    print("Generating embeddings...")
    embeddings = model.encode(all_chunks, show_progress_bar=True, batch_size=32)
    embeddings = np.array(embeddings).astype('float32')

    # Normalize embeddings for cosine similarity
    faiss.normalize_L2(embeddings)

    return all_chunks, embeddings, all_metadata

def save_index(chunks, embeddings, metadata, output_dir):
    """
    Save the FAISS index and associated data.

    Args:
        chunks (list): List of text chunks
        embeddings (numpy array): Embeddings vectors
        metadata (list): Metadata for each chunk
        output_dir (str): Directory to save the index
    """
    # Create FAISS index
    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)  # Inner product for cosine similarity (since normalized)
    index.add(embeddings)

    # Save index
    index_path = os.path.join(output_dir, "faiss_index.bin")
    faiss.write_index(index, index_path)
    print(f"FAISS index saved to: {index_path}")

    # Save chunks and metadata
    chunks_path = os.path.join(output_dir, "chunks.pkl")
    with open(chunks_path, 'wb') as f:
        pickle.dump(chunks, f)

    metadata_path = os.path.join(output_dir, "metadata.pkl")
    with open(metadata_path, 'wb') as f:
        pickle.dump(metadata, f)

    print(f"Chunks saved to: {chunks_path}")
    print(f"Metadata saved to: {metadata_path}")

def main():
    parser = argparse.ArgumentParser(description='Process research papers for RAG system')
    parser.add_argument('--papers_dir', type=str, default='../papers',
                        help='Directory containing PDF research papers')
    parser.add_argument('--output_dir', type=str, default='../vector_store',
                        help='Directory to save processed data')
    parser.add_argument('--model', type=str, default='BAAI/bge-small-en-v1.5',
                        help='Sentence transformer model to use')

    args = parser.parse_args()

    # Process documents
    chunks, embeddings, metadata = process_research_papers(
        args.papers_dir,
        args.output_dir,
        args.model
    )

    # Save index and data
    save_index(chunks, embeddings, metadata, args.output_dir)

    print("\nProcessing complete!")

if __name__ == "__main__":
    main()