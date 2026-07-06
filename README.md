# Offline RAG System for Research Papers

A complete offline Retrieval-Augmented Generation (RAG) system designed for processing and querying research papers without requiring internet connectivity or external API calls.

## Features

- **Offline Operation**: All processing happens locally - no internet required after initial setup
- **PDF Text Extraction**: Efficiently extracts text from research papers using PyMuPDF
- **Semantic Search**: Uses sentence-transformers for high-quality embeddings (BAAI/bge-small-en-v1.5)
- **Vector Storage**: FAISS index for fast similarity search
- **Text Chunking**: Intelligent chunking with overlap to preserve context
- **Privacy-Focused**: Your data never leaves your machine
- **Optional Answer Generation**: Can integrate a local LLM (e.g., Phi-3, TinyLlama) to generate natural language answers from retrieved context
- **Windows Console Friendly**: Handles Unicode encoding issues gracefully

## System Requirements

- Windows 10/11, macOS, or Linux
- Python 3.8+
- Minimum 4GB RAM (8GB+ recommended)
- Optional: NVIDIA GPU with CUDA for faster LLM inference (if using GPU-accelerated llama-cpp-python)

## Installation

1. **Clone or copy this repository** to your local machine

2. **Create a virtual environment** (recommended):
   ```bash
   python -m venv venv
   ```

3. **Activate the virtual environment**:
   - Windows: `venv\Scripts\activate`
   - macOS/Linux: `source venv/bin/activate`

4. **Install dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

   > **Note**: If you want to use the optional LLM generation feature, ensure you have a compatible GPU drivers installed for CUDA support (if using GPU version). The CPU-only version works on any system.

## Usage

### 1. Prepare Your Research Papers

Place your PDF research papers in the `papers/` directory:
```
research-papers/
├── papers/
│   ├── paper1.pdf
│   ├── paper2.pdf
│   └── ... (up to 190 papers)
├── src/
├── README.md
└── requirements.txt
```

### 2. Process the Documents

Run the document processing pipeline to extract text, generate embeddings, and build the search index:

```bash
python src/process_documents.py --papers_dir ./papers --output_dir ./vector_store
```

This will:
- Extract text from all PDF files in the `papers/` directory
- Clean and chunk the text (default: 500 characters with 50 character overlap)
- Generate embeddings using the BGE-small-en-v1.5 model
- Create a FAISS index for fast similarity search
- Save the index and metadata to the `vector_store/` directory

**Processing Time**: Approximately 20-40 minutes for 190 papers on a typical modern PC

### 3. Query Your Knowledge Base

#### Option A: Retrieval-only (default)
Search for relevant passages without answer generation:

```bash
python src/query_system.py --index_dir ./vector_store
```

This starts an interactive session where you can:
- Enter natural language questions about your research papers
- Retrieve the most relevant text chunks with similarity scores
- See source document information for each result
- Type `exit` or `quit` to end the session

#### Option B: Retrieval with Answer Generation (requires LLM)
To generate natural language answers from retrieved context, you need to download a compatible LLM model and specify its path.

**Recommended models** (GGUF format for llama-cpp-python):
- [Phi-3-mini-4k-instruct](https://huggingface.co/microsoft/Phi-3-mini-4k-instruct-gguf) (excellent balance of quality and size)
- [TinyLlama-1.1B-Chat-v1.0](https://huggingface.co/TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF) (very fast, lower resource usage)
- [Gemma-2B-it](https://huggingface.co/google/gemma-2b-it) (converted to GGUF)

Download your chosen model and place it in a `models/` directory (or any location you prefer).

Then run:
```bash
python src/query_system.py --index_dir ./vector_store --llm_model ./models/your-model.gguf
```

You can also adjust generation parameters:
- `--llm_n_ctx 2048`: Context window size
- `--llm_n_batch 8`: Batch size for prompt processing
- `--llm_n_gpu_layers 35`: Number of layers to offload to GPU (set based on your VRAM)
- `--llm_temperature 0.7`: Sampling temperature
- `--llm_max_tokens 512`: Maximum tokens to generate

Example with GPU acceleration (adjust layers based on your VRAM):
```bash
python src/query_system.py --index_dir ./vector_store --llm_model ./models/phi-3-mini-4k-instruct.q4_0.gguf --llm_n_gpu_layers 35
```

### 4. Example Workflow

```bash
# Activate virtual environment
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Process your papers (place them in ./papers first)
python src/process_documents.py --papers_dir ./papers --output_dir ./vector_store

# Start interactive querying with answer generation
python src/query_system.py --index_dir ./vector_store --llm_model ./models/phi-3-mini-4k-instruct.q4_0.gguf
```

## How It Works

### Document Processing Pipeline
1. **Text Extraction**: Each PDF is processed page-by-page using PyMuPDF to extract raw text
2. **Text Cleaning**: Excessive whitespace, headers/footers, and formatting artifacts are removed
3. **Smart Chunking**: Text is split into overlapping chunks (default 500 chars with 50 overlap) to maintain context across boundaries
4. **Embedding Generation**: Each chunk is converted to a 384-dimensional vector using the BGE-small-en-v1.5 sentence transformer model
5. **Indexing**: Vectors are stored in a FAISS IndexFlatIP index (inner product, equivalent to cosine similarity after normalization)
6. **Persistence**: The index, chunks, and metadata are saved to disk for fast loading

### Query Processing
1. **Query Encoding**: User question is converted to an embedding using the same model
2. **Similarity Search**: FAISS performs rapid cosine similarity search against all document chunks
3. **Result Retrieval**: Top-k most similar chunks are returned with their scores and source metadata
4. **Optional Answer Generation** (if LLM configured):
   - The retrieved chunks are concatenated into a context prompt
   - A prompt template instructs the LLM to answer based solely on the provided context
   - The LLM generates a response, which is displayed to the user
   - If no LLM is configured, only the retrieved passages are shown

## Customization

### Embedding Model
To use a different embedding model, modify `src/process_documents.py`:
```python
# For higher accuracy (more RAM/VRAM required):
model_name = 'BAAI/bge-large-en-v1.5'

# For faster inference (slightly lower accuracy):
model_name = 'sentence-transformers/all-MiniLM-L6-v2'
```

### Chunking Parameters
Adjust chunk size and overlap in `src/process_documents.py`:
```python
# Larger chunks = more context but less precision
chunk_size = 500  # characters

# Overlap helps maintain context between chunks
overlap = 50      # characters
```

### LLM Prompt Template
The prompt template for answer generation is in `src/query_system.py`. You can customize it to change the behavior or language of the generated answers.

## Performance Tips

- **First Run**: The embedding model will be downloaded automatically on first use (~100-200MB) and cached locally
- **Subsequent Runs**: Model loads instantly from cache
- **GPU Acceleration**: For LLM generation, install `llama-cpp-python` with CUDA support:
  ```bash
  CMAKE_ARGS="-DLLAMA_CUBLAS=on" pip install llama-cpp-python
  ```
  Then set `--llm_n_gpu_layers` to a suitable value (e.g., 35 for 4GB VRAM with a 4B parameter model)
- **Memory Management**: If you encounter out-of-memory errors, reduce:
  - `llm_n_ctx` (context window)
  - `llm_n_batch` (batch size)
  - Or use a smaller quantized model (Q4_K_M or Q5_K_M)
- **Large Collections**: For >1000 papers, consider increasing FAISS IVF indexes or using GPU-accelerated FAISS

## Output Files

After processing, the `vector_store/` directory contains:
- `faiss_index.bin`: FAISS index containing all document embeddings
- `chunks.pkl`: List of all text chunks
- `metadata.pkl`: Metadata for each chunk (source file, chunk index, character count)

## Limitations and Considerations

- **Text Extraction Quality**: Depends on PDF quality; scanned PDFs require OCR (not included)
- **Language Support**: Best performance with English text; multilingual models available for other languages
- **Context Limits**: Very long documents may lose some cross-chapter context (mitigated by overlapping chunks)
- **Static Index**: To add new papers, you must re-run the full processing pipeline
- **LLM Hallucination**: When using answer generation, the model may occasionally generate information not present in the context. Always verify critical information against the source citations.

## Troubleshooting

- **ModuleNotFoundError**: Ensure virtual environment is activated and dependencies installed
- **Unicode Errors on Windows**: Use Windows Terminal or VS Code integrated terminal for better Unicode support, or set `PYTHONIOENCODING=utf-8`
- **Out of Memory**: Reduce LLM context size (`--llm_n_ctx`) or batch size (`--llm_n_batch`)
- **Slow Loading**: First load includes model download; subsequent launches are fast
- **LLM Not Responding**: Verify the model file path is correct and the model is in GGUF format

## License

MIT License - feel free to modify and extend for your research needs.

---

**Note**: This system is designed for academic research and personal use. Please respect copyright and licensing restrictions when processing research papers.