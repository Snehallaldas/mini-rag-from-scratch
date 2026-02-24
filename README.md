# Mini RAG System (From Scratch)

This project implements a minimal Retrieval-Augmented Generation (RAG) pipeline from first principles.

## Architecture

Query → Embed → Cosine Similarity → Top-K Retrieval → Context Injection → LLM Generation

## Tech Stack

- SentenceTransformers (Embeddings)
- Cosine Similarity (Vector Search)
- FLAN-T5 (Instruction-Tuned Generator)
- PyTorch

## How to Run

pip install -r requirements.txt
python main.py

## Example

Query:
"Why are dogs considered good pets?"

Output:
"loyal animals and great companions."