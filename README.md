# **AI-Powered Document Assistant**

A Python application that uses Llama 3.2, Ollama, and Retrieval-Augmented Generation (RAG) to answer questions about stored documents and track their expiry dates.

## **Features**

- Store and manage text documents (.txt files)
- Ask questions about stored documents
- Retrieve relevant information using semantic search
- Extract expiry dates automatically
- Track document status and days until expiry

## **Menu Options**

| Option            | Description                                                                           |
| ----------------- | ------------------------------------------------------------------------------------- |
| 1. Add Document   | Adds a text document, extracts its expiry date, and stores its embeddings in SQLite.  |
| 2. View Documents | Displays stored documents, their expiry dates, remaining days, and renewal status.    |
| 3. Ask Question   | Uses RAG to retrieve relevant document chunks and generate an answer using Llama 3.2. |
| 4. Exit           | Closes the application.                                                               |

## **Technologies Used**

- Python
- Ollama
- Llama 3.2
- Nomic Embed Text (`nomic-embed-text`)
- SQLite
- Retrieval-Augmented Generation (RAG)

## **Getting Started**

1. Install Ollama and make sure it is running.
2. Install the Python library: `pip install ollama`
3. Download the models: `ollama pull llama3.2` and `ollama pull nomic-embed-text`
4. Run the application: `python main.py`

## **How It Works**

When a document is added, the assistant splits it into smaller chunks, generates embeddings, and stores them in SQLite.

When a question is asked, the assistant uses cosine similarity to retrieve relevant chunks. It then sends those chunks and the question to Llama 3.2 to generate an answer.

## **Project Architecture**

User Question -> Question Embedding -> Similarity Search -> Relevant Chunks -> Llama 3.2 -> Final Answer
