# Ollama RAG Demonstration with EmbeddingGemma and Gemma3n

This project demonstrates a basic Retrieval Augmented Generation (RAG) pipeline using Ollama for both embedding and large language model (LLM) inference. It showcases the use of `EmbeddingGemma` for generating embeddings from Chinese text and `gemma3n:e2b` for augmented generation, all managed with `uv` for Python environment setup.

## Features

- **Ollama Integration:** Interact with Ollama's local API for text embeddings and LLM generation.
- **Embedding Generation:** Utilize `EmbeddingGemma` to convert text into numerical vector representations.
- **Simple RAG Pipeline:** Implement a basic RAG workflow:
    1.  **Retrieval:** Find semantically similar sentences from a knowledge base based on a query.
    2.  **Augmented Generation:** Use a large language model (`gemma3n:e2b`) to generate a coherent response, grounded in the retrieved context.
- **Chinese Language Support:** Demonstrates the capability of `EmbeddingGemma` and `gemma3n:e2b` with Chinese text.
- **`uv` for Environment Management:** Efficient and fast dependency management using `uv`.

## Prerequisites

Before running this project, ensure you have the following installed and set up:

1.  **Ollama:** Download and install Ollama from [ollama.ai](https://ollama.ai/).
2.  **Ollama Models:** Pull the necessary models using the Ollama CLI:
    ```bash
    ollama pull embeddinggemma
    ollama pull gemma3n:e2b
    # Ensure your Ollama server is running: ollama serve
    ```
3.  **`uv`:** Install `uv` (a fast Python package installer and resolver):
    ```bash
    pip install uv
    ```

## Setup

1.  **Clone the repository:**
    ```bash
    git clone https://github.com/jimmyliao/lab-embeddinggemma
    cd lab-embeddinggemma
    ```
    (Note: If you received this project directly, you can skip cloning and proceed to the next step in the project directory.)

2.  **Create a virtual environment and install dependencies:**
    ```bash
    uv venv
    uv pip install -r requirements.txt
    ```

## Project Structure

-   `main.py`: A simple script demonstrating how to get embeddings from Ollama.
-   `embedding_utils.py`: Contains the `get_embedding` function, extracted for modularity.
-   `lang_test.py`: Implements the RAG pipeline, including text chunking, similarity search, and augmented generation.
-   `intro_embeddinggemma.txt`: A sample Chinese text document used as the knowledge base for the RAG system.
-   `requirements.txt`: Lists the Python dependencies (`requests`, `numpy`).
-   `discussion_20250905.md`: A log of the development discussion and decisions.

## Usage

### Running the Embedding Test (`main.py`)

This script demonstrates how to get an embedding for a simple English prompt.

```bash
uv run python main.py
```

### Running the RAG Demonstration (`lang_test.py`)

This script performs the RAG pipeline, including embedding a Chinese knowledge base, querying it, retrieving relevant sentences, and generating a response using `gemma3n:e2b`.

```bash
uv run python lang_test.py
```

## Discussion Log

For a detailed log of the development process, decisions, and troubleshooting steps, please refer to `discussion_20250905.md`.

## License

This project is open-sourced under the MIT License. See the `LICENSE` file for more details.
