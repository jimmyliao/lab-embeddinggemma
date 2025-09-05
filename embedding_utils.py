import requests
import json

def get_embedding(prompt: str, model: str = "embeddinggemma:300m", url: str = "http://localhost:11434/api/embeddings"):
    """
    Fetches an embedding vector for a given prompt from the Ollama API.

    Args:
        prompt (str): The text prompt to get the embedding for.
        model (str): The Ollama model to use for embedding.
        url (str): The URL of the Ollama embeddings API endpoint.

    Returns:
        list: The embedding vector if successful, None otherwise.
    """
    payload = {
        "model": model,
        "prompt": prompt
    }

    try:
        response = requests.post(url, data=json.dumps(payload))
        response.raise_for_status()  # Raise an HTTPError for bad responses (4xx or 5xx)

        response_data = response.json()
        embedding_vector = response_data.get("embedding")

        if embedding_vector:
            return embedding_vector
        else:
            print("Error: 'embedding' field not found in the response.")
            return None

    except requests.exceptions.HTTPError as http_err:
        print(f"HTTP error occurred: {http_err} - Response: {http_err.response.text}")
    except requests.exceptions.ConnectionError as conn_err:
        print(f"Connection error occurred: {conn_err} - Is Ollama server running at {url}?")
    except requests.exceptions.Timeout as timeout_err:
        print(f"Timeout error occurred: {timeout_err}")
    except requests.exceptions.RequestException as req_err:
        print(f"An unexpected request error occurred: {req_err}")
    except json.JSONDecodeError as json_err:
        print(f"Failed to decode JSON response: {json_err} - Response text: {response.text}")
    return None
