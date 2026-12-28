import requests


class EmbeddingClient:
    def __init__(self):
        self.url = "http://localhost:11434/api/embed"
        self.model = "nomic-embed-text"

    def generate_embedding(self, text):
        payload = {"model": self.model, "input": text}

        response = requests.post(self.url, json=payload, timeout=120)
        # print("Ollama:", response.text)

        response.raise_for_status()
        result = response.json()
        # print(result)
        return result["embeddings"][0]
