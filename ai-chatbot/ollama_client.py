import requests

from config import MODEL_NAME, OLLAMA_URL


class OllamaClient:
    def __init__(self):
        self.url = OLLAMA_URL
        self.modelName = MODEL_NAME

    def generateResponse(self, messages, schema=None):
        payload = {"model": self.modelName, "messages": messages, "stream": False}

        if schema:
            payload["format"] = schema

        response = requests.post(self.url, json=payload, timeout=120)
        print("Status Code:", response.status_code)
        result = response.json()

        if not result.get("message", {}).get("content"):
            raise ValueError(f"Empty response from Ollama: {result}")

        return result["message"]["content"]
