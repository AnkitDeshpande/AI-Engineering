from chunking import split_text
from document_utils import get_hash
from embedding_client import EmbeddingClient
from ollama_client import OllamaClient
from vector_store import VectorStore

embeddingClient = EmbeddingClient()
ollamaClient = OllamaClient()
vectorStore = VectorStore()

file_path = "knowledge.txt"

# Calculate current file hash
current_hash = get_hash(file_path)

# Get previously stored hash
stored_hash = vectorStore.get_document_hash(file_path)

if current_hash == stored_hash:
    print("Document unchanged. Skipping ingestion.")

else:
    print("Document is new or modified. Ingesting...")

    # Read document
    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    chunks = split_text(text)

    documents = []

    for idx, chunk in enumerate(chunks):
        embedding = embeddingClient.generate_embedding(chunk)

        documents.append(
            {
                "id": f"chunk_{idx}",
                "text": chunk,
                "embedding": embedding,
                "metadata": {"source": file_path, "file_hash": current_hash},
            }
        )

    vectorStore.add_documents(documents)

    print("Document indexed successfully.")

question = input("\nAsk a question: ")

question_embedding = embeddingClient.generate_embedding(question)

results = vectorStore.search(question_embedding)

print("\nRetrieved chunks:")

for chunk in results["documents"][0]:
    print("--------------------")
    print(chunk)

relevant_chunks = results["documents"][0]

context = "\n\n".join(relevant_chunks)

messages = [
    {
        "role": "system",
        "content": """
        You are a helpful assistant.
        Answer using ONLY the provided context.
        If the answer is unavailable, say you don't have enough information.
        Do not invent information.
        """,
    },
    {
        "role": "user",
        "content": f"""
        Context:
        {context}

        Question:
        {question}
        """,
    },
]

answer = ollamaClient.generateResponse(messages)

print("\nAnswer:\n")
print(answer)
