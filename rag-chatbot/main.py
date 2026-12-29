from chunking import recursive_split
from document_utils import get_hash
from embedding_client import EmbeddingClient
from ollama_client import OllamaClient
from vector_store import VectorStore

embeddingClient = EmbeddingClient()
ollamaClient = OllamaClient()
vectorStore = VectorStore()

file_path = "knowledge.txt"

# Track chunking strategy changes
CHUNKING_VERSION = "recursive_v1"

# Calculate current file hash
current_hash = get_hash(file_path)

# Get previously stored information
stored_hash = vectorStore.get_document_hash(file_path)
stored_version = vectorStore.get_chunking_version(file_path)

if current_hash == stored_hash and stored_version == CHUNKING_VERSION:
    print("Document unchanged. Skipping ingestion.")

else:
    print("Document is new or modified. Ingesting...")

    # Remove old chunks
    vectorStore.delete_documents(file_path)

    # Read document
    with open(file_path, "r", encoding="utf-8") as file:
        text = file.read()

    # Recursive chunking
    chunks = recursive_split(text, chunk_size=200, overlap=50)

    print(f"Generated {len(chunks)} chunks.")

    documents = []

    for idx, chunk in enumerate(chunks):
        embedding = embeddingClient.generate_embedding(chunk)

        documents.append(
            {
                "id": f"{file_path}::chunk_{idx}",
                "text": chunk,
                "embedding": embedding,
                "metadata": {
                    "source": file_path,
                    "file_hash": current_hash,
                    "chunking_version": CHUNKING_VERSION,
                },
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
