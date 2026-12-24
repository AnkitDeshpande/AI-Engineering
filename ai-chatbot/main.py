import similarity
from embedding_client import EmbeddingClient

documents = [
    "I am a Java backend developer",
    "I build REST APIs using Spring Boot",
    "I love playing cricket",
    "Python is used for machine learning",
    "I work with databases and microservices",
]

client = EmbeddingClient()

# Step 1: Generate document embeddings once
document_embeddings = []

for document in documents:
    embedding = client.generate_embedding(document)
    document_embeddings.append((document, embedding))


# Step 2: Create search function
def search(query):
    query_embedding = client.generate_embedding(query)

    results = []

    for document, document_embedding in document_embeddings:
        score = similarity.cosine_similarity(query_embedding, document_embedding)

        results.append((document, score))

    results.sort(key=lambda x: x[1], reverse=True)

    return results


# Step 3: Search``
queries = [
    "Java developer",
    "Spring Boot developer",
    "cricket"
]

for query in queries:
    print(f"\nSearch query: {query}")

    results = search(query)

    for document, score in results:
        print(f"{score:.4f} | {document}")
