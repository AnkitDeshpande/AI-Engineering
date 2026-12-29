import chromadb


class VectorStore:
    def __init__(self):
        self.client = chromadb.PersistentClient(path="./chroma_db")
        self.collection = self.client.get_or_create_collection(name="company_knowledge")

    def add_documents(self, documents):
        self.collection.upsert(
            ids=[document["id"] for document in documents],
            documents=[document["text"] for document in documents],
            embeddings=[document["embedding"] for document in documents],
            metadatas=[document["metadata"] for document in documents],
        )

    def search(self, embedding_query, top_k=5):
        return self.collection.query(
            query_embeddings=[embedding_query], n_results=top_k
        )

    def get_document_metadata(self, source):
        results = self.collection.get(where={"source": source}, include=["metadatas"])

        if not results["metadatas"]:
            return None

        return results["metadatas"][0]

    def get_document_hash(self, source):
        metadata = self.get_document_metadata(source)

        if metadata is None:
            return None

        return metadata.get("file_hash")

    def get_chunking_version(self, source):
        metadata = self.get_document_metadata(source)

        if metadata is None:
            return None

        return metadata.get("chunking_version")

    def delete_documents(self, source):
        self.collection.delete(where={"source": source})
