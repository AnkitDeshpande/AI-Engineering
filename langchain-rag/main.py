
from langchain_chroma import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain_core.output_parsers import StrOutputParser
from langchain_core.prompts import ChatPromptTemplate
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. Load PDF
loader = PyPDFLoader("data/company.pdf")
documents = loader.load()

# 2. Split documents
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=300,
    chunk_overlap=50
)
chunks = text_splitter.split_documents(documents)

# 3. Initialize embeddings
embeddings = OllamaEmbeddings(model="nomic-embed-text")

# 4. Initialize ChromaDB
vector_store = Chroma(
    embedding_function=embeddings,
    persist_directory="./chromadb",
    collection_name="technova_company"
)

vector_store.delete_collection()

vector_store = Chroma.from_documents(
    documents=chunks,
    embedding=embeddings,
    collection_name="technova_company",
    persist_directory="./chromadb"
)

# 5. Create retriever
retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)

# 6. Initialize prompt
prompt = ChatPromptTemplate.from_template("""
You are a company information assistant.

Use the following context to answer the question.

If the answer is present in the context, provide it directly.
Do not say you don't know when the information is available.

Context:
{context}

Question:
{question}

Answer:
""")

# 7. Initialize LLM
llm = ChatOllama(
    model="gemma3:1b",
    temperature=0
)

# 8. Initialize output parser
output_parser = StrOutputParser()

# 9. Format documents
def format_documents(documents):
    return "\n\n".join(
        document.page_content.replace("\x7f", "-")
        for document in documents
    )

# 10. Build LCEL RAG chain
rag_chain = (
    {
        "context": retriever | format_documents,
        "question": lambda question: question
    }
    | prompt
    | llm
    | output_parser
)

# 11. Execute RAG chain
question = "What databases does TechNova use?"

response = rag_chain.invoke(question)

print("\nQuestion:", question)
print("\nAnswer:", response)
