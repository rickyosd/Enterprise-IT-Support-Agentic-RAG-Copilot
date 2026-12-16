import time

from langchain_pinecone import PineconeEmbeddings, PineconeVectorStore
from pinecone import Pinecone, ServerlessSpec

from app.core.config import get_settings

settings = get_settings()

DIMENSION = 1024

_embeddings = None
_vectorstore = None


def get_embeddings():
    global _embeddings
    if _embeddings is None:
        _embeddings = PineconeEmbeddings(
            model="multilingual-e5-large",
            pinecone_api_key=settings.pinecone_api_key,
        )
    return _embeddings


def ensure_index():
    if not settings.pinecone_api_key:
        raise RuntimeError("PINECONE_API_KEY is missing")

    pc = Pinecone(api_key=settings.pinecone_api_key)
    name = settings.pinecone_index_name

    if name in [x["name"] for x in pc.list_indexes()]:
        if pc.describe_index(name).dimension != DIMENSION:
            pc.delete_index(name=name)
            while name in [x["name"] for x in pc.list_indexes()]:
                time.sleep(1)

    if name not in [x["name"] for x in pc.list_indexes()]:
        pc.create_index(
            name=name,
            dimension=DIMENSION,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1"),
        )
        while not pc.describe_index(name).status["ready"]:
            time.sleep(1)

    return pc.Index(name)


def get_vectorstore():
    global _vectorstore
    if _vectorstore is None:
        _vectorstore = PineconeVectorStore(
            index=ensure_index(),
            embedding=get_embeddings(),
            namespace=settings.pinecone_namespace,
        )
    return _vectorstore


def get_retriever():
    return get_vectorstore().as_retriever(search_kwargs={"k": settings.top_k})


def add_documents(chunks):
    return get_vectorstore().add_documents(chunks)