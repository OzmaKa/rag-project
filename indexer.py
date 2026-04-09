from dotenv import load_dotenv
import cohere
import chromadb
import os

# load environment variables from .env file

load_dotenv()
api_key = os.getenv("COHERE_API_KEY")

# read the sample document and split it into chunks

with open("documents/sample.txt", "r") as f:
    text = f.read()

chunks = text.split("\n\n")
chunks = [ chunk.strip() for chunk in chunks if chunk.strip()]

print(f"Total chunks: {len(chunks)}")

# initialize the Cohere client
co = cohere.ClientV2(api_key)

# call the embed API.
response = co.embed(
    model="embed-english-v3.0",
    input_type='search_document',
    texts=chunks
)

# print(f"Embedding response: {response}")

embeddings = response.embeddings.float_
print(f"Number of embeddings: {len(embeddings)}")
print(f"Vector size: {len(embeddings[0])}")

# initialize the ChromaDB client and create a collection

client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection("documents")

client.delete_collection("documents")
collection = client.create_collection("documents")

# add the chunks and their embeddings to the collection

collection.add(
    ids=[f"chunk_{i}" for i in range(len(chunks))],
    embeddings=embeddings,
    documents=chunks
)