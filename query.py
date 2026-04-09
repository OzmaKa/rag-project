from dotenv import load_dotenv
import cohere
import os
import chromadb

load_dotenv()
api_key = os.getenv("COHERE_API_KEY")

# initialize the Cohere client
co = cohere.ClientV2(api_key)

# call the embed API.
query = input("Ask a question: ")
response = co.embed(
    model="embed-english-v3.0",
    input_type='search_query',
    texts=[query]
)

# chroma query
client = chromadb.PersistentClient(path="./chroma_db")
collection = client.get_or_create_collection(name="documents")

question_embedding = response.embeddings.float_[0]
results = collection.query(
    query_embeddings=[question_embedding],
    n_results=3
)

print("Top matching chunks:")
for doc in results['documents'][0]:
    print("---")
    print(doc)
    
    
# build context from retrieved chunks
context = "\n\n".join(results['documents'][0])

# send to Cohere to generate answer
answer = co.chat(
    model="command-r-plus-08-2024",
    messages=[
        {
            "role": "system",
            "content": """You are a helpful assistant. 
Answer the user's question using ONLY the provided context.
If the answer is not in the context, say "I don't have that information."
Never make up information."""
        },
        {
            "role": "user",
            "content": f"""Context:
{context}

Question: {query}"""
        }
    ]
)

print("\nAnswer:")
print(answer.message.content[0].text)