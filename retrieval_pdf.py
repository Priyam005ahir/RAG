
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_mongodb import MongoDBAtlasVectorSearch
from pymongo import MongoClient

client = MongoClient("", tlsAllowInvalidCertificates = True)
api_key = ""

db = client["LDRPRag"]
collection = db["pdftDoc"]

embedding = OpenAIEmbeddings(api_key=api_key)

vector_store = MongoDBAtlasVectorSearch(
    collection=collection,
    embedding=embedding,
    index_name="pdf_index",
    embedding_key="embedding",
    text_key="text"
)

query = "Who  is Gautam shah?"

ans = vector_store.similarity_search(
    query=query,
    k=3
)

print("Retrieved Documents:")

for doc in ans:
    print(doc.page_content)

context = " ".join(
    doc.page_content for doc in ans
)

prompt = f"""
Answer using the following context only.
If the answer is not found, say you don't know.

Context:
{context}

Question:
{query}
"""

llm = ChatOpenAI(
    model="gpt-4.1-mini",
    api_key=api_key
)

response = llm.invoke(prompt)
print("\nFinal Answer:")
print(response.content)

client.close()
