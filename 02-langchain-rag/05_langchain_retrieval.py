from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_qdrant import QdrantVectorStore

# 1. Setup
embeddings = HuggingFaceEndpointEmbeddings(
    model="http://147.182.145.101:8081",
    huggingfacehub_api_token="dummy_token"
)

url = "http://147.182.145.101:6333"
api_key = "ca0a9feebc24ee1915d7bc1b585627efb9bb30ffebfd34ea8a352522d250614b"
collection_name = "samit_knowledge_base"

# 2. เชื่อมต่อ Vector Store ที่มีอยู่แล้ว
vector_store = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    collection_name=collection_name,
    url=url,
    api_key=api_key
)

# 3. ลองค้นหา (Query)
# ลองถามด้วยคำที่ไม่ตรงกับข้อมูลเป๊ะๆ เพื่อดูความฉลาด
query = "เครื่องมือเก็บข้อมูลเวกเตอร์มีอะไรบ้าง" 

print(f"🔎 คำถาม: {query}")
print("-" * 50)

# k=1 คือขอคำตอบที่ใกล้เคียงที่สุด 1 อันดับ
results = vector_store.similarity_search(query, k=2)

for res in results:
    print(f"เนื้อหาที่เจอ: {res.page_content}")
    print(f"Metadata: {res.metadata}")
    print("-" * 30)