from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models
from langchain_core.documents import Document


# 1. Setup Embeddings
embeddings = HuggingFaceEndpointEmbeddings(
    model="http://147.182.145.101:8081",
    huggingfacehub_api_token="dummy_token"
)

# 2. Setup Qdrant Client (เชื่อมต่อไปที่ Docker ของคุณ)
url = "http://147.182.145.101:6333"
api_key = "ca0a9feebc24ee1915d7bc1b585627efb9bb30ffebfd34ea8a352522d250614b" # Key ของคุณ

client = QdrantClient(url=url, api_key=api_key)

# สร้าง Collection ใหม่ (ถ้ามีแล้วจะลบทิ้งสร้างใหม่ เพื่อทดสอบ)
collection_name = "samit_knowledge_base"
if client.collection_exists(collection_name):
    client.delete_collection(collection_name)
    
client.create_collection(
    collection_name=collection_name,
    vectors_config=models.VectorParams(size=1024, distance=models.Distance.COSINE),
)

# 3. เตรียมข้อมูล (Documents)
docs = [
    Document(page_content="vLLM คือ Library สำหรับรันโมเดลภาษาขนาดใหญ่ที่มีความเร็วสูง", metadata={"category": "AI Tools"}),
    Document(page_content="Qdrant เป็น Vector Database ที่เขียนด้วยภาษา Rust", metadata={"category": "Database"}),
    Document(page_content="ผัดกะเพราเป็นอาหารยอดนิยมของคนไทย", metadata={"category": "Food"}),
]

# 4. บันทึกลง Qdrant (Embed + Upload)
print("🚀 กำลังส่งข้อมูลเข้า Qdrant...")
vector_store = QdrantVectorStore.from_documents(
    documents=docs,
    embedding=embeddings,
    url=url,
    api_key=api_key,
    collection_name=collection_name
)

print("✅ บันทึกข้อมูลเรียบร้อย!")