import os
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_qdrant import QdrantVectorStore
from qdrant_client import QdrantClient
from qdrant_client.http import models

# --- ⚙️ 1. Configuration (ตั้งค่าการเชื่อมต่อ) ---
# TEI Server (Embedding)
EMBEDDING_URL = "http://147.182.145.101:8081"

# Qdrant Server (Vector DB)
QDRANT_URL = "http://147.182.145.101:6333"
QDRANT_API_KEY = "ca0a9feebc24ee1915d7bc1b585627efb9bb30ffebfd34ea8a352522d250614b"
COLLECTION_NAME = "samit_documents_base"

# ไฟล์ PDF เป้าหมาย (เปลี่ยนชื่อไฟล์ตามที่คุณมี)
PDF_FILE_PATH = "data/sample_th.pdf" 


# --- 🚀 2. Load PDF (อ่านไฟล์) ---
print(f"📖 1. กำลังอ่านไฟล์ PDF: {PDF_FILE_PATH}...")

if not os.path.exists(PDF_FILE_PATH):
    print(f"❌ Error: ไม่พบไฟล์ {PDF_FILE_PATH} กรุณาสร้างโฟลเดอร์ data และใส่ไฟล์ pdf ก่อน")
    exit()

loader = PyPDFLoader(PDF_FILE_PATH)
raw_docs = loader.load()
print(f"   ✅ อ่านเสร็จแล้ว! จำนวนหน้าทั้งหมด: {len(raw_docs)} หน้า")


# --- 🔪 3. Split Text (หั่นข้อความ) ---
print(f"✂️  2. กำลังหั่นข้อความ (Chunking)...")

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,    # ขนาดก้อนข้อความ (ตัวอักษร)
    chunk_overlap=50,  # ให้ซ้อนทับกันนิดหน่อย กันใจความขาด
    separators=["\n\n", "\n", " ", ""] # ลำดับการตัด (ย่อหน้า -> บรรทัด -> วรรค)
)

chunks = text_splitter.split_documents(raw_docs)
print(f"   ✅ หั่นเสร็จแล้ว! ได้ทั้งหมด: {len(chunks)} ชิ้น (Chunks)")


# --- 🧠 4. Setup Embeddings & Qdrant Client ---
print(f"🔌 3. กำลังเชื่อมต่อ Server...")

# 4.1 เตรียมตัวแปลง Vector (เรียกไปที่ TEI Docker)
embeddings = HuggingFaceEndpointEmbeddings(
    model=EMBEDDING_URL,
    huggingfacehub_api_token="dummy_token"
)

# 4.2 เตรียม Client สำหรับจัดการ Database
client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)

# (Optional) ลบ Collection เดิมทิ้งก่อน เพื่อให้เริ่มใหม่แบบสะอาดๆ
if client.collection_exists(COLLECTION_NAME):
    print(f"   ⚠️  พบ Collection '{COLLECTION_NAME}' เดิม ลบเพื่อสร้างใหม่...")
    client.delete_collection(COLLECTION_NAME)

# สร้าง Collection ใหม่
client.create_collection(
    collection_name=COLLECTION_NAME,
    vectors_config=models.VectorParams(size=1024, distance=models.Distance.COSINE),
)


# --- 💾 5. Embed & Store (บันทึกลงฐานข้อมูล) ---
print(f"🚀 4. กำลังแปลงเป็น Vector และบันทึกลง Qdrant...")

# ขั้นตอนนี้จะทำทั้ง Embed และ Upload ในคำสั่งเดียว
vector_store = QdrantVectorStore.from_documents(
    documents=chunks,
    embedding=embeddings,
    url=QDRANT_URL,
    api_key=QDRANT_API_KEY,
    collection_name=COLLECTION_NAME
)

print(f"   ✅ บันทึกข้อมูลเรียบร้อย! พร้อมใช้งาน")


# --- 🔍 6. Test Search (ทดสอบค้นหาทันที) ---
print(f"\n🔎 5. ทดสอบค้นหาข้อมูล...")
query = "สรุปใจความสำคัญของเอกสารนี้คืออะไร" # ลองเปลี่ยนคำถามดูได้ตรงนี้
results = vector_store.similarity_search(query, k=2)

for i, res in enumerate(results):
    print(f"\n--- ผลลัพธ์ที่ {i+1} ---")
    # print(f"เนื้อหา: {res.page_content[:200]}...") # เรียกแค่ 200 ตัวแรก
    print(f"เนื้อหาเต็ม:\n{res.page_content}") 
    print(f"หน้า: {res.metadata.get('page', 'N/A')}")