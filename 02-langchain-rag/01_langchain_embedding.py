from langchain_huggingface import HuggingFaceEndpointEmbeddings

# 1. เชื่อมต่อ Server (เป็นยิงไปที่ URL)
embeddings = HuggingFaceEndpointEmbeddings(
    # ใส่ URL ของ Docker TEI ที่รันอยู่ (ไม่ต้องเติม /embed ต่อท้าย Library จัดการให้)
    model="http://147.182.145.101:8081",
    
    # ใส่ Token อะไรก็ได้ (Local TEI ปกติไม่เช็ค แต่ Library อาจบังคับให้ใส่)
    huggingfacehub_api_token="dummy_token" 
)

# 2. สร้าง Embedding
text = "สวัสดีครับ นี่คือการทดสอบ Embedding ด้วย LangChain"
vector = embeddings.embed_query(text)

# 3. แสดงผลลัพธ์
# ลองปริ้นท์ความยาวของ Vector
print(f"✅ เชื่อมต่อสำเร็จ! ได้ Vector ความยาว: {len(vector)}")

# ลองปริ้นท์ตัวอย่าง 5 ตัวแรก ของ Vector
print(f"ตัวอย่างข้อมูล: {vector[:5]}")