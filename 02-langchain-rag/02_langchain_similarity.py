from langchain_huggingface import HuggingFaceEndpointEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# 1. Setup
embeddings = HuggingFaceEndpointEmbeddings(
    model="http://147.182.145.101:8081",
    huggingfacehub_api_token="dummy_token"
)

# 2. ข้อมูลตัวอย่าง
sentences = [
    "ฉันชอบกินข้าวมันไก่",      # ประโยคหลัก
    "ข้าวมันไก่อร่อยมาก",        # ความหมายใกล้เคียง (Semantic Similar)
    "วันนี้อากาศร้อนจังเลย",     # ความหมายไปคนละเรื่อง
    "I love chicken rice"      # ภาษาอังกฤษแต่ความหมายเดียวกัน
]

# 3. แปลงทุกประโยคเป็น Vector
print("⏳ กำลัง Embed ข้อมูล...")
vectors = embeddings.embed_documents(sentences)

# 4. คำนวณความเหมือน (เปรียบเทียบประโยคแรก กับประโยคที่เหลือ)
# ผลลัพธ์จะเป็นตัวเลข 0 ถึง 1 (ยิ่งใกล้ 1 แปลว่ายิ่งเหมือน)
main_vector = np.array([vectors[0]])
comparison_vectors = np.array(vectors[1:])

scores = cosine_similarity(main_vector, comparison_vectors)[0]

print(f"\nประโยคหลัก: '{sentences[0]}'")
print("-" * 50)

for i, score in enumerate(scores):
    print(f"เทียบกับ: '{sentences[i+1]}' \t-> ความเหมือน: {score:.4f}")

