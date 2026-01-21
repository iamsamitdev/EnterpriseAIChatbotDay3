from langchain_community.document_loaders import PyPDFLoader
import os

# 1. ระบุตำแหน่งไฟล์ PDF (คุณต้องมีไฟล์ PDF จริงๆ วางไว้คู่กับไฟล์นี้)
# สมมติชื่อไฟล์ "sample_en.pdf"
pdf_path = "data/sample_th.pdf"

# เช็คว่าไฟล์มีอยู่จริงไหม
if not os.path.exists(pdf_path):
    print(f"⚠️ ไม่เจอไฟล์ {pdf_path} กรุณาหาไฟล์ PDF มาวางไว้ก่อน!")
    exit()

# 2. โหลดไฟล์
print(f"📖 กำลังอ่านไฟล์: {pdf_path}...")
loader = PyPDFLoader(pdf_path)
docs = loader.load()

# 3. แสดงผล
print(f"✅ โหลดเสร็จแล้ว! ได้ทั้งหมด {len(docs)} หน้า\n")

# ลองดูเนื้อหาหน้าแรก
first_page = docs[0]
print(f"--- เนื้อหาหน้า 1 (Metadata: {first_page.metadata}) ---")
print(first_page.page_content[:500]) # ปริ้นท์แค่ 500 ตัวอักษรแรก
print("...")