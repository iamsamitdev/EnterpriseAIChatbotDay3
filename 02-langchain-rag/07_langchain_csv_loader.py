from langchain_community.document_loaders import CSVLoader

# 1. ระบุตำแหน่งไฟล์
csv_file = "data/products.csv"

# 2. โหลดไฟล์ CSV (ระบุ encoding='utf-8' เพื่อให้อ่านภาษาไทยออก)
print(f"📊 กำลังอ่านไฟล์: {csv_file}...")
try:
    loader = CSVLoader(file_path=csv_file, encoding="utf-8")
    docs = loader.load()

    # 3. แสดงผล
    print(f"✅ โหลดเสร็จแล้ว! ได้ทั้งหมด {len(docs)} รายการ (แถว)\n")

    for i, doc in enumerate(docs):
        print(f"--- รายการที่ {i+1} ---")
        print(doc.page_content)
        print("-" * 30)

except RuntimeError as e:
    print(f"❌ Error: ยังคงอ่านไฟล์ไม่ได้ กรุณาเช็คว่าไฟล์เซฟเป็น UTF-8 หรือยัง")
    print(e)