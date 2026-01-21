from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. ข้อความยาวๆ (สมมติว่าเป็นบทความ)
long_text = """
ปัญญาประดิษฐ์ หรือ AI คือศาสตร์แขนงหนึ่งของวิทยาการคอมพิวเตอร์ที่เกี่ยวข้องกับวิธีการทำให้คอมพิวเตอร์มีความสามารถคล้ายมนุษย์หรือเลียนแบบพฤติกรรมมนุษย์โดยเฉพาะความสามารถในการคิดวิเคราะห์ การเรียนรู้ การใช้เหตุผล และการตัดสินใจ AI ถูกนำมาประยุกต์ใช้ในหลายด้าน เช่น การแพทย์ การเงิน และการขนส่ง
"""

# 2. ตั้งค่าตัวหั่น (Chunker)
# chunk_size: ขนาดของแต่ละก้อน (ตัวอักษร)
# chunk_overlap: ให้ซ้อนทับกันนิดหน่อยเพื่อไม่ให้ใจความขาดตอน
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20,
    separators=["\n", " ", ""] # พยายามตัดที่ย่อหน้า หรือช่องว่างก่อน
)

# 3. เริ่มหั่น
chunks = text_splitter.create_documents([long_text])

print(f"✅ หั่นได้ทั้งหมด: {len(chunks)} ชิ้น\n")
for i, chunk in enumerate(chunks):
    print(f"Chunk {i+1}: {chunk.page_content}")
    print("-" * 30)