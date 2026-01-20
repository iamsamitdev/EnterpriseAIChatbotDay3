from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain.memory import ConversationBufferMemory

# เชื่อมต่อ vLLM เหมือน OpenAI แต่เปลี่ยน base_url
llm = ChatOpenAI(
    # base_url="http://localhost:8000/v1", # รัน vLLM บนเครื่องตัวเอง
    # base_url="https://new-paths-rest.loca.lt/v1", # Google Colab ใช้ localtunnel
    base_url="http://143.198.42.119:8000/v1", # ใช้ vLLM public server
    # api_key="EMPTY",  # vLLM ไม่ตรวจ key
    api_key="your_vllm_secret_key",# ถ้ามีการตั้งค่า key ไว้
    model="Qwen/Qwen2.5-1.5B-Instruct",
    temperature=0.7 # ค่าความคิดสร้างสรรค์ (0-1 ค่ามากคิดเยอะขึ้น หลอนขึ้น halucination หลายขึ้นเด้อ)
)

# สร้างหน่วยความจำแบบบัฟเฟอร์
memory = ConversationBufferMemory()

# สร้าง Prompt Template
prompt = ChatPromptTemplate.from_template(
    "นี่คือบทสนทนาก่อนหน้านี้: {history}\n"
    "ตอนนี้ผู้ใช้ถามว่า: {user_input}\n"
    "ตอบกลับอย่างเหมาะสม"
)

# สร้าง Custom function เพื่อรัน Chain พร้อมหน่วยความจำ
def chat_with_memory(user_input: str) -> str:
    # โหลดประวัติจาก Memory
    history = memory.load_memory_variables({})["history"]
    
    # ส่งประวัติ + คำถามใหม่ไปให้ AI
    filled_prompt = prompt.invoke({"history": history, "user_input": user_input})
    response = llm.invoke(filled_prompt)
    
    # บันทึกคำถามและคำตอบลง Memory
    memory.save_context({"input": user_input}, {"output": response.content})
    
    return response.content


# ตัวอย่างการสนทนา
# 1. ให้ข้อมูล (Input)
print(f"User: ฉันชื่อสามิตร นะ จำไว้ด้วย")
print(f"AI: {chat_with_memory('ฉันชื่อสามิตร นะ จำไว้ด้วย')}")
print("-" * 20)

# 2. ชวนคุยเรื่องอื่นเพื่อเบี่ยงเบนความสนใจ (Input)
print(f"User: 1 + 1 เท่ากับเท่าไหร่")
print(f"AI: {chat_with_memory('1 + 1 เท่ากับเท่าไหร่')}")
print("-" * 20)

# 3. ถามกลับเพื่อทดสอบความจำ (Test)
print(f"User: เมื่อกี้ฉันบอกว่าฉันชื่ออะไรนะ ?")
response = chat_with_memory("เมื่อกี้ฉันบอกว่าฉันชื่ออะไรนะ ?")
print(f"AI: {response}")

# แอบดูสิ่งที่อยู่ในสมอง AI ตอนนี้
print("\n=== สิ่งที่อยู่ใน Memory ===")
print(memory.buffer) 
print("==========================")