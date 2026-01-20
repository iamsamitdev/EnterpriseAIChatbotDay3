from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
from langchain_core.output_parsers import StrOutputParser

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

# สร้าง Prompt Template
prompt = ChatPromptTemplate.from_template("ขอ 3 เมนูอาหารไทยทำง่าย ที่ใช้วัตถุดิบเป็น: {ingredient}")

# แปลง Output เป็น String ทันที
parser = StrOutputParser()

# ต่อ Chain ด้วย LCEL (Pipe Syntax)
# LCEL = LangChain Expression Language
chain = prompt | llm | parser

# รัน Chain
result = chain.invoke({"ingredient": "ไข่ไก่"})

print("ผลลัพธ์:\n", result)