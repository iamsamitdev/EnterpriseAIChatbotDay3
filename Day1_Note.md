## AI Chatbot On-Premise with LangGraph and vLLM - Day 1

### Download Trainging Document

[Click here to download the training document](https://bit.ly/ai-chatbot-python)

### 📋 Content

1. [Setup Tools and Resources](Setup-Tools-and-Resources)
2. [On-Premise AI Overview Cloud vs Local](On-Premise-AI-Overview-Cloud-vs-Local)
3. [vLLM Introduction](vLLM-Introduction)
4. [Setup vLLM on Linux](#Setup-vllm-on-linux)
5. [Setup vLLM on Windows](#Setup-vllm-on-windows)
6. [Setup vLLM on MacOS](#Setup-vllm-on-macos)
7. [Setup vLLM on Google Colab](#Setup-vllm-on-google-colab)

### คู่มือปูพื้นฐาน Local AI Infrastructure และ vLLM
บทเรียนนี้จะพาคุณเปลี่ยนจากการเรียกใช้ API ของคนอื่น (เช่น OpenAI, Gemini) มาสู่การสร้าง Private AI Server ของตัวเอง ซึ่งเป็นทักษะที่องค์กรสมัยใหม่ต้องการมากที่สุดในขณะนี้

### วัตถุประสงค์
- เข้าใจข้อดีข้อเสียของการใช้ AI บน Cloud vs Local
- ตั้งค่า Local Environment สำหรับรัน AI Model
- รัน AI Model บนเครื่องตัวเองด้วย vLLM
- ทดลองสร้าง AI Chatbot ง่ายๆ ด้วย LangGraph

### 1. Setup Tools and Resources - การติดตั้งเครื่องมือและทรัพยากร
#### 1.1 Tools and Editors Required
- Visual Studio Code
- Python 3.10 ขึ้นไป
- UV 0.9.x ขึ้นไป
- Docker Desktop
- Git
- Postman (Optional)

#### 1.2 Verify Tools and Environment on Windows / Mac OS / Linux
Open terminal or command prompt and run the following commands to verify the installations:

#### Visual Studio Code
```bash
code --version
```

#### Python
```bash
python --version
```

#### UV
```bash
uv --version
```
#### Docker
```bash
docker --version
docker compose version
docker info
```

#### Git
```bash
git --version
```

---

### 2. On-Premise AI Overview Cloud vs Local
บทเรียนนี้จะพาคุณเปลี่ยนจากการเรียกใช้ API ของคนอื่น (เช่น OpenAI, Gemini) มาสู่การสร้าง Private AI Server ของตัวเอง ซึ่งเป็นทักษะที่องค์กรสมัยใหม่ต้องการมากที่สุดในขณะนี้

#### 2.1 On-Premise AI Overview: Cloud vs. Local
ก่อนจะเริ่มลงมือทำ ต้องเข้าใจก่อนว่าทำไมเราถึงต้องย้ายกลับมาทำเอง (On-Premise) ทั้งที่ Cloud สะดวกสบาย

**ความแตกต่าง (Comparison) ระหว่าง Cloud AI กับ Local AI มีดังนี้:**

| หัวข้อ | Cloud AI (เช่น ChatGPT, Claude) | Local AI / On-Premise |
| :--- | :--- | :--- |
| Data Privacy | ข้อมูลถูกส่งออกไปยังเซิร์ฟเวอร์ผู้ให้บริการ | ข้อมูลไม่เคยออกจากองค์กร (100% Privacy) |
| Cost | จ่ายตามปริมาณการใช้ (Per Token) | จ่ายค่า Hardware ครั้งเดียว (CapEx) + ค่าไฟ |
| Latency | ขึ้นอยู่กับอินเทอร์เน็ตและความหนาแน่นของระบบ | เร็วมาก (Low Latency) เพราะรันในวง LAN |
| Control | ควบคุม Model ไม่ได้ (เขาอัปเดต เราต้องเปลี่ยนตาม) | เลือกเวอร์ชัน Model ได้อิสระ ปรับจูนได้เอง |

**ทำไมองค์กรถึงต้องการ? (The "Why")**
ปัจจัยหลักคือ Data Sovereignty (อธิปไตยของข้อมูล): ข้อมูลทางการเงิน, ข้อมูลผู้ป่วย, หรือความลับทางการค้า ไม่สามารถส่งไปประมวลผลบน Public Cloud ได้ การมี Local Infrastructure จึงเป็นทางออกเดียว

---

### 3. vLLM Introduction - รู้จัก vLLM: หัวใจสำคัญของความเร็ว

> vLLM ย่อมาจาก "Virtual Large Language Model" เป็นซอฟต์แวร์ที่ช่วยให้เรารัน LLMs ขนาดใหญ่ได้อย่างมีประสิทธิภาพบนฮาร์ดแวร์ที่มีอยู่

เมื่อเรามี Hardware แล้ว เราต้องการ Software เพื่อ "รัน" โมเดล (Inference Engine) ในอดีตการรันโมเดลช้าและกินแรมมาก จนกระทั่งการมาถึงของ **vLLM** ซึ่งเป็น Inference Engine ที่ออกแบบมาเพื่อรัน Large Language Models (LLMs) ได้อย่างรวดเร็วและมีประสิทธิภาพ

**vLLM คืออะไร?**
vLLM คือ Library สำหรับรัน LLM ที่ได้รับความนิยมสูงสุดในปัจจุบัน ด้วยจุดเด่นคือ High Throughput (รองรับคนใช้งานพร้อมกันได้เยอะ) และ Memory Efficient (จัดการแรมได้ดี)

**ความลับของความเร็ว: PagedAttention**
ปัญหาคอขวดของการรัน LLM คือหน่วยความจำที่เรียกว่า KV Cache (Key-Value Cache) ซึ่งปกติจะจองพื้นที่แบบต่อเนื่องและเผื่อไว้เกินความจำเป็น ทำให้แรมเต็มเร็ว

**PagedAttention** ของ vLLM แก้ปัญหานี้โดยเลียนแบบการทำงานของ Virtual Memory ในระบบปฏิบัติการ (OS):
- แบ่ง KV Cache ออกเป็นบล็อกย่อยๆ (Pages)
- บล็อกเหล่านี้ไม่ต้องอยู่ติดกันในหน่วยความจำ (Non-contiguous)
- ทำให้ไม่มีการจองที่ดินเปล่าทิ้งไว้ (Fragmentation) ส่งผลให้รัน Batch Size ได้ใหญ่ขึ้น

---

### สร้างโฟลเดอร์สำหรับหลักสูตรนี้
```bash
mkdir EnterpriseAIChatbot
cd EnterpriseAIChatbot
```

### 4. ติดตั้ง vLLM บน Linux

> การติดตั้ง vLLM บน Linux (Native) ถือเป็นวิธีที่ "ง่ายและเสถียรที่สุด" เพราะ vLLM ถูกพัฒนาโดยเน้น Linux เป็นบ้านหลัก (First-class citizen) ทำให้ปัญหาน้อยกว่า Windows หรือ Mac มาก

#### 4.1 เตรียมความพร้อม (Prerequisites)
สิ่งสำคัญที่สุดบน Linux คือ Driver การ์ดจอ เปิด Terminal แล้วเช็คก่อนว่าเครื่องมองเห็นการ์ดจอไหม
```bash
nvidia-smi
```
> (SMI ย่อมาจาก System Management Interface)

**ถ้าขึ้นตาราง:** แสดงว่า Driver พร้อมแล้ว ไปขั้นตอนที่ 1.2 ได้เลย

```
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 535.104.05  Driver Version: 535.104.05    CUDA Version: 12.2     |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|                               |                      |               MIG M. |
|===============================+======================+======================|
|   0  Tesla T4            Off  | 00000000:00:04.0 Off |                    0 |
| N/A   34C    P8     9W /  70W |      0MiB / 15109MiB |      0%      Default |
|                               |                      |                  N/A |
+-------------------------------+----------------------+----------------------+
```

**จุดสังเกต:**
- Driver Version: ต้องมีเลขเวอร์ชันขึ้น (เช่น 535.xx)
- GPU Name: ต้องเห็นชื่อการ์ดจอ (เช่น Tesla T4, RTX 3090, A100)
- Memory-Usage: ต้องเห็นปริมาณแรม (ถ้าขึ้น 0MiB / ... แสดงว่ายังว่างอยู่ พร้อมใช้งาน)

**ถ้า Error:** ต้องติดตั้ง Driver ก่อน (สำหรับ Ubuntu):

```bash
sudo apt update
sudo ubuntu-drivers autoinstall
sudo reboot
```
หลังรีบูตเครื่องแล้ว กลับมาเช็คอีกครั้งด้วยคำสั่ง `nvidia-smi`

**เช็คว่า "เครื่องนี้มีการ์ดจอเสียบอยู่จริงไหม?" (Hardware Check)**
```bash
lspci | grep -i nvidia
```
- ถ้าเจอ: จะขึ้นชื่อรุ่นการ์ดจอ (เช่น 00:04.0 3D controller: NVIDIA Corporation...) -> แปลว่าฮาร์ดแวร์อยู่ครบ แค่ขาด Driver
- ถ้าเงียบกริบ (ไม่ขึ้นอะไรเลย): -> แปลว่าเครื่องนี้ ไม่มีการ์ดจอ ครับ (ต้องไปเช็คที่หน้า Console ของ Cloud Provider ว่าเลือก Instance ถูกไหม)

#### 4.2 ติดตั้ง Python 3 และ pip
บน Linux ปกติจะมี Python 3 ติดมา แต่อาจจะยังไม่ได้ตั้งค่าให้เรียกใช้ด้วยคำสั่ง python เฉยๆ หรืออาจจะยังไม่ได้ลงตัวเต็ม
```bash
# อัปเดตรายการ package ก่อน
sudo apt update
# ติดตั้ง Python 3, pip และตัวช่วย map คำสั่ง (ถ้าถามรหัสผ่าน ให้ใส่รหัสตอนเข้า Linux)
sudo apt install python3 python3-pip python-is-python3 -y
```
> เกร็ดความรู้: แพ็กเกจ python-is-python3 จะช่วยให้คุณพิมพ์คำว่า python แล้วเครื่องเข้าใจว่าเป็น python3 ทันที (แก้ปัญหา command not found)

#### 4.3 สร้าง Environment (แนะนำใช้ uv)

```bash
# 1. ติดตั้ง uv (ถ้าเครื่องนี้ยังไม่มี)
curl -LsSf https://astral.sh/uv/install.sh | sh
source $HOME/.cargo/env

# 2. สร้าง Virtual Environment (ใช้ Python 3.12 เสถียรสุดสำหรับ vLLM ปัจจุบัน)
uv venv vllm-env --python 3.12

# 3. Activate Environment
source vllm-env/bin/activate
```

#### 4.4 ติดตั้ง vLLM

```bash
uv pip install vllm
```
> Optional: ถ้าต้องการใช้โมเดลที่ต้องใช้ไลบรารีเสริม เช่น FlashAttention ให้ลงเพิ่มได้ แต่ปกติ vLLM จะดึงตัวที่จำเป็นมาให้แล้ว

```bash
uv pip install vllm[flash_attention]
```

#### 4.5 ทดสอบเรียกใช้งาน

```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --gpu-memory-utilization 0.90 \
  --max-model-len 4096
```
อธิบายคำสั่ง:
- `vllm serve`: คำสั่งเริ่มเซิร์ฟเวอร์ vLLM
- `Qwen/Qwen2.5-1.5B-Instruct`: ชื่อโมเดลที่ต้องการโหลด (เปลี่ยนได้ตามต้องการ)
- `--gpu-memory-utilization 0.90`: กำหนดการใช้หน่วยความจำ GPU สูงสุดที่ 90%
- `--max-model-len 4096`: กำหนดความยาวสูงสุดของโมเดลเป็น 4096 โทเค็น

ข้อสังเกต:
- บน Linux Native คุณสามารถอัด --gpu-memory-utilization ได้ถึง **0.90 - 0.95 (90-95%)** เพราะ Linux จัดการ VRAM ได้ดีกว่า Windows ที่มี Desktop Manager กินแรมจอไปส่วนหนึ่ง

#### 4.6 เรียกใช้งาน API
หลังจากรันคำสั่ง `vllm serve` แล้ว vLLM จะรอรับคำขอที่พอร์ต 8000 โดยค่าเริ่มต้น คุณสามารถทดสอบ API ได้ด้วยคำสั่ง curl ดังนี้:

- `/v1/chat/completions:` ใช้สำหรับ "สนทนา" (Chatbot) -> แนะนำตัวนี้
- `/v1/completions:` ใช้สำหรับ "เติมคำ" (Text Completion)

**ตัวอย่างการเรียกใช้งานแบบ Chat Completion:**

สำหรับ Linux / MacOS Terminal
```bash
curl -X POST "http://localhost:8000/v1/chat/completions" \
     -H "Content-Type: application/json" \
     -d '{
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Explain quantum computing in one sentence."}
            ],
            "max_tokens": 100,
            "temperature": 0.7
         }'
```
สำหรับ Windows PowerShell
```powershell
$headers = @{ "Content-Type" = "application/json" }
$body = @{
    model = "Qwen/Qwen2.5-1.5B-Instruct"
    messages = @(
        @{ role = "system"; content = "You are a helpful assistant." }
        @{ role = "user"; content = "Explain quantum computing in one sentence." }
    )
    max_tokens = 100
    temperature = 0.7
} | ConvertTo-Json
Invoke-RestMethod -Uri "http://localhost:8000/v1/chat/completions" -Method Post -Headers $headers -Body $body
```

สำหรับ Windows Command Prompt
```cmd
curl -X POST "http://localhost:8000/v1/chat/completions" ^
     -H "Content-Type: application/json" ^
     -d "{
            \"model\": \"Qwen/Qwen2.5-1.5B-Instruct\",
            \"messages\": [
                {\"role\": \"system\", \"content\": \"You are a helpful assistant.\"},
                {\"role\": \"user\", \"content\": \"Explain quantum computing in one sentence.\"}
            ],
            \"max_tokens\": 100,
            \"temperature\": 0.7
         }"
```

สำหรับทดสอบผ่าน Postman ให้ตั้งค่า:
- Method: POST
- URL: `http://localhost:8000/v1/chat/completions`
- Headers: `Content-Type: application/json`
- Body (raw, JSON):
```json
{
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain quantum computing in one sentence."}
    ],
    "max_tokens": 100,
    "temperature": 0.7
}
```

**ตัวอย่างการเรียกใช้งานแบบ Text Completion:**

สำหรับ Linux / MacOS Terminal
```bash
curl -X POST "http://localhost:8000/v1/completions" \
     -H "Content-Type: application/json" \
     -d '{
           "model": "Qwen/Qwen2.5-1.5B-Instruct",
           "prompt": "Hello, vLLM!",
           "max_tokens": 50
         }'
```

สำหรับ Windows PowerShell
```powershell
$headers = @{ "Content-Type" = "application/json" }
$body = @{
    model = "Qwen/Qwen2.5-1.5B-Instruct"
    prompt = "Hello, vLLM!"
    max_tokens = 50
} | ConvertTo-Json
Invoke-RestMethod -Uri "http://localhost:8000/v1/completions" -Method Post -Headers $headers -Body $body
```
สำหรับ Windows Command Prompt
```cmd
curl -X POST "http://localhost:8000/v1/completions" ^
     -H "Content-Type: application/json" ^
     -d "{
           \"model\": \"Qwen/Qwen2.5-1.5B-Instruct\",
           \"prompt\": \"Hello, vLLM!\",
           \"max_tokens\": 50
         }"
```

สำหรับทดสอบผ่าน Postman ให้ตั้งค่า:
- Method: POST
- URL: `http://localhost:8000/v1/completions`
- Headers: `Content-Type: application/json`
- Body (raw, JSON):
```json
{
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "prompt": "Hello, vLLM!",
    "max_tokens": 50
}
```
หรือเรียกผ่านหน้า documentation ที่ `http://localhost:8000/docs`

#### 4.7 ปิดเซิร์ฟเวอร์
เมื่อเสร็จสิ้นการทดสอบ สามารถหยุดเซิร์ฟเวอร์ได้โดยการกด `Ctrl + C` ใน Terminal ที่รันคำสั่ง `vllm serve`

---

### 5. ติดตั้ง vLLM บน Windows
> การติดตั้ง vLLM บน Windows อาจเจอปัญหามากกว่าบน Linux เนื่องจาก Windows ไม่ได้ถูกออกแบบมาเพื่อการประมวลผลด้วย GPU เท่า Linux ดังนั้นแนะนำให้ใช้ WSL2 (Windows Subsystem for Linux) เพื่อรัน vLLM บน Windows

#### 5.1 เตรียมความพร้อม (Prerequisites)
สิ่งสำคัญที่สุดบน Windows คือ Driver การ์ดจอ เปิด PowerShell หรือ Command Prompt แล้วเช็คก่อนว่าเครื่องมองเห็นการ์ดจอไหม
```bash
nvidia-smi
```
> (SMI ย่อมาจาก System Management Interface)

**ถ้าขึ้นตาราง:** แสดงว่า Driver พร้อมแล้ว ไปขั้นตอนที่ 2.2 ได้เลย
```
+-----------------------------------------------------------------------------+
| NVIDIA-SMI 535.104.05  Driver Version: 535.104.05    CUDA Version: 12.2     |
|-------------------------------+----------------------+----------------------+
| GPU  Name        Persistence-M| Bus-Id        Disp.A | Volatile Uncorr. ECC |
| Fan  Temp  Perf  Pwr:Usage/Cap|         Memory-Usage | GPU-Util  Compute M. |
|                               |                      |               MIG M. |
|===============================+======================+======================|
|   0  Tesla T4            Off  | 00000000:00:04.0 Off |                    0 |
| N/A   34C    P8     9W /  70W |      0MiB / 15109MiB |      0%      Default |
|                               |                      |                  N/A |
+-------------------------------+----------------------+----------------------+
```
**จุดสังเกต:**
- Driver Version: ต้องมีเลขเวอร์ชันขึ้น (เช่น 535.xx)
- GPU Name: ต้องเห็นชื่อการ์ดจอ (เช่น Tesla T4, RTX 3090, A100)
- Memory-Usage: ต้องเห็นปริมาณแรม (ถ้าขึ้น 0MiB / ... แสดงว่ายังว่างอยู่ พร้อมใช้งาน)

**ถ้า Error:** ต้องติดตั้ง Driver ก่อน (สำหรับ Windows):
1. ดาวน์โหลดและติดตั้ง [NVIDIA Driver](https://www.nvidia.com/Download/index.aspx)
2. รีสตาร์ทเครื่อง

#### 5.2 ติดตั้ง WSL2
เปิด PowerShell ในโหมด Administrator แล้วรันคำสั่ง:
```powershell
wsl --install
```
หลังจากติดตั้งเสร็จ ให้รีสตาร์ทเครื่อง 1 ครั้ง แล้วเปิดโปรแกรม Ubuntu ขึ้นมาเพื่อตั้งค่า Username/Password ให้เรียบร้อย

#### 5.3 อัปเดตและติดตั้ง Python
ใน Ubuntu (WSL) ปกติจะมี Python 3 ติดมา แต่อาจจะยังไม่ได้ตั้งค่าให้เรียกใช้ด้วยคำสั่ง python เฉยๆ หรืออาจจะยังไม่ได้ลงตัวเต็ม
```bash
# อัปเดตรายการ package ก่อน
sudo apt update

# ติดตั้ง Python 3, pip และตัวช่วย map คำสั่ง (ถ้าถามรหัสผ่าน ให้ใส่รหัสตอนเข้า Ubuntu)
sudo apt install python3 python3-pip python-is-python3 -y
```
> เกร็ดความรู้: แพ็กเกจ python-is-python3 จะช่วยให้คุณพิมพ์คำว่า python แล้วเครื่องเข้าใจว่าเป็น python3 ทันที (แก้ปัญหา command not found)

ตรวจสอบว่าใช้งานได้หรือยัง
```bash
python --version
pip --version
# ควรจะขึ้นว่าเป็น Python 3.x.x (เช่น 3.10 หรือ 3.12)
```

#### 5.4 อัปเดตและติดตั้ง Nvidia CUDA Toolkit
```bash
sudo apt update
sudo apt install nvidia-cuda-toolkit -y
```
ตรวจสอบว่าติดตั้งสำเร็จไหม หลังจากลงเสร็จ ให้ลองเช็คเวอร์ชันด้วยคำสั่ง:
```bash
nvcc --version
```
ถ้าขึ้นรายละเอียดเวอร์ชัน (เช่น release 11.x หรือ 12.x) แสดงว่าพร้อมใช้งาน

#### 5.5 ติดตั้ง vLLM (ด้วย uv)
```bash
# 1. ติดตั้ง uv (เครื่องมือจัดการ Python ที่เร็วมาก)
curl -LsSf https://astral.sh/uv/install.sh | sh

# 2. **สำคัญ** โหลดค่า environment ใหม่ (เพื่อให้เรียกใช้ uv ได้)
source $HOME/.cargo/env
# หรือ
source $HOME/.local/bin/env

# 3. สร้างห้องแยกสำหรับโปรเจกต์นี้ (Virtual Environment)
uv venv vllm-env --python 3.12

# 4. เข้าไปในห้องนั้น
source vllm-env/bin/activate

# 5. ติดตั้ง vLLM
uv pip install vllm
```
#### 5.6 ทดสอบเรียกใช้งาน
```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct --gpu-memory-utilization 0.75 --max-model-len 2048 --dtype half
```
อธิบายคำสั่ง:
- `vllm serve`: คำสั่งเริ่มเซิร์ฟเวอร์ vLLM
- `Qwen/Qwen2.5-1.5B-Instruct`: ชื่อโมเดลที่ต้องการโหลด (เปลี่ยนได้ตามต้องการ)
- `--gpu-memory-utilization 0.75`: กำหนดการใช้หน่วยความจำ GPU สูงสุดที่ 75%
- `--max-model-len 2048`: กำหนดความยาวสูงสุดของโมเดลเป็น 2048 โทเค็น
- `--dtype half`: กำหนดชนิดข้อมูลเป็น half precision (ลดการใช้หน่วยความจำ)
ข้อสังเกต:
- บน Windows แนะนำให้ตั้งค่า --gpu-memory-utilization ไม่เกิน **0.75 (75%)** เพราะ Windows มี Desktop Manager ที่กินแรมจอไปส่วนหนึ่ง

#### 5.7 เรียกใช้งาน API
หลังจากรันคำสั่ง `vllm serve` แล้ว vLLM จะรอรับคำขอที่พอร์ต 8000 โดยค่าเริ่มต้น คุณสามารถทดสอบ API ได้ด้วยคำสั่ง 
ให้เปิด PowerShell ใน Windows ธรรมดา แล้วทดสอบยิง API ดู


- `/v1/chat/completions:` ใช้สำหรับ "สนทนา" (Chatbot) -> แนะนำตัวนี้
- `/v1/completions:` ใช้สำหรับ "เติมคำ" (Text Completion)

**ตัวอย่างการเรียกใช้งานแบบ Chat Completion:**

สำหรับ Linux / MacOS Terminal
```bash
curl -X POST "http://localhost:8000/v1/chat/completions" \
     -H "Content-Type: application/json" \
     -d '{
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Explain quantum computing in one sentence."}
            ],
            "max_tokens": 100,
            "temperature": 0.7
         }'
```
สำหรับ Windows PowerShell
```powershell
$headers = @{ "Content-Type" = "application/json" }
$body = @{
    model = "Qwen/Qwen2.5-1.5B-Instruct"
    messages = @(
        @{ role = "system"; content = "You are a helpful assistant." }
        @{ role = "user"; content = "Explain quantum computing in one sentence." }
    )
    max_tokens = 100
    temperature = 0.7
} | ConvertTo-Json
Invoke-RestMethod -Uri "http://localhost:8000/v1/chat/completions" -Method Post -Headers $headers -Body $body
```

สำหรับ Windows Command Prompt
```cmd
curl -X POST "http://localhost:8000/v1/chat/completions" ^
     -H "Content-Type: application/json" ^
     -d "{
            \"model\": \"Qwen/Qwen2.5-1.5B-Instruct\",
            \"messages\": [
                {\"role\": \"system\", \"content\": \"You are a helpful assistant.\"},
                {\"role\": \"user\", \"content\": \"Explain quantum computing in one sentence.\"}
            ],
            \"max_tokens\": 100,
            \"temperature\": 0.7
         }"
```

สำหรับทดสอบผ่าน Postman ให้ตั้งค่า:
- Method: POST
- URL: `http://localhost:8000/v1/chat/completions`
- Headers: `Content-Type: application/json`
- Body (raw, JSON):
```json
{
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain quantum computing in one sentence."}
    ],
    "max_tokens": 100,
    "temperature": 0.7
}
```

**ตัวอย่างการเรียกใช้งานแบบ Text Completion:**

สำหรับ Linux / MacOS Terminal
```bash
curl -X POST "http://localhost:8000/v1/completions" \
     -H "Content-Type: application/json" \
     -d '{
           "model": "Qwen/Qwen2.5-1.5B-Instruct",
           "prompt": "Hello, vLLM!",
           "max_tokens": 50
         }'
```

สำหรับ Windows PowerShell
```powershell
$headers = @{ "Content-Type" = "application/json" }
$body = @{
    model = "Qwen/Qwen2.5-1.5B-Instruct"
    prompt = "Hello, vLLM!"
    max_tokens = 50
} | ConvertTo-Json
Invoke-RestMethod -Uri "http://localhost:8000/v1/completions" -Method Post -Headers $headers -Body $body
```
สำหรับ Windows Command Prompt
```cmd
curl -X POST "http://localhost:8000/v1/completions" ^
     -H "Content-Type: application/json" ^
     -d "{
           \"model\": \"Qwen/Qwen2.5-1.5B-Instruct\",
           \"prompt\": \"Hello, vLLM!\",
           \"max_tokens\": 50
         }"
```

สำหรับทดสอบผ่าน Postman ให้ตั้งค่า:
- Method: POST
- URL: `http://localhost:8000/v1/completions`
- Headers: `Content-Type: application/json`
- Body (raw, JSON):
```json
{
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "prompt": "Hello, vLLM!",
    "max_tokens": 50
}
```
หรือเรียกผ่านหน้า documentation ที่ `http://localhost:8000/docs`

#### 5.8 ปิดเซิร์ฟเวอร์
เมื่อเสร็จสิ้นการทดสอบ สามารถหยุดเซิร์ฟเวอร์ได้โดยการกด `Ctrl + C` ใน Terminal ที่รันคำสั่ง `vllm serve` 

---

### 6. ติดตั้ง vLLM บน MacOS
> การติดตั้ง vLLM บน macOS (Apple Silicon M1/M2/M3/M4) นั้นทำได้ แต่ต้องเข้าใจก่อนว่าสถานะปัจจุบันยังถือเป็น "Experimental Support" (ขั้นทดลอง) ประสิทธิภาพอาจจะไม่เท่า NVIDIA CUDA และฟีเจอร์บางอย่าง (เช่น Quantization แบบ AWQ/GPTQ) อาจยังไม่สมบูรณ์

> ข้อดีคือ Mac ใช้ Unified Memory ทำให้คุณสามารถรันโมเดลขนาดใหญ่มากๆ ได้ (ถ้าเครื่องมี Ram เยอะ) โดยไม่ต้องกังวลเรื่อง VRAM แยกเหมือน PC

#### 6.1 เตรียมความพร้อม (Prerequisites)
บน macOS คุณต้องติดตั้ง Xcode Command Line Tools ก่อน เปิด Terminal แล้วรันคำสั่ง:
```bash
xcode-select --install
```
ทดสอบว่าใช้งานได้หรือยัง
```bash
xcode-select --version
gcc --version
```

#### 6.2 ติดตั้ง Homebrew
ถ้ายังไม่มี Homebrew ให้ติดตั้งด้วยคำสั่ง:
```bash
/bin/bash -c "$(curl -fsSL https://raw.githubusercontent.com/Homebrew/install/HEAD/install.sh)"
```
หลังติดตั้งเสร็จ เช็คว่าใช้งานได้:
```bash
brew --version
```

#### 6.3 ติดตั้ง Python 3 และ pip ผ่าน Homebrew
```bash
brew install python
```
ตรวจสอบว่า Python 3 และ pip ติดตั้งสำเร็จ:
```bash
python3 --version
pip3 --version
```

#### 6.4 ติดตั้ง Build Tools ผ่าน Homebrew
```bash
brew install cmake protobuf rust git wget
```

#### 6.5 Clone Source Code ของ vLLM
```bash
git clone https://github.com/vllm-project/vllm.git
cd vllm
```

#### 6.6 สร้าง Virtual Environment
```bash
# สั่งให้ uv ใช้ Python 3.12 สร้าง venv ใหม่
uv venv --python 3.12
```

#### 6.7 Activate Environment
```bash
# เข้าใช้งาน venv ที่เพิ่งสร้าง
source .venv/bin/activate
```

#### 6.8 ติดตั้ง dependencies สำหรับ build
```bash
# ติดตั้ง dependencies สำหรับ build
uv pip install -r requirements/build.txt

# กำหนดให้ Build สำหรับ Mac (MPS)
export VLLM_TARGET_DEVICE=mps
```

#### 6.9 ติดตั้ง vLLM จาก Source
```bash
# เริ่ม Build และ Install (ขั้นตอนนี้จะนานหน่อยราว 5-10 นาที)
uv pip install -e .
```

#### 6.10 ทดสอบเรียกใช้งาน
```bash
vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --dtype float16 \
  --max-model-len 2048 \
  --gpu-memory-utilization 0.70
```
อธิบายคำสั่ง:
- `vllm serve`: คำสั่งเริ่มเซิร์ฟเวอร์ vLLM
- `Qwen/Qwen2.5-1.5B-Instruct`: ชื่อโมเดลที่ต้องการโหลด (เปลี่ยนได้ตามต้องการ)
- `--dtype float16`: กำหนดชนิดข้อมูลเป็น float16 (half precision)
- `--max-model-len 2048`: กำหนดความยาวสูงสุดของโมเดลเป็น 2048 โทเค็น
- `--gpu-memory-utilization 0.70`: กำหนดการใช้หน่วยความจำ GPU สูงสุดที่ 70%
ข้อสังเกต:
- บน macOS แนะนำให้ตั้งค่า --gpu-memory-utilization ไม่เกิน **0.70 (70%)** เพราะ macOS มี Desktop Manager ที่กินแรมจอไปส่วนหนึ่ง

> ถ้า vLLM บ่นเรื่อง bfloat16 ให้เปลี่ยน --dtype เป็น float16 ตามที่ใส่ไว้ให้ครับ เพราะ Mac บางรุ่นรองรับ bfloat16 ยังไม่สมบูรณ์ใน Torch เก่า

#### 6.11 เรียกใช้งาน API
หลังจากรันคำสั่ง `vllm serve` แล้ว vLLM จะรอรับคำขอที่พอร์ต 8000 โดยค่าเริ่มต้น คุณสามารถทดสอบ API ได้ด้วยคำสั่ง curl ดังนี้:

- `/v1/chat/completions:` ใช้สำหรับ "สนทนา" (Chatbot) -> แนะนำตัวนี้
- `/v1/completions:` ใช้สำหรับ "เติมคำ" (Text Completion)

**ตัวอย่างการเรียกใช้งานแบบ Chat Completion:**

สำหรับ Linux / MacOS Terminal
```bash
curl -X POST "http://localhost:8000/v1/chat/completions" \
     -H "Content-Type: application/json" \
     -d '{
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Explain quantum computing in one sentence."}
            ],
            "max_tokens": 100,
            "temperature": 0.7
         }'
```
สำหรับ Windows PowerShell
```powershell
$headers = @{ "Content-Type" = "application/json" }
$body = @{
    model = "Qwen/Qwen2.5-1.5B-Instruct"
    messages = @(
        @{ role = "system"; content = "You are a helpful assistant." }
        @{ role = "user"; content = "Explain quantum computing in one sentence." }
    )
    max_tokens = 100
    temperature = 0.7
} | ConvertTo-Json
Invoke-RestMethod -Uri "http://localhost:8000/v1/chat/completions" -Method Post -Headers $headers -Body $body
```

สำหรับ Windows Command Prompt
```cmd
curl -X POST "http://localhost:8000/v1/chat/completions" ^
     -H "Content-Type: application/json" ^
     -d "{
            \"model\": \"Qwen/Qwen2.5-1.5B-Instruct\",
            \"messages\": [
                {\"role\": \"system\", \"content\": \"You are a helpful assistant.\"},
                {\"role\": \"user\", \"content\": \"Explain quantum computing in one sentence.\"}
            ],
            \"max_tokens\": 100,
            \"temperature\": 0.7
         }"
```

สำหรับทดสอบผ่าน Postman ให้ตั้งค่า:
- Method: POST
- URL: `http://localhost:8000/v1/chat/completions`
- Headers: `Content-Type: application/json`
- Body (raw, JSON):
```json
{
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain quantum computing in one sentence."}
    ],
    "max_tokens": 100,
    "temperature": 0.7
}
```

**ตัวอย่างการเรียกใช้งานแบบ Text Completion:**

สำหรับ Linux / MacOS Terminal
```bash
curl -X POST "http://localhost:8000/v1/completions" \
     -H "Content-Type: application/json" \
     -d '{
           "model": "Qwen/Qwen2.5-1.5B-Instruct",
           "prompt": "Hello, vLLM!",
           "max_tokens": 50
         }'
```

สำหรับ Windows PowerShell
```powershell
$headers = @{ "Content-Type" = "application/json" }
$body = @{
    model = "Qwen/Qwen2.5-1.5B-Instruct"
    prompt = "Hello, vLLM!"
    max_tokens = 50
} | ConvertTo-Json
Invoke-RestMethod -Uri "http://localhost:8000/v1/completions" -Method Post -Headers $headers -Body $body
```
สำหรับ Windows Command Prompt
```cmd
curl -X POST "http://localhost:8000/v1/completions" ^
     -H "Content-Type: application/json" ^
     -d "{
           \"model\": \"Qwen/Qwen2.5-1.5B-Instruct\",
           \"prompt\": \"Hello, vLLM!\",
           \"max_tokens\": 50
         }"
```

สำหรับทดสอบผ่าน Postman ให้ตั้งค่า:
- Method: POST
- URL: `http://localhost:8000/v1/completions`
- Headers: `Content-Type: application/json`
- Body (raw, JSON):
```json
{
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "prompt": "Hello, vLLM!",
    "max_tokens": 50
}
```
หรือเรียกผ่านหน้า documentation ที่ `http://localhost:8000/docs`

#### 6.12 ปิดเซิร์ฟเวอร์
เมื่อเสร็จสิ้นการทดสอบ สามารถหยุดเซิร์ฟเวอร์ได้โดยการกด `Ctrl + C` ใน Terminal ที่รันคำสั่ง `vllm serve`

---

### 7. ติดตั้ง vLLM บน Google Colab
> การติดตั้ง vLLM บน Google Colab เป็นวิธีที่ง่ายและรวดเร็วสำหรับการทดสอบและพัฒนาโมเดลขนาดเล็กถึงกลาง โดยไม่ต้องกังวลเรื่องการตั้งค่าสภาพแวดล้อมบนเครื่องของคุณเอง

#### 7.1 เปิด Google Colab
ไปที่ [Google Colab](https://colab.research.google.com/) และสร้างโน้ตบุ๊กใหม่

#### 7.2 ตั้งค่า Runtime
ไปที่เมนู "Runtime" > "Change runtime type" แล้วเลือก "GPU" (T4 GPU มักจะเป็นตัวเลือกที่ดีสำหรับ vLLM) ส่วน v5e-1 TPU (Tensor Processing Unit) เป็นชิป AI Accelerator ที่ Google ผลิตเอง (ASIC) ออกแบบมาเพื่องาน Matrix Math (คณิตศาสตร์ AI) โดยเฉพาะ

#### 7.3 ติดตั้ง vLLM
ในเซลล์แรกของโน้ตบุ๊ก ให้รันคำสั่งต่อไปนี้เพื่อติดตั้ง vLLM:
```python
!pip install vllm
```
หลังจากติดตั้งเสร็จแล้ว ทดสอบเช็คเวอร์ชัน:
```python
!vllm --version
```
และเช็คว่า GPU พร้อมใช้งาน:
```python
!nvidia-smi
```

#### 7.4 รัน vLLM Server
ในเซลล์ถัดไป ให้รันคำสั่งต่อไปนี้เพื่อเริ่ม vLLM Server:
```python
# ใช้ nohup เพื่อรัน vLLM แบบ Background และเก็บ Log ไว้ในไฟล์ vllm.log
!nohup vllm serve Qwen/Qwen2.5-1.5B-Instruct \
  --gpu-memory-utilization 0.85 \
  --max-model-len 4096 \
  --dtype half > vllm.log 2>&1 &

print("🚀 vLLM กำลังเริ่มทำงานอยู่เบื้องหลัง...")
print("กรุณารอประมาณ 1-2 นาที ให้ Server บูตเสร็จก่อนนะครับ")
```

ตรวจสอบสถานะการรัน:
```python
# เช็ค 20 บรรทัดล่าสุดของ Log (รันซ้ำได้เรื่อยๆ เพื่อดูความคืบหน้า)
!tail -n 20 vllm.log
```
ถ้ารันแล้วเห็นคำว่า Application startup complete แปลว่าพร้อมแล้ว!

#### 7.5 เช็ค IP ของเครื่อง Colab (นี่คือรหัสผ่านของคุณ)
```python
!curl ipv4.icanhazip.com
```

#### 7.6 ติดตั้งและรัน LocalTunnel
เพื่อให้สามารถเข้าถึง vLLM Server จากภายนอก Colab ได้ เราจะใช้ LocalTunnel ในการสร้าง URL ชั่วคราว
```python
!npm install -g localtunnel
!lt --port 8000
```
จดจำ URL ที่ได้มา เช่น `https://nasty-peas-tease.loca.lt` เพราะนี่คือที่อยู่ของ vLLM Server ของคุณ

#### 7.7 เรียกใช้งาน API
หลังจากรันคำสั่ง `vllm serve` แล้ว vLLM จะรอรับคำขอที่พอร์ต 8000 ผ่าน URL ที่ LocalTunnel สร้างขึ้น คุณสามารถทดสอบ API ได้ด้วยคำสั่ง curl ดังนี้:

- `/v1/chat/completions:` ใช้สำหรับ "สนทนา" (Chatbot) -> แนะนำตัวนี้
- `/v1/completions:` ใช้สำหรับ "เติมคำ" (Text Completion)

**ตัวอย่างการเรียกใช้งานแบบ Chat Completion:**

สำหรับ Linux / MacOS Terminal
```bash
curl -X POST "https://nasty-peas-tease.loca.lt/v1/chat/completions" \
     -H "Content-Type: application/json" \
     -d '{
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Explain quantum computing in one sentence."}
            ],
            "max_tokens": 100,
            "temperature": 0.7
         }'
```
สำหรับ Windows PowerShell
```powershell
$headers = @{ "Content-Type" = "application/json" }
$body = @{
    model = "Qwen/Qwen2.5-1.5B-Instruct"
    messages = @(
        @{ role = "system"; content = "You are a helpful assistant." }
        @{ role = "user"; content = "Explain quantum computing in one sentence." }
    )
    max_tokens = 100
    temperature = 0.7
} | ConvertTo-Json
Invoke-RestMethod -Uri "https://nasty-peas-tease.loca.lt/v1/chat/completions" -Method Post -Headers $headers -Body $body
```

สำหรับ Windows Command Prompt
```cmd
curl -X POST "https://nasty-peas-tease.loca.lt/v1/chat/completions" ^
     -H "Content-Type: application/json" ^
     -d "{
            \"model\": \"Qwen/Qwen2.5-1.5B-Instruct\",
            \"messages\": [
                {\"role\": \"system\", \"content\": \"You are a helpful assistant.\"},
                {\"role\": \"user\", \"content\": \"Explain quantum computing in one sentence.\"}
            ],
            \"max_tokens\": 100,
            \"temperature\": 0.7
         }"
```

สำหรับทดสอบผ่าน Postman ให้ตั้งค่า:
- Method: POST
- URL: `https://nasty-peas-tease.loca.lt/v1/chat/completions`
- Headers: `Content-Type: application/json`
- Body (raw, JSON):
```json
{
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain quantum computing in one sentence."}
    ],
    "max_tokens": 100,
    "temperature": 0.7
}
```

**ตัวอย่างการเรียกใช้งานแบบ Text Completion:**

สำหรับ Linux / MacOS Terminal
```bash
curl -X POST "https://nasty-peas-tease.loca.lt/v1/completions" \
     -H "Content-Type: application/json" \
     -d '{
           "model": "Qwen/Qwen2.5-1.5B-Instruct",
           "prompt": "Hello, vLLM!",
           "max_tokens": 50
         }'
```

สำหรับ Windows PowerShell
```powershell
$headers = @{ "Content-Type" = "application/json" }
$body = @{
    model = "Qwen/Qwen2.5-1.5B-Instruct"
    prompt = "Hello, vLLM!"
    max_tokens = 50
} | ConvertTo-Json
Invoke-RestMethod -Uri "https://nasty-peas-tease.loca.lt/v1/completions" -Method Post -Headers $headers -Body $body
```
สำหรับ Windows Command Prompt
```cmd
curl -X POST "https://nasty-peas-tease.loca.lt/v1/completions" ^
     -H "Content-Type: application/json" ^
     -d "{
           \"model\": \"Qwen/Qwen2.5-1.5B-Instruct\",
           \"prompt\": \"Hello, vLLM!\",
           \"max_tokens\": 50
         }"
```

สำหรับทดสอบผ่าน Postman ให้ตั้งค่า:
- Method: POST
- URL: `https://nasty-peas-tease.loca.lt/v1/completions`
- Headers: `Content-Type: application/json`
- Body (raw, JSON):
```json
{
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "prompt": "Hello, vLLM!",
    "max_tokens": 50
}
```
หรือเรียกผ่านหน้า documentation ที่ `http://localhost:8000/docs`

#### 7.8 ปิดเซิร์ฟเวอร์
เมื่อเสร็จสิ้นการทดสอบ สามารถหยุดเซิร์ฟเวอร์ได้โดยการรันคำสั่ง:
```python
!pkill -f vllm
```