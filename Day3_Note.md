## AI Chatbot On-Premise with LangGraph and vLLM - Day 3

### Download Trainging Document

[Click here to download the training document](https://bit.ly/ai-chatbot-python)

### 📋 Content

1. [Setup vLLM + Qdrant + Embedding Model for Production)](#Setup-vllm-with-docker-compose-for-production)
2. [Basic RAG with LangChain](#Basic-RAG-with-LangChain)


### 1. ติดตั้ง vLLM ด้วย Docker Compose (สำหรับ Production)

สำหรับ Production บน Cloud (AWS, GCP, DigitalOcean) **"ควรใช้ Docker Container (ผ่าน Docker Compose)"**

#### เหตุผล:
- **Environment Consistency:** ไม่ต้องปวดหัวเรื่อง CUDA version บนเครื่อง Host ตีกัน หรือ Python lib ชนกัน vLLM และ Qdrant เตรียม Image ที่จูนมาดีที่สุดไว้ให้แล้ว
- **Maintenance:** เวลา vLLM ออกเวอร์ชันใหม่ แค่เปลี่ยน tag ใน docker-compose แล้ว restart จบใน 1 นาที
- **Auto-restart:** ถ้าโปรแกรม Crash, Docker จะปลุกมันขึ้นมาใหม่ให้ทันที
- **Networking:** จัดการ Network ระหว่าง vLLM กับ Qdrant ได้ง่ายและปลอดภัย (คุยกันผ่าน internal network ไม่ต้องเปิด port ออกข้างนอก)

#### 1.1 เตรียมเครื่อง (Infrastructure Setup)
สมมติคุณเช่าเครื่องมาแล้ว (แนะนำ Ubuntu 22.04 LTS) สิ่งแรกที่ต้องทำไม่ใช่ลง Python แต่คือลง **Driver** และ **Docker Runtime**

#### 1.2 ลง NVIDIA Driver (ถ้ายังไม่มี)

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

**เช็คว่า "เครื่องนี้มีการ์ดจอเสียบอยู่จริงไหม?" (Hardware Check)**
```bash
lspci | grep -i nvidia
```
- ถ้าเจอ: จะขึ้นชื่อรุ่นการ์ดจอ (เช่น 00:04.0 3D controller: NVIDIA Corporation...) -> แปลว่าฮาร์ดแวร์อยู่ครบ แค่ขาด Driver
- ถ้าเงียบกริบ (ไม่ขึ้นอะไรเลย): -> แปลว่าเครื่องนี้ ไม่มีการ์ดจอ ครับ (ต้องไปเช็คที่หน้า Console ของ Cloud Provider ว่าเลือก Instance ถูกไหม)

**ถ้า Error:** ต้องติดตั้ง Driver ก่อน (สำหรับ Ubuntu):
```bash
sudo apt update && sudo apt upgrade -y
sudo apt install -y ubuntu-drivers-common
sudo ubuntu-drivers autoinstall
sudo reboot
```
หลังรีบูต กลับมาเช็ค `nvidia-smi` อีกครั้ง

#### 1.3 ลง Docker, Docker Compose และ NVIDIA Container Toolkit (หัวใจสำคัญ) ⭐️ Docker ธรรมดาจะมองไม่เห็น GPU ต้องลง Toolkit นี้เพิ่ม
```bash
# 1. ลง Docker
curl -fsSL https://get.docker.com | sh

# 2. ลง Docker Compose
sudo apt install docker-compose-plugin -y

# 3. ลง NVIDIA Container Toolkit
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg \
  && curl -s -L https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | \
    sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#' | \
    sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list

sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit

# 4. Config Docker ให้รู้จัก GPU
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
```
หลังติดตั้งเสร็จ ลองรันคำสั่งนี้ดู
```bash
docker --version
docker compose version
```

#### 1.4 สร้าง Production Stack (Docker Compose)
สร้างโฟลเดอร์สำหรับโปรเจกต์นี้ เช่น /opt/ai-stack แล้วสร้างไฟล์ docker-compose.yml
```bash
mkdir -p /opt/ai-stack/qdrant_data
mkdir -p /opt/ai-stack/hf_cache
cd /opt/ai-stack
nano docker-compose.yml
```

⚠️ **ข้อควรระวังระดับ Critical: การแย่ง VRAM**
ดยปกติ vLLM จะถูกตั้งค่าให้จอง **VRAM** ไป **90%** `(--gpu-memory-utilization 0.9)` โดยอัตโนมัติ ถ้าคุณใส่ **TEI** เข้าไปดื้อๆ ใน GPU ใบเดียวกัน **TEI จะ Crash ทันทีเพราะไม่มีแรมเหลือให้ใช้**

**สิ่งที่ปรับแก้ให้ใน Config ด้านล่าง:**

1. ลดโควต้า vLLM: ลด gpu-memory-utilization ของ vLLM เหลือ 0.6 (60%) หรือ 0.7 เพื่อเหลือที่ว่างให้ TEI วิ่งได้ (ปรับขึ้นลงได้ตามขนาดโมเดล)
2. เพิ่ม Service embeddings: ใช้ Image ghcr.io/huggingface/text-embeddings-inference:gpu-latest ซึ่งเป็นตัวที่เร็วที่สุดในตลาดตอนนี้ (เขียนด้วย Rust)
3. Shared Volume: ใช้โฟลเดอร์ Cache เดียวกันเพื่อประหยัดพื้นที่

คัดลอกโค้ดนี้ไปวางในไฟล์ docker-compose.yml

```yaml
networks:
  ai-network:
    driver: bridge

services:
  # ----------------------------------------
  # Service 1: Qdrant Vector DB
  # ----------------------------------------
  qdrant:
    image: qdrant/qdrant:latest
    container_name: qdrant-prod
    restart: always
    ports:
      - "6333:6333"
    volumes:
      - ./qdrant_data:/qdrant/storage:z
    environment:
      - QDRANT__SERVICE__API_KEY=ca0a9feebc24ee1915d7bc1b585627efb9bb30ffebfd34ea8a352522d250614b
    networks:
      - ai-network

  # ----------------------------------------
  # Service 2: vLLM Inference Engine (LLM Model)
  # ----------------------------------------
  vllm:
    image: vllm/vllm-openai:latest
    container_name: vllm-prod
    restart: always
    runtime: nvidia
    ipc: host
    environment:
      - HUGGING_FACE_HUB_TOKEN=your_hf_token
    volumes:
      - ./hf_cache:/root/.cache/huggingface
    ports:
      - "8000:8000"
    command: >
      --model Qwen/Qwen3-32B-AWQ
      --gpu-memory-utilization 0.60
      --max-model-len 32768
      --dtype auto
      --api-key 8cf8e5e2c95ecb4a6b7e044de950164042a75a7bae692d471a8abbb6ffa7a52c
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    networks:
      - ai-network

  # ----------------------------------------
  # Service 3: Text Embeddings Inference (Embedding Model)
  # ----------------------------------------
  embeddings:
    image: ghcr.io/huggingface/text-embeddings-inference:89-1.8
    container_name: tei-prod
    restart: always
    runtime: nvidia
    volumes:
      - ./hf_cache:/data # ใช้ Cache ร่วมกัน (Mount ไปที่ /data สำหรับ TEI)
    ports:
      - "8081:80" # Map Port 80 ภายใน ออกมาเป็น 8081 ภายนอก
    command: >
      --model-id BAAI/bge-m3
      --auto-truncate
      --max-client-batch-size 64
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    networks:
      - ai-network
```
💡 **อธิบายจุดที่ปรับแก้**

**1. การตั้งค่า vLLM** (`--gpu-memory-utilization 0.75`)
- **สำคัญมาก:** บรรทัดนี้สั่งให้ vLLM จองที่แค่ 60% ของการ์ดจอ
- **ทำไม:** เพื่อเหลือพื้นที่อีก 40% ให้ Service `embeddings` และ OS ใช้งาน
- **การจูน:** หากรันแล้ว TEI แจ้งว่า Out of Memory ให้ลดเลขนี้ลงอีก (เช่น 0.5) แต่ถ้าโมเดล LLM คุณใหญ่มาก (เช่น 32B) คุณอาจต้องยอมลด Context Length แทน หรือแยกการ์ดจอ

**2. Service** `embeddings`
- **Image:** ใช้ `ghcr.io/huggingface/text-embeddings-inference:89-1.8` (เลข 89 ใน Tag ย่อมาจาก Compute Capability 8.9 ซึ่งเป็นรหัสประจำตัวของชิปตระกูล Ada Lovelace ครับ การใช้ Image นี้จะทำให้ Code รีดประสิทธิภาพของ RTX 6000 Ada ออกมาได้สูงสุด)
- **Port:** ตั้งไว้ที่ `8081` (เพื่อไม่ให้ชนกับ vLLM ที่ใช้ 8000)
- **Command:**
    - `--model-id BAAI/bge-m3`: โมเดลตัวเทพที่คุณสนใจ (รองรับ Multi-lingual ดีมาก)
    - `--auto-truncate`: ป้องกัน Error หากส่งข้อความยาวเกิน Context Limit ของโมเดล
    - `--max-client-batch-size 64`: เพิ่มประสิทธิภาพการประมวลผลแบบกลุ่ม (Batch)

**3. Network**
- ตอนนี้ทั้ง 3 ตัว (qdrant, vllm, embeddings) อยู่ในวง `ai-network` เดียวกัน
- เวลาเขียนโค้ด Python ใน Container อื่นที่อยู่ในวงเดียวกัน สามารถเรียกหากันได้ด้วยชื่อ Service:
    - vLLM: `http://vllm:8000/v1`
    - Embeddings: `http://embeddings:80` (หรือถ้าเรียกจากข้างนอกใช้ localhost:8081)
    - Qdrant: `http://qdrant:6333`

#### 1.5 สั่งรันและดูแลรักษา
รันคำสั่งนี้ในโฟลเดอร์ที่มีไฟล์ docker-compose.yml
```bash
docker compose up -d
```
คำสั่งนี้จะดาวน์โหลด Image ที่จำเป็นทั้งหมด (อาจใช้เวลาสักครู่) แล้วสตาร์ท Container ทั้งหมดขึ้นมา

#### 1.6 ตรวจสอบสถานะ
เช็คสถานะ Container ว่ารันอยู่ไหม เช็ค Log (สำคัญเวลา Debug):
```bash
docker compose logs -f vllm
```
รอจนกว่าจะขึ้นว่า Uvicorn running on http://0.0.0.0:8000

#### 1.7 ความปลอดภัย (Production Checklist) 🔒
สำหรับการใช้งานจริง อย่าเปิด Port 8000/6333 ให้โลกภายนอกเข้าตรงๆ ครับ ควรทำ Reverse Proxy และ SSL ผ่าน Nginx หรือ Cloud Load Balancer เช่น AWS ALB, GCP Load Balancer
#### 1.7.1 ติดตั้ง Nginx:
```bash
sudo apt install nginx certbot python3-certbot-nginx
```
#### 1.7.2 ตั้งค่า Nginx ให้บังหน้า (Proxy Pass):
- ตั้งให้ `https://api.yourdomain.com/v1/` วิ่งไปหา `localhost:8000` (vLLM)
- ตั้งให้ `https://db.yourdomain.com` วิ่งไปหา `localhost:6333` (Qdrant)

#### 1.7.3 ใส่ API Key
ในไฟล์ docker-compose ใส่ --api-key ไว้แล้ว เวลาคุณเรียกใช้ต้องแนบ Header:Authorization: Bearer your_vllm_secret_key ไปด้วยเสมอ

#### 1.8 เรียกใช้งาน API
หลังจากรันคำสั่ง `vllm serve` แล้ว vLLM จะรอรับคำขอที่พอร์ต 8000 โดยค่าเริ่มต้น คุณสามารถทดสอบ API ได้ด้วยคำสั่ง curl ดังนี้:

- `/v1/chat/completions:` ใช้สำหรับ "สนทนา" (Chatbot) -> แนะนำตัวนี้
- `/v1/completions:` ใช้สำหรับ "เติมคำ" (Text Completion)

**ตัวอย่างการเรียกใช้งานแบบ Chat Completion:**

สำหรับ Linux / MacOS Terminal
```bash
curl -X POST "http://147.182.145.101:8000/v1/chat/completions" \
     -H "Content-Type: application/json" \
     -H "Authorization: Bearer 8cf8e5e2c95ecb4a6b7e044de950164042a75a7bae692d471a8abbb6ffa7a52c" \
     -d '{
            "model": "Qwen/Qwen3-32B-AWQ",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "Explain quantum computing in one sentence."}
            ],
            "max_tokens": 1024,
            "temperature": 0.7
         }'
```
สำหรับ Windows PowerShell
```powershell
$headers = @{ "Content-Type" = "application/json"; "Authorization" = "Bearer 8cf8e5e2c95ecb4a6b7e044de950164042a75a7bae692d471a8abbb6ffa7a52c" }
$body = @{
    model = "Qwen/Qwen3-32B-AWQ"
    messages = @(
        @{ role = "system"; content = "You are a helpful assistant." }
        @{ role = "user"; content = "Explain quantum computing in one sentence." }
    )
    max_tokens = 1024
    temperature = 0.7
} | ConvertTo-Json
Invoke-RestMethod -Uri "http://147.182.145.101:8000/v1/chat/completions" -Method Post -Headers $headers -Body $body
```

สำหรับ Windows Command Prompt
```cmd
curl -X POST "http://147.182.145.101:8000/v1/chat/completions" -H "Content-Type: application/json" -H "Authorization: Bearer 8cf8e5e2c95ecb4a6b7e044de950164042a75a7bae692d471a8abbb6ffa7a52c" -d "{\"model\": \"Qwen/Qwen3-32B-AWQ\", \"messages\": [{\"role\": \"system\", \"content\": \"You are a helpful assistant.\"}, {\"role\": \"user\", \"content\": \"Explain quantum computing in one sentence.\"}], \"max_tokens\": 1024, \"temperature\": 0.7}"
```

สำหรับทดสอบผ่าน Postman ให้ตั้งค่า:
- Method: POST
- URL: `http://147.182.145.101:8000/v1/chat/completions`
- Headers: `Content-Type: application/json`
- Body (raw, JSON):
```json
{
    "model": "Qwen/Qwen3-32B-AWQ",
    "messages": [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Explain quantum computing in one sentence."}
    ],
    "max_tokens": 1024,
    "temperature": 0.7
}
```

หรือเรียกผ่านหน้า documentation ที่ `http://147.182.145.101:8000/docs`

---

### 2. Basic RAG with LangChain

- **Basic Text Embedding** with LangChain: เรียนรู้การสร้าง Embedding ด้วย LangChain เชื่อมต่อกับ Embedding Service ที่เราติดตั้งไว้
- **Similarity Check**: เรียนรู้วิธีวัดความเหมือน/ต่าง ของประโยค (ทำไม AI รู้ว่า "หวัดดี" ใกล้เคียงกับ "ทักทาย")
- **Chunking**: การหั่นข้อความยาวๆ ก่อนส่งไป Embed (เพราะ AI อ่านทีละร้อยหน้าไม่ได้)
- **Vector Store (Qdrant)**: การเอา Vector ไปเก็บลงถังข้อมูล (Database)
- **Semantic Search**: การค้นหาข้อมูลด้วยความหมาย (หัวใจของ RAG)

#### 2.1 วิธีทดสอบว่า Embedding ทำงานไหม
ใช้คำสั่ง curl ดังนี้:
บน Linux / MacOS Terminal
```
curl http://147.182.145.101:8081/embed \
    -X POST \
    -d '{"inputs":"ทดสอบภาษาไทย"}' \
    -H 'Content-Type: application/json'
```
บน Windows PowerShell
```powershell
$body = @{ inputs = "ทดสอบภาษาไทย" } | ConvertTo-Json
Invoke-RestMethod -Uri "http://147.182.145.101:8081/embed" -Method Post -Body $body -ContentType "application/json"
```
บน Windows Command Prompt
```cmd
curl -X POST "http://147.182.145.101:8081/embed" -H "Content-Type: application/json" -d "{\"inputs\":\"ทดสอบภาษาไทย\"}"
```
สำหรับ Postman:
- Method: POST
- URL: `http://147.182.145.101:8081/embed`
- Headers: `Content-Type: application/json`
- Body (raw, JSON):
```json
{
    "inputs": "ทดสอบภาษาไทย"
}
```
ผลลัพธ์ที่ได้จะเป็น JSON คล้ายนี้:
```json
{
    "embeddings": [[0.0123, -0.0456, 0.0789, ... ]]
}
```
ผลลัพธ์จะได้ Vector Array กลับมา (ถ้าเจอ Error Out of Memory ให้กลับไปปรับลด `--gpu-memory-utilization` ของ vLLM ลง)

#### 2.2 ใช้ LangChain เชื่อมต่อ Embedding Service
สร้างโฟลเดอร์ใหม่ เช่น `02-langchain-rag` 

```bash
mkdir 02-langchain-rag
cd 02-langchain-rag
```

#### 2.3 ทำการ Initialize uv ในโฟลเดอร์โปรเจกต์
```bash
uv init --python 3.13
```

คำสั่งนี้จะสร้างไฟล์:
- `main.py` (สามารถลบได้)
- `pyproject.toml` (ใช้สำหรับจัดการ dependencies และการตั้งค่าโปรเจกต์)
- `.python-version` (ระบุเวอร์ชันของ Python ที่ใช้ในโปรเจกต์)
- `.gitignore` (ใช้สำหรับระบุไฟล์หรือโฟลเดอร์ที่ไม่ต้องการให้ Git ติดตาม)
- `README.md` (ไฟล์เอกสารสำหรับโปรเจกต์)

รู้จักกับไฟล์สำคัญ:
- `pyproject.toml`: ไฟล์นี้ใช้สำหรับจัดการ dependencies และการตั้งค่าโปรเจกต์

```toml
[project]
name = "02-langchain-embeddings"
version = "0.1.0"
description = "Add your description here"
readme = "README.md"
requires-python = ">=3.13"
dependencies = []
```

- `uv.lock`: ไฟล์ล็อกที่บันทึกเวอร์ชันของแพ็กเกจที่ติดตั้งในโปรเจกต์ เพื่อให้แน่ใจว่าโปรเจกต์จะใช้แพ็กเกจเวอร์ชันเดียวกันทุกครั้งที่ติดตั้ง

ทดสอบติดตั้ง Virtual Environment สำเร็จหรือไม่:
```bash
uv run python --version
```
คำสั่งนี้จะสร้าง Virtual Environment และรัน Python ภายในสภาพแวดล้อมนั้น

#### 2.4 ติดตั้ง Dependencies สำหรับ Embedding
```bash
uv add langchain-community langchain-huggingface numpy scikit-learn langchain-text-splitters langchain-qdrant qdrant-client pypdf
```
อธิบาย:
- `langchain-community`: ไลบรารีเสริมของ LangChain ที่มีเครื่องมือและฟีเจอร์เพิ่มเติม
- `langchain-huggingface`: ไลบรารีสำหรับเชื่อมต่อกับ HuggingFace API และบริการ Embedding ต่างๆ ผ่าน LangChain
- `numpy`: ไลบรารีสำหรับการคำนวณเชิงตัวเลขใน Python ซึ่งมักใช้ร่วมกับการจัดการเวกเตอร์และเมทริกซ์
- `scikit-learn`: ไลบรารีสำหรับการเรียนรู้ของเครื่อง (Machine Learning) ที่มีฟังก์ชันต่างๆ รวมถึงการคำนวณความเหมือน (similarity) ระหว่างเวกเตอร์
- `langchain-text-splitters`: ไลบรารีสำหรับแบ่งข้อความยาวๆ ออกเป็นชิ้นเล็กๆ เพื่อให้เหมาะสมกับการประมวลผลของโมเดลภาษา
- `langchain-qdrant`: ไลบรารีสำหรับเชื่อมต่อกับฐานข้อมูลเวกเตอร์ Qdrant ผ่าน LangChain
- `qdrant-client`: ไลบรารีสำหรับการโต้ตอบกับ Qdrant Vector Database
- `pypdf`: ไลบรารีสำหรับการจัดการไฟล์ PDF ใน Python เช่น การอ่านและแยกข้อความจากไฟล์ PDF

#### 2.5 เขียนโค้ดเชื่อมต่อ Embedding Service ด้วย LangChain
สร้างไฟล์ `01_langchain_embedding.py` แล้วเขียนโค้ดดังนี้:
```python
from langchain_huggingface import HuggingFaceEndpointEmbeddings

# 2. เชื่อมต่อ Server (เป็นยิงไปที่ URL)
embeddings = HuggingFaceEndpointEmbeddings(
    # ใส่ URL ของ Docker TEI ที่รันอยู่ (ไม่ต้องเติม /embed ต่อท้าย Library จัดการให้)
    model="http://147.182.145.101:8081",
    
    # ใส่ Token อะไรก็ได้ (Local TEI ปกติไม่เช็ค แต่ Library อาจบังคับให้ใส่)
    huggingfacehub_api_token="dummy_token" 
)

# 3. สร้าง Embedding
text = "สวัสดีครับ นี่คือการทดสอบ Embedding ด้วย LangChain"
vector = embeddings.embed_query(text)

# 4. แสดงผลลัพธ์
# ลองปริ้นท์ความยาวของ Vector
print(f"✅ เชื่อมต่อสำเร็จ! ได้ Vector ความยาว: {len(vector)}")

# ลองปริ้นท์ตัวอย่าง 5 ตัวแรก ของ Vector
print(f"ตัวอย่างข้อมูล: {vector[:5]}")
```

#### 2.6 รันโค้ด
```bash
uv run 01_langchain_embedding.py
```
ผลลัพธ์ที่ได้จะเป็น:
```
✅ เชื่อมต่อสำเร็จ! ได้ Vector ความยาว: 1024
ตัวอย่างข้อมูล: [0.0123456789, -0.0456789123, 0.0789123456, ...]
```

#### 2.7 การวัดความเหมือน (Cosine Similarity)
เรียนรู้ว่า "เลข Vector ที่ได้มาเอาไปทำอะไร?" เราจะใช้คณิตศาสตร์ง่ายๆ (Cosine Similarity) เพื่อดูว่าประโยคไหนความหมายใกล้กัน
สร้างไฟล์ `02_langchain_similarity.py` แล้วเขียนโค้ดดังนี้:
```python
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
```
**จุดสังเกต:** ดูว่า BGE-M3 ของคุณรู้ไหมว่า "ฉันชอบกินข้าวมันไก่" กับ "I love chicken rice" มีความหมายเดียวกัน (คะแนนควรจะสูง)

#### 2.8 รันโค้ด
```bash
uv run 02_langchain_similarity.py
```
ผลลัพธ์ที่ได้จะเป็น:
```
⏳ กำลัง Embed ข้อมูล...
ประโยคหลัก: 'ฉันชอบกินข้าวมันไก่'
--------------------------------------------------
เทียบกับ: 'ข้าวมันไก่อร่อยมาก' 	-> ความเหมือน: 0.8765
เทียบกับ: 'วันนี้อากาศร้อนจังเลย' 	-> ความเหมือน: 0.1234
เทียบกับ: 'I love chicken rice' 	-> ความเหมือน: 0.8456
```

#### 2.9 การหั่นข้อความ (Text Splitting)
ก่อนจะเอาหนังสือทั้งเล่มลง Database เราต้องหั่นเป็นชิ้นย่อยๆ (Chunks) บทนี้สำคัญมากในการทำ RAG
สร้างไฟล์ `03_langchain_chunking.py` แล้วเขียนโค้ดดังนี้:
```python
from langchain_text_splitters import RecursiveCharacterTextSplitter

# 1. ข้อความยาวๆ (สมมติว่าเป็นบทความ)
long_text = """
ปัญญาประดิษฐ์ หรือ AI คือศาสตร์แขนงหนึ่งของวิทยาการคอมพิวเตอร์ 
ที่เกี่ยวข้องกับวิธีการทำให้คอมพิวเตอร์มีความสามารถคล้ายมนุษย์หรือเลียนแบบพฤติกรรมมนุษย์ 
โดยเฉพาะความสามารถในการคิดวิเคราะห์ การเรียนรู้ การใช้เหตุผล และการตัดสินใจ 
AI ถูกนำมาประยุกต์ใช้ในหลายด้าน เช่น การแพทย์ การเงิน และการขนส่ง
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
```
#### 2.10 รันโค้ด
```bash
uv run 03_langchain_chunking.py
```
ผลลัพธ์ที่ได้จะเป็น:
```
✅ หั่นได้ทั้งหมด: 4 ชิ้น
Chunk 1: ปัญญาประดิษฐ์ หรือ AI คือศาสตร์แขนงหนึ่งของวิทยาการคอมพิวเตอร์
------------------------------
Chunk 2: ที่เกี่ยวข้องกับวิธีการทำให้คอมพิวเตอร์มีความสามารถคล้ายมนุษย์หรือเลียนแบบพฤติกรรมมนุษย์
------------------------------
Chunk 3: โดยเฉพาะความสามารถในการคิดวิเคราะห์ การเรียนรู้ การใช้เหตุผล และการตัดสินใจ
------------------------------
Chunk 4: AI ถูกนำมาประยุกต์ใช้ในหลายด้าน เช่น การแพทย์ การเงิน และการขนส่ง
------------------------------
```

#### 2.11 สร้าง Vector Store เก็บลงฐานข้อมูล Qdrant
การเชื่อมต่อกับ Qdrant Container ที่คุณรันไว้ แล้วเอาข้อมูลใส่เข้าไปจริงๆ
สร้างไฟล์ `04_langchain_qdrant.py` แล้วเขียนโค้ดดังนี้:
```python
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
collection_name = "test_knowledge_base"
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
```

#### 2.12 รันโค้ด
```bash
uv run 04_langchain_qdrant.py
```
ผลลัพธ์ที่ได้จะเป็น:
```
🚀 กำลังส่งข้อมูลเข้า Qdrant...
✅ บันทึกข้อมูลเรียบร้อย!
```

#### 2.13 การค้นหา (Retrieval)
ลองค้นหาข้อมูลจาก Qdrant ดูสิว่ามันฉลาดแค่ไหน
สร้างไฟล์ `05_langchain_retrieval.py` แล้วเขียนโค้ดดังนี้:
```python
from langchain_huggingface import HuggingFaceEndpointEmbeddings
from langchain_qdrant import QdrantVectorStore

# 1. Setup
embeddings = HuggingFaceEndpointEmbeddings(
    model="http://147.182.145.101:8081",
    huggingfacehub_api_token="dummy_token"
)

url = "http://147.182.145.101:6333"
api_key = "ca0a9feebc24ee1915d7bc1b585627efb9bb30ffebfd34ea8a352522d250614b"
collection_name = "test_knowledge_base"

# 2. เชื่อมต่อ Vector Store ที่มีอยู่แล้ว
vector_store = QdrantVectorStore.from_existing_collection(
    embedding=embeddings,
    collection_name=collection_name,
    url=url,
    api_key=api_key
)

# 3. ลองค้นหา (Query)
# ลองถามด้วยคำที่ไม่ตรงกับข้อมูลเป๊ะๆ เพื่อดูความฉลาด
query = "เครื่องมือเก็บข้อมูลเวกเตอร์มีอะไรบ้าง" 

print(f"🔎 คำถาม: {query}")
print("-" * 50)

# k=1 คือขอคำตอบที่ใกล้เคียงที่สุด 1 อันดับ
results = vector_store.similarity_search(query, k=2)

for res in results:
    print(f"เนื้อหาที่เจอ: {res.page_content}")
    print(f"Metadata: {res.metadata}")
    print("-" * 30)
```
#### 2.14 รันโค้ด
```bash
uv run 05_langchain_retrieval.py
```
ผลลัพธ์ที่ได้จะเป็น:
```
🔎 คำถาม: เครื่องมือเก็บข้อมูลเวกเตอร์มีอะไรบ้าง
--------------------------------------------------
เนื้อหาที่เจอ: Qdrant เป็น Vector Database ที่เขียนด้วยภาษา Rust
Metadata: {'category': 'Database', '_id': '248d509c-c877-4291-a121-3eb4757eacc9', '_collection_name': 'test_knowledge_base'}
------------------------------
เนื้อหาที่เจอ: vLLM คือ Library สำหรับรันโมเดลภาษาขนาดใหญ่ที่มีความเร็วสูง
Metadata: {'category': 'AI Tools', '_id': 'c96a829a-71c4-4b2e-b9cd-9444add7bc19', '_collection_name': 'test_knowledge_base'}
------------------------------
```

#### 2.15 การอ่านไฟล์ PDF (PDF Loader)
ตัวอย่างนี้จะใช้ PyPDFLoader อ่านไฟล์ PDF ทีละหน้า และแปลงเป็น Document ให้เรา
สร้างไฟล์ `06_langchain_pdf_loader.py` แล้วเขียนโค้ดดังนี้:
```python
from langchain_community.document_loaders import PyPDFLoader
import os

# 1. ระบุตำแหน่งไฟล์ PDF (คุณต้องมีไฟล์ PDF จริงๆ วางไว้คู่กับไฟล์นี้)
# สมมติชื่อไฟล์ "sample_en.pdf"
pdf_path = "data/sample_en.pdf"

# สร้างไฟล์หลอกๆ ขึ้นมาทดสอบ (ถ้ายังไม่มี)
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
```

#### 2.16 รันโค้ด
```bash
uv run 06_langchain_pdf_loader.py
```
ผลลัพธ์ที่ได้จะเป็น:
```
📖 กำลังอ่านไฟล์: data/sample_en.pdf...
✅ โหลดเสร็จแล้ว! ได้ทั้งหมด 1 หน้า

--- เนื้อหาหน้า 1 (Metadata: {'producer': 'Mac OS X 10.11.3 Quartz PDFContext', 'creator': 'Word', 'creationdate
': '2016-03-19T06:18:44+00:00', 'aapl:keywords': '[]', 'author': 'Philip Hutchison', 'keywords': '', 'moddate': 
'2026-01-21T17:59:19+07:00', 'subject': '', 'title': 'Sample PDF', 'source': 'data/sample_en.pdf', 'total_pages': 1, 'page': 0, 'page_label': '1'}) ---
1
Sample PDF  Created for testing PDFObject  This PDF is three pages long. Three long pages. Or three short pages 
if you’re optimistic. Is it the same as saying “three long minutes”, knowing that all minutes are the same duration, and one cannot possibly be longer than the other? If these pages are all the same size, can one possibly be longer than the other?  I digress. Here’s some Latin. Lorem ipsum dolor sit amet, consectetur adipiscing elit. 
Integer nec odio. Praesent libero. Sed cursus ant
...
```

#### 2.17 การอ่านไฟล์ CSV (CSV Loader)
ตัวอย่างนี้จะใช้ CSVLoader อ่านไฟล์ CSV แล้วแปลงเป็น Document ให้เรา
สร้างไฟล์ `07_langchain_csv_loader.py` แล้วเขียนโค้ดดังนี้
```python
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
```
#### 2.18 รันโค้ด
```bash
uv run 07_langchain_csv_loader.py
```
ผลลัพธ์ที่ได้จะเป็น:
```
📊 กำลังอ่านไฟล์: data/products.csv...
✅ โหลดเสร็จแล้ว! ได้ทั้งหมด 5 รายการ (แถว)

--- รายการที่ 1 ---
Product Name: AI Course
Description: คอร์สเรียน Local AI พื้นฐานถึงระดับสูง
Price: 5900
------------------------------
--- รายการที่ 2 ---
Product Name: RTX 4090
Description: การ์ดจอตัวแรงสำหรับรัน AI Model       
Price: 70000
------------------------------
--- รายการที่ 3 ---
Product Name: Mechanical Keyboard
Description: คีย์บอร์ดเสียงเพราะ พิมพ์มันส์        
Price: 3500
------------------------------
--- รายการที่ 4 ---
Product Name: Gaming Mouse
Description: เมาส์สำหรับเล่นเกม ความแม่นยำสูง      
Price: 1500
------------------------------
--- รายการที่ 5 ---
Product Name: USB-C Hub
Description: ฮับเชื่อมต่ออุปกรณ์หลากหลาย
Price: 1200
------------------------------
```
#### 2.19 Final Integration
รวมทุกขั้นตอนไว้ในไฟล์เดียว ตั้งแต่ การอ่าน PDF -> การหั่นข้อความ (Chunking) -> การแปลงเป็น Vector (Embedding) -> การเก็บลงฐานข้อมูล Qdrant
สร้างไฟล์ `08_langchain_rag_pipeline.py` แล้วเขียนโค้ดดังนี้:
```python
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
COLLECTION_NAME = "my_documents_base"

# ไฟล์ PDF เป้าหมาย (เปลี่ยนชื่อไฟล์ตามที่คุณมี)
PDF_FILE_PATH = "data/sample_en.pdf" 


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
```
#### 2.20 รันโค้ด
```bash
uv run 08_langchain_rag_pipeline.py
```
ผลลัพธ์ที่ได้จะเป็น:
```
📖 1. กำลังอ่านไฟล์ PDF: data/sample_en.pdf...
   ✅ อ่านเสร็จแล้ว! จำนวนหน้าทั้งหมด: 1 หน้า
✂️  2. กำลังหั่นข้อความ (Chunking)...
   ✅ หั่นเสร็จแล้ว! ได้ทั้งหมด: 8 ชิ้น (Chunks)
🔌 3. กำลังเชื่อมต่อ Server...
C:\TrainingWorkshop\enterprise-ai-chatbot\02-langchain-rag\08_langchain_rag_pipeline.py:57: UserWarning: Api key is used with an insecure connection.
  client = QdrantClient(url=QDRANT_URL, api_key=QDRANT_API_KEY)
   ⚠️  พบ Collection 'my_documents_base' เดิม ลบเพื่อสร้างใหม่...
🚀 4. กำลังแปลงเป็น Vector และบันทึกลง Qdrant...
C:\TrainingWorkshop\enterprise-ai-chatbot\02-langchain-rag\.venv\Lib\site-packages\langchain_qdrant\qdrant.py:921: UserWarning: Api key is used with an insecure connection.
  client = QdrantClient(**client_options)
   ✅ บันทึกข้อมูลเรียบร้อย! พร้อมใช้งาน

🔎 5. ทดสอบค้นหาข้อมูล...

--- ผลลัพธ์ที่ 1 ---
เนื้อหาเต็ม:
Sample PDF  Created for testing PDFObject  This PDF is three pages long. Three long pages. Or three short pages 
if you’re optimistic. Is it the same as saying “three long minutes”, knowing that all minutes are the same duration, and one cannot possibly be longer than the other? If these pages are all the same size, can one possibly be longer than the other?  I digress. Here’s some Latin. Lorem ipsum dolor sit amet, consectetur adipiscing elit. 
Integer nec odio. Praesent libero. Sed cursus ante
หน้า: 0

--- ผลลัพธ์ที่ 2 ---
เนื้อหาเต็ม:
1
หน้า: 0
```

### สรุป
คุณได้เรียนรู้วิธีการตั้งค่า vLLM Serve พร้อม API Key และวิธีการเรียกใช้งาน API ผ่าน curl และ Postman นอกจากนี้ คุณยังได้เรียนรู้การใช้ LangChain เพื่อสร้าง Embedding, วัดความเหมือนของข้อความ, หั่นข้อความยาว, เก็บข้อมูลลงใน Qdrant Vector Database และทำการค้นหาข้อมูลด้วย Retrieval-Augmented Generation (RAG) อย่างครบถ้วน