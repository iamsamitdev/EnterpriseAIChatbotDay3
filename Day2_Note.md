## AI Chatbot On-Premise with LangGraph and vLLM - Day 2

### Download Trainging Document

[Click here to download the training document](https://bit.ly/ai-chatbot-python)

### 📋 Content

1. [Setup vLLM with Docker Compose (for Production)](#Setup-vllm-with-docker-compose-for-production)
2. [Setup vLLM on RunPod (for Testing / Development)](#Setup-vllm-on-runpod-for-testing--development)
3. [Endpoint Explanation](#Endpoint-Explanation)
4. [Q & A Session](#Q-and-A-Session)
5. [LangChain Integration with vLLM](#LangChain-Integration-with-vLLM)
6. [Basic LangChain Example](#Basic-LangChain-Example)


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
      - "6333:6333" # Port สำหรับ API
      # - "6334:6334" # Port สำหรับ gRPC (ถ้าใช้)
    volumes:
      - ./qdrant_data:/qdrant/storage:z # Persist Data สำคัญมาก!
    environment:
      - QDRANT__SERVICE__API_KEY=your_qdrant_secret_key # ตั้งรหัสผ่านกันคนนอก
    networks:
      - ai-network

  # ----------------------------------------
  # Service 2: vLLM Inference Engine
  # ----------------------------------------
  vllm:
    image: vllm/vllm-openai:latest
    container_name: vllm-prod
    restart: always
    runtime: nvidia # บังคับใช้ GPU
    ipc: host       # สำคัญมาก! แก้ปัญหา vLLM แครชเพราะแรม Share ไม่พอ
    environment:
      - HUGGING_FACE_HUB_TOKEN=your_hf_token # ถ้าใช้โมเดล Private
    volumes:
      - ./hf_cache:/root/.cache/huggingface # เก็บโมเดลไว้ ไม่ต้องโหลดใหม่ทุกครั้ง
    ports:
      - "8000:8000"
    command: >
      --model Qwen/Qwen2.5-1.5B-Instruct
      --gpu-memory-utilization 0.90
      --max-model-len 4096
      --dtype auto
      --api-key your_vllm_secret_key 
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all # ใช้ GPU ทุกใบที่มี
              capabilities: [gpu]
    networks:
      - ai-network
```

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
curl -X POST "http://ip-address:8000/v1/chat/completions" \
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
Invoke-RestMethod -Uri "http://ip-address:8000/v1/chat/completions" -Method Post -Headers $headers -Body $body
```

สำหรับ Windows Command Prompt
```cmd
curl -X POST "http://ip-address:8000/v1/chat/completions" ^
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
- URL: `http://ip-address:8000/v1/chat/completions`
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
curl -X POST "http://ip-address:8000/v1/completions" \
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
Invoke-RestMethod -Uri "http://ip-address:8000/v1/completions" -Method Post -Headers $headers -Body $body
```
สำหรับ Windows Command Prompt
```cmd
curl -X POST "http://ip-address:8000/v1/completions" ^
     -H "Content-Type: application/json" ^
     -d "{
           \"model\": \"Qwen/Qwen2.5-1.5B-Instruct\",
           \"prompt\": \"Hello, vLLM!\",
           \"max_tokens\": 50
         }"
```

สำหรับทดสอบผ่าน Postman ให้ตั้งค่า:
- Method: POST
- URL: `http://ip-address:8000/v1/completions`
- Headers: `Content-Type: application/json`
- Body (raw, JSON):
```json
{
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "prompt": "Hello, vLLM!",
    "max_tokens": 50
}
```
หรือเรียกผ่านหน้า documentation ที่ `http://ip-address:8000/docs`

#### 1.9 ปิดเซิร์ฟเวอร์
เมื่อเสร็จสิ้นการทดสอบ สามารถหยุดเซิร์ฟเวอร์ได้โดยการกด `Ctrl + C` ใน Terminal ที่รันคำสั่ง `vllm serve`

---

### 2. Setup vLLM on RunPod (for Testing / Development)
สำหรับการทดสอบหรือพัฒนา คุณสามารถใช้บริการคลาวด์อย่าง RunPod ที่มี GPU ให้เช่าแบบรายชั่วโมงได้ง่ายๆ
#### 2.1 สร้าง Instance บน RunPod
1. เข้าไปที่ [RunPod.io](https://www.runpod.io/) แล้วสมัครสมาชิก
2. สร้าง Pod ใหม่ เลือก GPU ที่ต้องการ (เช่น RTX 3090, A100)
3. เลือก OS เป็น Ubuntu 22.04 LTS
4. ตั้งค่า Storage อย่างน้อย 20GB (สำหรับเก็บโมเดล)
5. เปิด Port 8000 (vLLM) และ 6333 (Qdrant) ในการตั้งค่าเครือข่าย (Network Settings)
6. สร้าง Pod และรอจนกว่าจะพร้อมใช้งาน

#### 2.2 เข้าไปเตรียมการครั้งแรก (ทำครั้งเดียว)
เปิด Web Terminal แล้วรันชุดคำสั่งนี้เพื่อสร้าง "บ้านถาวร" ใน Workspace
```bash
# 1. สร้าง Virtual Environment ใน Workspace (เพื่อลง vLLM ถาวร)
apt update && apt install -y python3-venv
python3 -m venv /workspace/my-ai-env

# 2. Activate และติดตั้ง vLLM (ขั้นตอนนี้จะนานหน่อย แต่ทำครั้งเดียวพอ!)
source /workspace/my-ai-env/bin/activate
pip install vllm
pip install --upgrade huggingface_hub

# 3. สร้างไฟล์ Config เก็บไว้ใน Workspace
mkdir -p /workspace/config
cat <<EOF > /workspace/config/vllm_supervisor.conf
[program:vllm-server]
# เรียก vLLM จากใน Workspace โดยตรง
command=/workspace/my-ai-env/bin/vllm serve Qwen/Qwen2.5-1.5B-Instruct --gpu-memory-utilization 0.90 --max-model-len 4096 --host 0.0.0.0 --port 8000
autostart=true
autorestart=true
stderr_logfile=/workspace/vllm.err
stdout_logfile=/workspace/vllm.log

[program:cloudflared]
command=cloudflared tunnel --url tcp://localhost:22
autostart=true
autorestart=true
stdout_logfile=/workspace/tunnel.log
EOF
```

#### 2.3 สร้าง Script กู้ชีพ (Recovery Script)
สร้างสคริปต์ง่ายๆ เพื่อกู้ชีพ vLLM และ Cloudflared Tunnel อัตโนมัติเมื่อเครื่องรีบูต
```bash
cat <<EOF > /workspace/start.sh
#!/bin/bash

echo "--- 1. Checking Dependencies ---"
# ติดตั้งของจำเป็น (ถ้ายังไม่มี)
apt-get update > /dev/null 2>&1
apt-get install -y supervisor nano curl > /dev/null 2>&1

# ติดตั้ง Cloudflared (ถ้ายังไม่มี)
if ! command -v cloudflared &> /dev/null; then
    echo "Installing Cloudflared..."
    curl -L --output cloudflared.deb https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-amd64.deb > /dev/null 2>&1
    dpkg -i cloudflared.deb > /dev/null 2>&1
    rm cloudflared.deb
fi

echo "--- 2. Setting up Configurations ---"
# ตั้งค่า SSH Key
mkdir -p /root/.ssh
if [ -n "\$PUBLIC_KEY" ]; then
    echo "\$PUBLIC_KEY" > /root/.ssh/authorized_keys
    chmod 600 /root/.ssh/authorized_keys
fi

# Link Config จาก Workspace มาที่ระบบ
mkdir -p /etc/supervisor/conf.d
# ลบ Link เดิมก่อนเพื่อความชัวร์
rm -f /etc/supervisor/conf.d/services.conf
ln -sf /workspace/config/vllm_supervisor.conf /etc/supervisor/conf.d/services.conf

echo "--- 3. Starting Supervisor ---"
# หยุดตัวเก่าถ้ามีค้างอยู่
pkill supervisord || true

# *** จุดที่แก้ไข: รัน supervisord โดยตรงแทนการใช้ service ***
/usr/bin/supervisord -c /etc/supervisor/supervisord.conf

# รอ 3 วินาทีให้ process มันขึ้นมาก่อน
sleep 3

# เช็คสถานะ
echo "--- Service Status ---"
supervisorctl status

echo "✅ System Restored from Workspace!"
EOF
```

#### 2.4 ทดสอบรันทันที (ไม่ต้อง Restart Pod) เพื่อดูว่าผ่านไหม
```bash
bash /workspace/start.sh
```

#### 2.5 วิธีตั้งค่าให้ RunPod รันเองอัตโนมัติเมื่อ Pod รีบูต
แก้ช่อง Docker Command ให้เป็น
```bash
bash /workspace/start.sh
```

#### 2.6 วิธีใช้งานหลังจาก Restart เสร็จ
พอเครื่องเปิดขึ้นมาใหม่ ให้รอสัก 1-2 นาที แล้วเปิด Web Terminal เข้าไปดู "ทางเข้าใหม่" ของเรา
```bash
grep -o 'tcp://.*' /workspace/tunnel.log
```
มันจะแสดงผลลัพธ์ประมาณนี้
```
tcp://instantly-creating-change-xxx.trycloudflare.com:12345
```

นี่คือ ทางเข้า SSH ส่วนตัวของคุณ ครับ! คุณสามารถเอาไปใช้ใน PowerShell ได้เลย
```powershell
ssh root@instantly-creating-change-xxx.trycloudflare.com -p 12345 -i ~/.ssh/id_ed25519
```

#### 2.7 เรียกใช้งาน vLLM บน RunPod
หลังจากติดตั้งเสร็จแล้ว คุณสามารถเรียกใช้งาน vLLM ผ่าน API 

- `/v1/chat/completions:` ใช้สำหรับ "สนทนา" (Chatbot) -> แนะนำตัวนี้
- `/v1/completions:` ใช้สำหรับ "เติมคำ" (Text Completion)

**ตัวอย่างการเรียกใช้งานแบบ Chat Completion:**

สำหรับ Linux / MacOS Terminal
```bash
curl -X POST "http://ip-address:8000/v1/chat/completions" \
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
Invoke-RestMethod -Uri "http://ip-address:8000/v1/chat/completions" -Method Post -Headers $headers -Body $body
```

สำหรับ Windows Command Prompt
```cmd
curl -X POST "http://ip-address:8000/v1/chat/completions" ^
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
- URL: `http://ip-address:8000/v1/chat/completions`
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
curl -X POST "http://ip-address:8000/v1/completions" \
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
Invoke-RestMethod -Uri "http://ip-address:8000/v1/completions" -Method Post -Headers $headers -Body $body
```
สำหรับ Windows Command Prompt
```cmd
curl -X POST "http://ip-address:8000/v1/completions" ^
     -H "Content-Type: application/json" ^
     -d "{
           \"model\": \"Qwen/Qwen2.5-1.5B-Instruct\",
           \"prompt\": \"Hello, vLLM!\",
           \"max_tokens\": 50
         }"
```

สำหรับทดสอบผ่าน Postman ให้ตั้งค่า:
- Method: POST
- URL: `http://ip-address:8000/v1/completions`
- Headers: `Content-Type: application/json`
- Body (raw, JSON):
```json
{
    "model": "Qwen/Qwen2.5-1.5B-Instruct",
    "prompt": "Hello, vLLM!",
    "max_tokens": 50
}
```
หรือเรียกผ่านหน้า documentation ที่ `http://ip-address:8000/docs`

#### 2.8 ปิดเซิร์ฟเวอร์
เมื่อเสร็จสิ้นการทดสอบ สามารถหยุดเซิร์ฟเวอร์ได้โดยการกด `Ctrl + C` ใน Terminal ที่รันคำสั่ง `vllm serve`

---

### 3. อธิบายหน้าที่ของแต่ละ Endpoint โดยแบ่งตามกลุ่มการใช้งาน

#### 3.1 กลุ่มมาตรฐาน OpenAI (พระเอกที่ใช้บ่อยที่สุด)
กลุ่มนี้ออกแบบมาให้ใช้งานเหมือน OpenAI API เป๊ะๆ เพื่อให้คุณเอาโค้ดที่เคยเขียนกับ GPT-3.5/4 มาเสียบใช้กับ vLLM ได้ทันที
- `/v1/chat/completions (POST):` สำหรับทำ **Chatbot** หรือการสนทนาโต้ตอบ (รับ input เป็น list ของข้อความ) แนะนำให้ใช้อันนี้เป็นหลัก
- `/v1/completions (POST):` สำหรับ เติมคำในช่องว่าง หรือแต่งเรื่องต่อจากข้อความเดิม (Text Completion) เหมาะกับงานที่ไม่ใช่บทสนทนา
- `/v1/models (GET):` ดูรายชื่อโมเดลทั้งหมดที่ Server นี้รันอยู่
- `/v1/embeddings (POST):` แปลงข้อความให้เป็นตัวเลข (Vector) สำหรับเอาไปทำระบบค้นหา (Search/RAG)

#### 3.2 กลุ่มเครื่องมือจัดการข้อความ (Tokenization)
ใช้สำหรับแปลงข้อความเป็นตัวเลข (Token IDs) หรือแปลงกลับ ซึ่งมีประโยชน์เวลาต้องการนับจำนวน Token ก่อนส่งเข้าโมเดล
- `/tokenize (POST):` แปลงข้อความเป็นโทเค็น (Tokenization) สำหรับตรวจสอบว่าโมเดลจะแบ่งข้อความอย่างไร
- `/detokenize (POST):` แปลงโทเค็นกลับเป็นข้อความ (Detokenization)

#### 3.3 กลุ่มตรวจสอบสถานะ Server (Monitoring & Health Check)
- `/health (GET):` ตรวจสอบว่า Server ยังทำงานอยู่หรือไม่ (Health Check)
- `/ping (GET/POST):` เหมือน health check เอาไว้ยิงเช็คว่า Server ตอบสนองไหม
- `/metrics (GET):` ดูสถิติการใช้งานต่างๆ ของ Server เช่น จำนวนคำขอที่รับเข้ามา, การใช้หน่วยความจำ ฯลฯ
- `/version (GET):` ดูเวอร์ชันของ vLLM ที่รันอยู่

#### 3.4 กลุ่มเอกสาร API (Documentation)
- `/docs:` หน้าเอกสาร API แบบอินเทอร์แอคทีฟ (Swagger UI) ที่ช่วยให้คุณทดสอบเรียกใช้งานแต่ละ Endpoint ได้ง่าย
- `/redoc:` หน้าเอกสาร API แบบอ่านง่าย (ReDoc UI) สำหรับดูรายละเอียดของแต่ละ Endpoint
- `/openapi.json:` ไฟล์ OpenAPI Specification (OAS) สำหรับใช้กับเครื่องมือสร้างเอกสาร API อื่นๆ สำหรับเอาไป import เข้า Postman

#### 3.5 กลุ่มฟีเจอร์พิเศษ (Advanced / Experimental)
- `/v1/audio/transcriptions & translations (POST):` สำหรับแปลงเสียงพูดเป็นข้อความ (Speech-to-Text) หรือแปลภาษาเสียง (Speech Translation) (ถ้าโมเดลรองรับ)
- `/rerank, /v1/rerank (POST):` สำหรับจัดลำดับความสำคัญของผลลัพธ์การค้นหาใหม่ (Reranking) ใช้ในงาน RAG ขั้นสูง
- `/score (POST):` สำหรับประเมินคะแนนความน่าจะเป็นของข้อความที่ป้อนเข้าไป (Text Scoring) เพื่อวัดความเหมาะสมของข้อความ
- `/pause, /resume (POST):` สำหรับหยุดชั่วคราวหรือกลับมาทำงานต่อของคำขอที่กำลังประมวลผล (ถ้าโมเดลรองรับ)

> สรุปสำหรับผู้เริ่มต้น: โฟกัสแค่ /v1/chat/completions ตัวเดียวก็เพียงพอสำหรับการสร้าง Chatbot เกือบทุกประเภทแล้ว 

---

### 4. Q & A Section - บทสรุปคำถามที่พบบ่อย

**Q1: vLLM รองรับโมเดลภาษาอะไรบ้าง?**
A1: vLLM รองรับโมเดลภาษาที่พัฒนาด้วย Hugging Face Transformers เป็นหลัก รวมถึงโมเดลที่ใช้สถาปัตยกรรม GPT, LLaMA, Qwen, และอื่นๆ ที่สามารถรันบน PyTorch ได้

**Q2: vLLM ใช้งานกับ GPU รุ่นไหนได้บ้าง?**
A2: vLLM รองรับการใช้งานกับ GPU ที่รองรับ CUDA ของ NVIDIA ทุกรุ่น รวมถึง Apple Silicon (M1/M2/M3) ผ่าน Metal Performance Shaders (MPS) แต่ประสิทธิภาพอาจแตกต่างกันไปตามรุ่น

**Q3: vLLM สามารถรันบน CPU ได้ไหม?**
A3: ได้ vLLM สามารถรันบน CPU ได้ แต่ประสิทธิภาพจะต่ำกว่าการรันบน GPU อย่างมาก จึงแนะนำให้ใช้ GPU สำหรับงานที่ต้องการประสิทธิภาพสูง

**Q4: Quantization คืออะไร และทำไมต้องใช้?**
A4: Quantization คือกระบวนการลดความแม่นยำของตัวเลขที่ใช้ในการคำนวณโมเดลภาษา เช่น การแปลงจาก 16-bit เป็น 8-bit เพื่อลดขนาดโมเดลและเพิ่มความเร็วในการประมวลผล ซึ่งช่วยให้สามารถรันโมเดลขนาดใหญ่บนฮาร์ดแวร์ที่มีหน่วยความจำจำกัดได้

**Q5: vLLM รองรับการทำ Quantization ไหม?**
A5: vLLM รองรับการทำ Quantization ผ่านการใช้โมเดลที่ถูก Quantized แล้ว เช่น โมเดลที่ใช้เทคนิค GPTQ หรือ AWQ เพื่อประหยัดหน่วยความจำและเพิ่มความเร็วในการประมวลผล

**Q6: การใช้ vLLM ถ้ามีหลาย model ai จะต้องทำอย่างไร?**
A6: สำหรับการใช้งาน vLLM ในกรณีที่มีหลาย Model AI (เช่น อยากใช้ทั้ง Qwen, Mistral, Llama 3) ต้องเข้าใจหลักการทำงานพื้นฐานของมันก่อน

**คำตอบสั้นๆ คือ:** vLLM แบบมาตรฐานจะ **"รับผิดชอบ 1 Model ต่อ 1 Process (คำสั่ง)"** ไม่สามารถรันคำสั่งเดียวแล้วรอรับ Request จากทุกโมเดลพร้อมกันได้เหมือน ChatGPT ที่สลับโมเดลไปมาได้ทันทีในหน้าเดียว (เว้นแต่จะใช้เทคนิคขั้นสูงอย่าง **LoRA** หรือเปิดหลาย Server)

> LoRA (Low-Rank Adaptation) คือเทคนิคการปรับแต่งโมเดลขนาดใหญ่โดยใช้พารามิเตอร์จำนวนน้อย ทำให้สามารถสร้างโมเดลย่อยที่มีความสามารถเฉพาะทางได้โดยไม่ต้องฝึกโมเดลหลักใหม่ทั้งหมด

**นี่คือ 4 วิธีในการจัดการเมื่อคุณมีหลายโมเดล:**

#### วิธีที่ 1: "สลับทีละตัว" (Sequential - ประหยัด VRAM ที่สุด) ⭐️

วิธีนี้เหมาะกับ RunPod หรือเครื่องที่มีการ์ดจอใบเดียว (เช่น RTX 3090 24GB) เพราะโมเดล AI กินแรมการ์ดจอเยอะ เราจะโหลดหลายตัวพร้อมกันไม่ได้

**ขั้นตอน:**
1. ติดตั้ง/ดาวน์โหลดไว้ก่อนได้: โมเดลจะถูกโหลดมาเก็บไว้ในเครื่อง (Disk) ครั้งแรกที่เรียกใช้ ครั้งต่อไปจะไม่เสียเวลาโหลด
2. ต้องปิดตัวเก่าก่อน: กด Ctrl+C เพื่อหยุด Server ตัวปัจจุบัน (คืนแรมการ์ดจอ)
3. รันคำสั่งใหม่: เปลี่ยนชื่อโมเดลในคำสั่ง

**ตัวอย่าง:**
```bash
# รอบแรกใช้ Qwen
vllm serve Qwen/Qwen2.5-1.5B-Instruct ...

# (กด Ctrl+C หยุด) แล้วเปลี่ยนเป็น Mistral
vllm serve mistralai/Mistral-7B-Instruct-v0.2 ...

# (กด Ctrl+C หยุด) แล้วเปลี่ยนเป็น Llama 3
vllm serve meta-llama/Llama-3-7B-Instruct ...
```

#### วิธีที่ 2: "เปิดพร้อมกันคนละ Port" (Parallel - ต้องมีแรมเหลือเยอะ)

ถ้าโมเดลที่คุณใช้ "ตัวเล็ก" (เช่น Qwen 1.5B กับ Phi-2) และแรมการ์ดจอ 24GB ของคุณพอใส่ทั้งคู่ คุณสามารถเปิด 2 Terminal แล้วรันแยก Port กันได้

**Terminal 1 (Port 8000 - Default):**
```bash
# สังเกตว่าผมลด gpu-utilization ลงเหลือ 0.4 (40%) เพื่อแบ่งที่ให้อีกตัว
vllm serve Qwen/Qwen2.5-1.5B-Instruct --port 8000 --gpu-memory-utilization 0.4
```
**Terminal 2 (Port 8001):**
```bash
# อีกตัวรันที่ Port 8001 และกินแรมอีก 40%
vllm serve microsoft/phi-2 --port 8001 --gpu-memory-utilization 0.4
```
เวลาเรียกใช้: คุณก็แค่ยิง API ไปที่ localhost:8000 หรือ localhost:8001 ตามโมเดลที่อยากใช้

#### วิธีที่ 3: วิธีที่ 3: ใช้ Multi-LoRA (ขั้นสูง - ใช้ Base Model ตัวเดียวแต่แปลงร่างได้) 🛠️
vLLM มีฟีเจอร์เด็ดคือ Multi-LoRA Serving ครับ เหมาะสำหรับกรณีที่คุณใช้ "Base Model ตัวเดียวกัน" (เช่น Llama 3) แต่มีหลายเวอร์ชันย่อย (เช่น ตัวนึงเก่งเขียนโค้ด ตัวนึงเก่งภาษาไทย)

กรณีนี้คุณรัน Server ครั้งเดียว แต่ตอนส่ง API Request สามารถระบุชื่อ Adapter ที่ต้องการได้เลย (vLLM จะสลับให้เสี้ยววินาที)

#### วิธีที่ 4: "ตั้ง Load Balancer" (Advanced - สำหรับ Production จริงจัง)
ถ้าคุณมีหลายโมเดล และต้องการให้ระบบเลือกโมเดลให้อัตโนมัติ (เช่น โมเดลเล็กตอบคำถามง่าย โมเดลใหญ่ตอบคำถามยาก) คุณอาจต้องตั้ง Load Balancer ขึ้นมา
- สร้าง API Gateway (เช่น Nginx, Traefik) ที่รับคำขอจากผู้ใช้
- เขียน Logic ใน Gateway ให้เลือกส่งคำขอไปยัง vLLM Instance ที่รันโมเดลต่างๆ ตามเงื่อนไขที่กำหนด (เช่น ตามประเภทคำถาม, ความยาวคำตอบ ฯลฯ)

---

### 5. LangChain Integration with vLLM
การเขียน Python เพื่อเชื่อมต่อ vLLM ผ่าน OpenAI Compatible API ด้วย LangChain ทำได้ง่ายมาก เพราะ vLLM รองรับ API แบบเดียวกับ OpenAI คุณสามารถใช้ `OpenAI` class ของ LangChain ได้เลย

#### 5.1 สร้าง folder ใหม่สำหรับโปรเจกต์
```bash
mkdir 01-langchain-vllm
cd 01-langchain-vllm
```

#### 5.2 รู้จัก UV

**uv** คือ Python package manager ที่รวดเร็วมากและเขียนด้วย Rust สร้างโดยทีม Astral (ทีมเดียวกับที่สร้าง ruff) uv ออกแบบมาเพื่อแทนที่เครื่องมือต่างๆ เช่น:

- `pip`
- `pip-tools`
- `pipx`
- `poetry`
- `pyenv`
- `virtualenv`
- และอื่นๆ

#### 5.3 จุดเด่นของ uv

1. **เร็วมาก** - เร็วกว่า package manager แบบดั้งเดิมหลายเท่า
2. **รองรับได้ดี** - สามารถใช้ร่วมกับเครื่องมือ Python อื่นๆ ได้
3. **จัดการ dependencies** - ใช้ `pyproject.toml` และ `uv.lock` ในการจัดการ dependencies

ตรวจสอบว่าคุณได้ติดตั้ง Python และ uv เรียบร้อยแล้ว โดยใช้คำสั่งต่อไปนี้ในเทอร์มินัลหรือคอมมานด์พรอมต์
```bash
# ตรวจสอบ Python
python --version
# หรือ
python3 --version
# ตรวจสอบ uv
uv --version
```
ถ้ายังไม่ได้ติดตั้ง Python หรือ uv ให้ทำการติดตั้งตามขั้นตอนในหัวข้อ "Installing Tools and Configurations"

#### 5.4 ทำการ Initialize uv ในโฟลเดอร์โปรเจกต์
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
name = "01-langchain-vllm"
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

#### 5.5 ติดตั้ง LangChain และ LangChain OpenAI Adapter
```bash
uv add langchain langchain-openai
```
**อธิบาย:**
- langchain: ไลบรารีสำหรับการสร้างแอปพลิเคชันที่ใช้ LLM
- langchain-openai: อแดปเตอร์สำหรับเชื่อมต่อ LangChain กับ OpenAI API (ซึ่ง vLLM รองรับ)


คำสั่งนี้จะเพิ่ม dependencies ของ LangChain และ LangChain OpenAI Adapter ลงในไฟล์ `pyproject.toml` และติดตั้งแพ็กเกจเหล่านั้นใน Virtual Environment ของโปรเจกต์ สามารถเช็ครายการแพ็กเกจที่ติดตั้งได้โดยรันคำสั่ง:
```bash
uv pip tree
```
จะแสดงรายการแพ็กเกจทั้งหมดที่ติดตั้งใน Virtual Environment ของโปรเจกต์

#### 5.6 สร้างสคริปต์ Python เพื่อเชื่อมต่อกับ vLLM
สร้างไฟล์ `01_connect_vllm.py` ในโฟลเดอร์โปรเจกต์ และเพิ่มโค้ดต่อไปนี้ลงไป:
```python
from langchain_openai import ChatOpenAI

# เชื่อมต่อ vLLM เหมือน OpenAI แต่เปลี่ยน base_url
llm = ChatOpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",  # vLLM ไม่ตรวจ key
    model="Qwen/Qwen2.5-1.5B-Instruct",
    temperature=0.7 # ค่าความคิดสร้างสรรค์ (0-1 ค่ามากคิดเยอะขึ้น หลอนขึ้น)
)

response = llm.invoke("สวัสดีครับ แนะนำตัวหน่อย")
print(response.content)
```

#### 5.7 รันสคริปต์ Python
```bash
uv run python 01_connect_vllm.py
```
ถ้าทุกอย่างถูกต้อง คุณจะเห็นผลลัพธ์ที่ได้จาก vLLM แสดงออกมาทางหน้าจอ

#### 5.8 ทดสอบผ่าน Curl
เปิด Terminal แล้วรันคำสั่งนี้:

**สำหรับ Linux / MacOS Terminal**
```bash
curl -X POST "http://localhost:8000/v1/chat/completions" \
     -H "Content-Type: application/json" \
     -d '{
            "model": "Qwen/Qwen2.5-1.5B-Instruct",
            "messages": [
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": "สวัสดีครับ แนะนำตัวหน่อย"}
            ],
            "max_tokens": 100,
            "temperature": 0.7
         }'
```
**สำหรับ Windows PowerShell**
```powershell
$headers = @{ "Content-Type" = "application/json" }
$body = @{
    model = "Qwen/Qwen2.5-1.5B-Instruct"
    messages = @(
        @{ role = "system"; content = "You are a helpful assistant." }
        @{ role = "user"; content = "สวัสดีครับ แนะนำตัวหน่อย" }
    )
    max_tokens = 100
    temperature = 0.7
} | ConvertTo-Json
Invoke-RestMethod -Uri "http://localhost:8000/v1/chat/completions" -Method Post -Headers $headers -Body $body
```
**สำหรับ Windows Command Prompt**
```cmd
curl -X POST "http://localhost:8000/v1/chat/completions" ^
     -H "Content-Type: application/json" ^
     -d "{
            \"model\": \"Qwen/Qwen2.5-1.5B-Instruct\",
            \"messages\": [
                {\"role\": \"system\", \"content\": \"You are a helpful assistant.\"},
                {\"role\": \"user\", \"content\": \"สวัสดีครับ แนะนำตัวหน่อย\"}
            ],
            \"max_tokens\": 100,
            \"temperature\": 0.7
         }"
```


#### 5.9 ทดสอบผ่าน Postman
เปิด Postman แล้วสร้างคำขอใหม่ (New Request) ดังนี้:
- Method: POST
- URL: `http://localhost:8000/v1/chat/completions`
- Headers:
  - Key: `Content-Type`, Value: `application/json`
- Body: เลือก `raw` และใส่ JSON ดังนี้:
```json
{
  "model": "Qwen/Qwen2.5-1.5B-Instruct",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "สวัสดีครับ แนะนำตัวหน่อย"}
  ],
  "max_tokens": 100,
  "temperature": 0.7
}
```
กด Send แล้วดูผลลัพธ์ที่ได้จาก vLLM

---

### 6. Basic LangChain Example

#### 6.1 LangChain with Prompt Template
สร้างไฟล์ `02_langchain_basic.py` ในโฟลเดอร์ `01-langchain-vllm` และเพิ่มโค้ดต่อไปนี้ลงไป:

```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

# ตั้งค่า LLM ให้เชื่อมต่อกับ vLLM
llm = ChatOpenAI(
    # base_url="http://localhost:8000/v1",
    base_url="https://cool-garlics-mix.loca.lt/v1",
    api_key="EMPTY",
    model="Qwen/Qwen2.5-1.5B-Instruct",
    temperature=0.7
)

# สร้าง Prompt Template
template = ChatPromptTemplate.from_template(
    "ช่วยแปลประโยคนี้เป็นภาษา{language}: {text}"
)

# เติมคำ
prompt = template.invoke({"language": "ญี่ปุ่น", "text": "ฉันชอบเขียนโค้ด"})

# เรียก LLM
response = llm.invoke(prompt)
print(response.content)
```
อธิบายโค้ด:
- เราใช้ `ChatOpenAI` เพื่อเชื่อมต่อกับ vLLM ผ่าน OpenAI Compatible API
- สร้าง Prompt Template ที่รับพารามิเตอร์ `language` และ `text`
- เติมคำใน Prompt ด้วยข้อมูลที่ต้องการ

**รันสคริปต์ Python**
```bash
uv run 02_langchain_basic.py
```
ถ้าทุกอย่างถูกต้อง คุณจะเห็นผลลัพธ์ที่ได้จาก vLLM แสดงออกมาทางหน้าจอ

#### 6.2 LangChain with Simple Chain
สร้างไฟล์ `03_langchain_simple_chain.py` ในโฟลเดอร์ `01-langchain-vllm` และเพิ่มโค้ดต่อไปนี้ลงไป:
```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    base_url="http://localhost:8000/v1",
    api_key="EMPTY",
    model="Qwen/Qwen2.5-1.5B-Instruct",
    temperature=0.7
)

prompt = ChatPromptTemplate.from_template(
    "ขอ 3 เมนูอาหารทำง่าย สำหรับวัตถุดิบ: {ingredient}")
parser = StrOutputParser()  # แปลง Output เป็น String ทันที

# ต่อ Chain ด้วย LCEL (Pipe Syntax)
# LCEL = LangChain Expression Language
chain = prompt | llm | parser

print(chain.invoke({"ingredient": "ไข่ไก่"}))
```
อธิบายโค้ด:
- เราใช้ `ChatOpenAI` เพื่อเชื่อมต่อกับ vLLM ผ่าน OpenAI Compatible API
- สร้าง Prompt Template ที่รับพารามิเตอร์ `ingredient`
- ใช้ `StrOutputParser` เพื่อแปลงผลลัพธ์เป็นสตริง
- สร้าง Chain โดยใช้ LCEL (LangChain Expression Language) เพื่อเชื่อมต่อ Prompt, LLM, และ Parser เข้าด้วยกัน

**รันสคริปต์ Python**
```bash
uv run 03_langchain_simple_chain.py
```
ถ้าทุกอย่างถูกต้อง คุณจะเห็นผลลัพธ์ที่ได้จาก vLLM แสดงออกมาทางหน้าจอ

#### 6.3 LangChain with Custom Function
สร้างไฟล์ `04_langchain_custom_function.py` ในโฟลเดอร์ `01-langchain-vllm` และเพิ่มโค้ดต่อไปนี้ลงไป:
```python
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    # base_url="http://localhost:8000/v1",
    base_url="https://cool-garlics-mix.loca.lt/v1",
    api_key="EMPTY",
    model="Qwen/Qwen2.5-1.5B-Instruct",
    temperature=0.7
)

def summarize_text(text: str) -> str:
    prompt = ChatPromptTemplate.from_template(
        "ช่วยสรุปข้อความนี้ให้หน่อย: {text}"
    )
    filled_prompt = prompt.invoke({"text": text})
    response = llm.invoke(filled_prompt)
    return response.content

input_text = "vLLM เป็นระบบที่ช่วยให้เราสามารถรันโมเดลภาษาขนาดใหญ่ได้อย่างมีประสิทธิภาพ โดยใช้เทคนิคต่างๆ เช่น การจัดการหน่วยความจำ GPU และการทำ Quantization"
summary = summarize_text(input_text)

print("สรุป:", summary)
```
อธิบายโค้ด:
- เราใช้ `ChatOpenAI` เพื่อเชื่อมต่อกับ vLLM ผ่าน OpenAI Compatible API
- สร้างฟังก์ชัน `summarize_text` ที่รับข้อความและส่งไปยัง vLLM เพื่อสรุปข้อความนั้น
- เรียกใช้ฟังก์ชันและแสดงผลลัพธ์

**รันสคริปต์ Python**
```bash
uv run 04_langchain_custom_function.py
```
ถ้าทุกอย่างถูกต้อง คุณจะเห็นผลลัพธ์ที่ได้จาก vLLM แสดงออกมาทางหน้าจอ

#### 6.4 LangChain with Memory

**อัพเดท dependencies**
```toml
dependencies = [
    "langchain>=0.3.0,<1.0.0",
    "langchain-community>=0.3.0",
    "langchain-openai>=0.2.0",
]
```
**รันคำสั่ง**
```bash
uv sync
```
> เนื่องจากเราจะใช้ Memory Module ซึ่งอยู่ใน langchain-community จึงต้องเพิ่ม dependency ตัวนี้เข้าไป

สร้างไฟล์ `05_langchain_with_memory.py` ในโฟลเดอร์ `01-langchain-vllm` และเพิ่มโค้ดต่อไปนี้ลงไป:
```python
from langchain_core.prompts import ChatPromptTemplate
from langchain.memory import ConversationBufferMemory
from langchain_openai import ChatOpenAI

llm = ChatOpenAI(
    # base_url="http://localhost:8000/v1",
    base_url="https://cool-garlics-mix.loca.lt/v1",
    api_key="EMPTY",
    model="Qwen/Qwen2.5-1.5B-Instruct",
    temperature=0.7
)

memory = ConversationBufferMemory()
prompt = ChatPromptTemplate.from_template(
    "นี่คือบทสนทนาก่อนหน้านี้: {history}\n"
    "ตอนนี้ผู้ใช้ถามว่า: {user_input}\n"
    "ตอบกลับอย่างเหมาะสม"
)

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
print(f"User: เมื่อกี้ฉันบอกว่าฉันชื่ออะไร")
response = chat_with_memory("เมื่อกี้ฉันบอกว่าฉันชื่ออะไร")
print(f"AI: {response}")

# แอบดูสิ่งที่อยู่ในสมอง AI ตอนนี้
print("\n=== สิ่งที่อยู่ใน Memory ===")
print(memory.buffer) 
print("==========================")
```
> ConversationBufferMemory คือคลาสที่ใช้เก็บประวัติการสนทนาในรูปแบบบัฟเฟอร์ (Buffer) ทำให้เราสามารถเรียกดูและใช้ประวัติการสนทนาได้ง่าย โดยจะเก็บข้อความที่ผู้ใช้และโมเดลพูดคุยกันไว้ในหน่วยความจำชั่วคราวของโปรแกรม

อธิบายโค้ด:
- เราใช้ `ChatOpenAI` เพื่อเชื่อมต่อกับ vLLM ผ่าน OpenAI Compatible API
- ใช้ `ConversationBufferMemory` เพื่อเก็บประวัติการสนทนา
- สร้างฟังก์ชัน `chat_with_memory` ที่รับข้อความจากผู้ใช้และตอบกลับโดยใช้ประวัติการสนทนา
- ทดลองสนทนาและทดสอบความจำของโมเดล

**รันสคริปต์ Python**
```bash
uv run 05_langchain_with_memory.py
```
ถ้าทุกอย่างถูกต้อง คุณจะเห็นผลลัพธ์ที่ได้จาก vLLM แสดงออกมาทางหน้าจอ

### สรุป
ในบทความนี้เราได้เรียนรู้วิธีการติดตั้งและใช้งาน vLLM บน RunPod พร้อมทั้งการตั้งค่าให้รันอัตโนมัติเมื่อรีบูตเครื่อง นอกจากนี้ยังได้สำรวจ Endpoint ต่างๆ ของ vLLM และวิธีการใช้งานผ่าน LangChain เพื่อสร้างแอปพลิเคชันที่ใช้โมเดลภาษาขนาดใหญ่ได้อย่างมีประสิทธิภาพ หวังว่าคุณจะได้รับประโยชน์จากบทความนี้และสามารถนำไปประยุกต์ใช้ในงานของคุณได้ครับ!