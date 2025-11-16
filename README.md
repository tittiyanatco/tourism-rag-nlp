# Thai Tourism RAG System

ระบบ RAG (Retrieval-Augmented Generation) สำหรับข้อมูลการท่องเที่ยวไทย ใช้ OpenSearch + DSPy + LLM

## Quick Start

### 1. ติดตั้ง OpenSearch (Docker)

```bash
docker run -d --name opensearch \
  -p 9200:9200 -p 9600:9600 \
  -e "discovery.type=single-node" \
  -e "plugins.security.disabled=true" \
  opensearchproject/opensearch:latest
```

ตรวจสอบ: `curl http://localhost:9200`

> **Note:** เราปิด security plugin (`plugins.security.disabled=true`) เพื่อให้ใช้งานง่ายในการทดสอบ

### 2. Setup Environment

```bash
# สร้าง virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# ติดตั้ง dependencies
pip install -r requirements.txt

# ตั้งค่า environment
copy .env.example .env
# แก้ไข .env ใส่ API key ของคุณ
```

### 3. Index ข้อมูล

```bash
cd data/raw/brochures
python run_full_pipeline.py ตามด้วยชื่อไฟล์

โหลด .md ได้ที่ https://drive.google.com/drive/folders/1juTY1jB0Z4Q-qUDuaJ1h3UsDzi1nC9IT?usp=sharing
```

### 4. รัน Application

**Streamlit UI:**
```bash
streamlit run app/ui/streamlit_app.py
```
เปิด http://localhost:8501

**FastAPI Backend:**
```bash
uvicorn app.api.fastapi_app:app --reload
```
เปิด http://localhost:8000/docs

## โครงสร้างโปรเจค

```
├── app/
│   ├── ui/streamlit_app.py      # Web UI
│   ├── api/fastapi_app.py       # REST API
│   ├── retrieval/               # Hybrid search + reranking
│   ├── dspy_modules/            # DSPy optimization
│   └── utils/config.py          # Configuration
├── data/raw/brochures/          # ข้อมูล + indexing scripts
├── requirements.txt
└── .env.example
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENAI_API_KEY` | OpenAI API key | **(required)** |
| `AGENT_MODEL` | LLM model | gpt-4o |
| `EMBEDDING_MODEL` | Embedding model | sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 |
| `OPENSEARCH_HOST` | OpenSearch host | localhost |
| `OPENSEARCH_PORT` | OpenSearch port | 9200 |
| `OPENSEARCH_INDEX_NAME` | Index name | thai_tourism_full |

## Note

- ต้องการ Python 3.9+
- OpenSearch ต้องรันก่อนใช้งาน
- ข้อมูลต้อง index ก่อนถาม-ตอบได้
