# Thai Tourism RAG System

A production-ready **Retrieval-Augmented Generation (RAG)** system for Thai tourism information, featuring dual-mode intelligence with automatic query complexity detection.

## Key Features

- **Dual-Mode RAG System** - Automatically switches between fast DSPy-optimized RAG for simple queries and ReAct Agent with tools for complex queries
- **Hybrid Search** - Combines BM25 keyword search with vector similarity (kNN) using OpenSearch
- **Cross-Encoder Reranking** - Improves retrieval accuracy with BGE-Reranker-v2-m3
- **Conversational Memory** - Maintains context across multi-turn conversations
- **Multi-Interface** - Streamlit web UI and FastAPI REST endpoints

## Tech Stack

| Category | Technologies |
|----------|-------------|
| **LLM Framework** | DSPy, OpenAI GPT-4o |
| **Search Engine** | OpenSearch (Hybrid BM25 + kNN) |
| **Embeddings** | Sentence-Transformers (Multilingual) |
| **Reranking** | BGE-Reranker-v2-m3 |
| **Backend** | FastAPI, Pydantic v2 |
| **Frontend** | Streamlit |
| **Configuration** | Pydantic-Settings, python-dotenv |

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    User Query                           │
└─────────────────┬───────────────────────────────────────┘
                  │
                  ▼
┌─────────────────────────────────────────────────────────┐
│              Query Complexity Detector                  │
└─────────┬───────────────────────────────────┬───────────┘
          │                                   │
    Simple Query                        Complex Query
          │                                   │
          ▼                                   ▼
┌─────────────────────┐         ┌─────────────────────────┐
│   DSPy RAG Module   │         │   ReAct Agent + Tools   │
│   (Optimized)       │         │   - Search Tool         │
└─────────┬───────────┘         │   - Geo Tools           │
          │                     │   - Comparison Tool     │
          │                     └───────────┬─────────────┘
          │                                 │
          └─────────────┬───────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│                  Hybrid Search Pipeline                 │
│  ┌──────────┐  ┌──────────┐  ┌──────────────┐          │
│  │   BM25   │  │  Vector  │  │  Cross-Encoder│          │
│  │  Search  │  │   kNN    │  │   Reranking   │          │
│  └──────────┘  └──────────┘  └──────────────┘          │
└─────────────────────────────────────────────────────────┘
                        │
                        ▼
┌─────────────────────────────────────────────────────────┐
│                    OpenSearch                           │
│              (Thai Tourism Index)                       │
└─────────────────────────────────────────────────────────┘
```

## Project Structure

```
├── app/
│   ├── agents/                 # ReAct Agent & Tools
│   │   ├── react_agent.py      # ReAct reasoning loop
│   │   ├── tools.py            # Tourism-specific tools
│   │   ├── geo_tools.py        # Geographic utilities
│   │   └── conversational_agent.py
│   ├── retrieval/              # Search & Ranking
│   │   ├── hybrid_search.py    # BM25 + Vector search
│   │   ├── reranker.py         # Cross-encoder reranking
│   │   └── search_pipeline.py  # Orchestration
│   ├── dspy_modules/           # DSPy Optimization
│   │   ├── modules.py          # RAG module definition
│   │   └── signatures.py       # DSPy signatures
│   ├── ui/
│   │   └── streamlit_app.py    # Web interface
│   ├── api/
│   │   └── fastapi_app.py      # REST API
│   ├── utils/
│   │   ├── config.py           # Pydantic settings
│   │   ├── llm_client.py       # LLM wrapper
│   │   └── logger.py           # Logging setup
│   └── complete_agent.py       # Main agent orchestrator
├── data/
│   └── raw/brochures/          # Tourism data & indexing
├── requirements.txt
├── .env.example
└── LICENSE
```

## Quick Start

### 1. Prerequisites

- Python 3.9+
- Docker (for OpenSearch)
- OpenAI API key

### 2. Start OpenSearch

```bash
docker run -d --name opensearch \
  -p 9200:9200 -p 9600:9600 \
  -e "discovery.type=single-node" \
  -e "plugins.security.disabled=true" \
  opensearchproject/opensearch:latest
```

Verify: `curl http://localhost:9200`

### 3. Setup Environment

```bash
# Create virtual environment
python -m venv venv
venv\Scripts\activate  # Windows
# source venv/bin/activate  # Linux/Mac

# Install dependencies
pip install -r requirements.txt

# Configure environment
cp .env.example .env
# Edit .env with your API keys
```

### 4. Index Data

```bash
cd data/raw/brochures
python run_full_pipeline.py <filename.md>
```

Tourism data available at: [Google Drive](https://drive.google.com/drive/folders/1juTY1jB0Z4Q-qUDuaJ1h3UsDzi1nC9IT?usp=sharing)

### 5. Run Application

**Streamlit UI:**
```bash
streamlit run app/ui/streamlit_app.py
```
Open http://localhost:8501

**FastAPI Backend:**
```bash
uvicorn app.api.fastapi_app:app --reload
```
Open http://localhost:8000/docs

## Configuration

All settings are managed via environment variables (see `.env.example`):

| Variable | Description | Default |
|----------|-------------|---------|
| `API_PROVIDER` | LLM provider (openai/anthropic/openrouter) | openai |
| `OPENAI_API_KEY` | OpenAI API key | **(required)** |
| `AGENT_MODEL` | LLM model name | gpt-4o |
| `EMBEDDING_MODEL` | Sentence transformer model | paraphrase-multilingual-MiniLM-L12-v2 |
| `RERANKER_MODEL` | Cross-encoder model | BAAI/bge-reranker-v2-m3 |
| `OPENSEARCH_HOST` | OpenSearch host | localhost |
| `OPENSEARCH_PORT` | OpenSearch port | 9200 |
| `ENABLE_RERANKING` | Enable cross-encoder reranking | true |

## Skills Demonstrated

- **NLP & Information Retrieval** - Hybrid search, semantic embeddings, cross-encoder reranking
- **LLM Engineering** - DSPy optimization, prompt engineering, ReAct agent design
- **System Design** - Dual-mode architecture, automatic routing, modular components
- **Software Engineering** - Clean architecture, type hints, configuration management
- **API Development** - FastAPI REST endpoints with Pydantic validation
- **DevOps** - Docker, environment management, logging

## License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

---

*Built as part of NLP coursework to demonstrate end-to-end RAG system development with modern LLM techniques.*
