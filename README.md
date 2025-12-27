# 🏛️ Vietnamese Legal RAG System

<div align="center">

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)
![Status](https://img.shields.io/badge/Status-Production%20Ready-brightgreen.svg)
![CUDA](https://img.shields.io/badge/CUDA-11.8+-orange.svg)

**Hệ thống tư vấn pháp luật Việt Nam sử dụng RAG (Retrieval-Augmented Generation)**

[Tính năng](#-tính-năng-chính) • [Cài đặt](#-quick-install) • [Benchmark](#-benchmark-results) • [Documentation](#-documentation)

</div>

---

## 📖 Giới thiệu

Hệ thống **Vietnamese Legal RAG** là giải pháp AI tiên tiến cho việc tư vấn và tra cứu pháp luật Việt Nam. Sử dụng kiến trúc RAG kết hợp với các mô hình ngôn ngữ lớn (LLM), hệ thống có thể trả lời chính xác các câu hỏi pháp lý với trích dẫn điều luật cụ thể.

### 🎯 Đặc điểm Chính

✅ **100% Local & Free** - Chạy hoàn toàn offline, không phụ thuộc API cloud  
✅ **GPU Accelerated** - Tận dụng tối đa GPU NVIDIA (RTX 3050/4050+)  
✅ **Vietnamese Optimized** - Embedding model tối ưu cho tiếng Việt pháp lý  
✅ **307K Legal Chunks** - Database pháp luật Việt Nam phong phú  
✅ **Multi-file Upload** - Upload và phân tích nhiều file PDF/TXT  
✅ **Citation Format** - Trích dẫn chuẩn "Điều X, Khoản Y, Điểm Z"

---

## 🏗️ Kiến trúc Hệ thống

```
┌─────────────────────────────────────────────────────────────┐
│               Chainlit UI (chatbot_demo.py)                 │
│          Upload PDF/TXT → Ask Legal Questions               │
└─────────────────────┬───────────────────────────────────────┘
                      │
        ┌─────────────┴──────────────┐
        │                            │
        ▼                            ▼
┌───────────────┐            ┌──────────────────┐
│ File Upload   │            │ Legal RAG        │
│ Legal Chunker │            │ Pipeline         │
└───────┬───────┘            └──────┬───────────┘
        │                           │
        ▼                           ▼
┌─────────────────────────────────────────────────┐
│   DEk21_hcmute Embeddings (GPU + Vietnamese)    │
│   • 768D vectors optimized for Vietnamese       │
│   • ~0.5GB VRAM                                 │
└─────────────────────┬───────────────────────────┘
                      │
        ┌─────────────┴──────────────┐
        ▼                            ▼
┌───────────────┐            ┌───────────────────┐
│ Dense Search  │            │ BM25 Sparse       │
│ (Semantic)    │            │ (Keyword)         │
└───────┬───────┘            └───────┬───────────┘
        │                            │
        └──────────┬─────────────────┘
                   ▼
         ┌─────────────────┐
         │   RRF Fusion    │
         │   (Hybrid)      │
         └────────┬────────┘
                  │
                  ▼ (Optional)
         ┌─────────────────┐
         │ Cross-Encoder   │
         │ BGE-Reranker    │
         └────────┬────────┘
                  │
                  ▼
        ┌─────────────────┐
        │  Qwen 2.5:3B    │
        │ (Local LLM GPU) │
        │ via Ollama      │
        └─────────────────┘
```

---

## ✨ Tính năng chính

### 🔍 Retrieval (Tìm kiếm)
| Feature | Description |
|---------|-------------|
| **Hybrid Search** | Kết hợp Dense Vector + BM25 Sparse với RRF Fusion |
| **Vietnamese Embedding** | DEk21_hcmute_embedding (768D, tối ưu tiếng Việt) |
| **Cross-Encoder Reranking** | BAAI/bge-reranker-v2-m3 (tùy chọn) |
| **Intent Classification** | Tự động phân loại câu hỏi để tối ưu search weights |

### 🤖 Generation (Sinh câu trả lời)
| Feature | Description |
|---------|-------------|
| **Multi-LLM Support** | Ollama (local), Gemini (cloud), HuggingFace |
| **Legal Prompt Engineering** | Prompt tối ưu cho Q&A pháp luật |
| **Citation Formatting** | Tự động format "Điều X, Khoản Y, Điểm Z" |
| **100% GPU Acceleration** | Tối ưu VRAM cho RTX 3050/4050+ |

### 📄 Document Processing
| Feature | Description |
|---------|-------------|
| **Multi-file Upload** | Upload nhiều file PDF/TXT cùng lúc |
| **Legal-aware Chunking** | Chia chunk theo cấu trúc: Chương → Điều → Khoản → Điểm |
| **Search Modes** | `/legal`, `/file`, `/both` |

---

## 📊 Benchmark Results

Đánh giá trên **ALQAC Dataset** (530 Q&A pairs về pháp luật Việt Nam):

| Category | Metric | Score |
|----------|--------|-------|
| **Retrieval** | MRR | 0.873 |
| | Recall@5 | 0.920 |
| | Hit Rate@10 | 0.930 |
| **Generation** | Exact Match | 0.454 |
| | F1 Score | 0.562 |
| | BERTScore F1 | 0.827 |
| **Performance** | Retrieval Time | 0.5-1.5s |
| | Generation Time | 3-8s |
| | Total VRAM | ~3GB |

---

## 🚀 Quick Install

```powershell
# 1. Clone repository
git clone https://github.com/your-repo/rag-bge-chroma-gemini.git
cd rag-bge-chroma-gemini

# 2. Create virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt

# 4. Start Qdrant (Docker)
docker run -d --name qdrant -p 6333:6333 qdrant/qdrant

# 5. Pull Ollama model
ollama pull qwen2.5:3b

# 6. Run chatbot
chainlit run chatbot_demo.py -w
```

Mở browser: **http://localhost:8000**

---

## ⚙️ Configuration (.env)

```env
# LLM Provider
LLM_PROVIDER=ollama
OLLAMA_MODEL=qwen2.5:3b
OLLAMA_NUM_GPU=999              # Force 100% GPU

# Embedding
EMBEDDING_MODEL=huyydangg/DEk21_hcmute_embedding
EMBEDDING_DEVICE=cuda

# Vector Database
QDRANT_USE_SERVER=true
QDRANT_HOST=localhost
QDRANT_PORT=6333

# Reranker (optional)
USE_RERANKER=false
RERANKER_MODEL=BAAI/bge-reranker-v2-m3

# Retrieval
TOP_K=10
```

---

## 📁 Project Structure

```
rag-bge-chroma-gemini/
├── 📄 chatbot_demo.py          # Main chatbot application
├── 📄 demo_reranker.py         # Reranker demo script
├── 📄 requirements.txt         # Python dependencies
├── 📄 .env                     # Environment configuration
│
├── 📁 src/                     # Core modules
│   ├── embeddings.py           # Embedding model wrapper
│   ├── legal_rag_pipeline.py   # Main RAG pipeline
│   ├── qdrant_store.py         # Vector database interface
│   ├── query_intent.py         # Intent classification
│   ├── reranker.py             # Cross-encoder reranking
│   └── legal_chunker_v2.py     # Document chunking
│
├── 📁 scripts/                 # Utility scripts
│   ├── benchmark_alqac.py      # ALQAC benchmark
│   └── load_csv_to_qdrant.py   # Data loading
│
├── 📁 docs/                    # Documentation
│   ├── SETUP_GUIDE.md          # Detailed setup guide
│   └── CONFIG_AND_PROMPTS.md   # Configuration reference
│
└── 📁 benchmark_results/       # Benchmark outputs
```

---

## 📚 Documentation

| Document | Description |
|----------|-------------|
| [SETUP_GUIDE.md](docs/SETUP_GUIDE.md) | Hướng dẫn cài đặt và cấu hình chi tiết |
| [CONFIG_AND_PROMPTS.md](CONFIG_AND_PROMPTS.md) | Tham khảo cấu hình và prompts |
| [DEMO_GUIDE.md](DEMO_GUIDE.md) | Hướng dẫn sử dụng demo |

---

## 🔧 Usage Examples

### Run Chatbot Demo

```powershell
.\.venv\Scripts\Activate.ps1
$env:OLLAMA_NUM_GPU="999"
docker start qdrant
chainlit run chatbot_demo.py -w
```

### Run Benchmark

```powershell
python scripts/benchmark_alqac.py --csv ALQAC.csv --sample 100
```

### Demo Reranker

```powershell
python demo_reranker.py --query "Tội tham nhũng bị phạt bao nhiêu năm?"
python demo_reranker.py --interactive
```

---

## 🙏 Acknowledgments

- **DEk21_hcmute_embedding** - Vietnamese legal embedding model
- **BAAI/bge-reranker-v2-m3** - Multilingual cross-encoder
- **Qdrant** - High-performance vector database
- **Ollama** - Local LLM runtime
- **Chainlit** - Modern chat UI framework

---

<div align="center">

**Made with ❤️ for Vietnamese Legal Tech**

</div>


---

## 📊 Performance Metrics

### Embeddings Performance

| Metric | Value |
|--------|-------|
| **Model** | BGE-M3 (560M params) |
| **Device** | CUDA (RTX 4050) |
| **Precision** | FP16 |
| **Speed** | 50-70 texts/second |
| **VRAM Usage** | 2-3GB |
| **Vietnamese Accuracy** | 85-90% ⭐⭐⭐⭐⭐ |

### LLM Performance

| Metric | Value |
|--------|-------|
| **Model** | Qwen 2.5 3B |
| **Device** | CUDA (RTX 4050) |
| **Speed** | 40-50 tokens/second |
| **VRAM Usage** | 2GB |
| **Latency** | ~1-2s per response |

### End-to-End Query Performance

```
Total Query Time: ~1-2 seconds
├─ Embedding query: 0.02-0.05s
├─ Vector search: 0.01-0.02s
└─ LLM generation: 1-2s
```

---

## 🚀 Hướng dẫn Cài đặt

### Bước 1: Cài đặt Dependencies

```powershell
# Clone repository
git clone <your-repo>
cd rag-bge-chroma-gemini

# Tạo virtual environment
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install dependencies
pip install -r requirements.txt
```

### Bước 2: Cài đặt PyTorch với CUDA

```powershell
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### Bước 3: Cài đặt Ollama

1. Download từ: https://ollama.com/download/windows
2. Install và chọn **GPU Local mode**
3. Pull model:
```powershell
ollama pull qwen2.5:3b
```

### Bước 4: Cấu hình

Tạo file `.env` (hoặc copy từ `.env.example`):

```bash
cp .env.example .env
# Edit với config phù hợp
```

### Bước 5: Chạy ứng dụng

```powershell
streamlit run app.py
```

Truy cập: http://localhost:8501

---

## 📖 Hướng dẫn Sử dụng

### Upload Tài liệu

1. Click **"Browse files"** ở sidebar
2. Chọn file PDF hoặc TXT
3. Đợi hệ thống embedding (lần đầu ~2-3 phút để download model)
4. Thấy thông báo **"Đã nạp file"** → Thành công

### Hỏi đáp

1. Nhập câu hỏi vào text area
2. Click **"Hỏi"**
3. Xem câu trả lời + ngữ cảnh được sử dụng

### Quản lý File

- **Xem danh sách**: Files đã upload hiện ở sidebar
- **Xóa file**: Click nút **"Xóa"** bên cạnh tên file

---

## 🔍 Kiến trúc Components

### 1. Embeddings (`src/embeddings.py`)

**Chức năng**: Vector hóa text thành embeddings 1024-D

**Features**:
- GPU acceleration với CUDA
- FP16 mixed precision (50% less VRAM)
- Batch processing (batch_size=32)
- Multilingual support (BGE-M3)

**Code example**:
```python
from src.embeddings import embed_texts

# Embed single text
embedding = embed_texts("Xin chào, RAG là gì?")

# Batch embedding
embeddings = embed_texts(["text 1", "text 2", ...], batch_size=32)
```

### 2. Vector Store (`src/vector_store.py`)

**Chức năng**: Lưu trữ và tìm kiếm vectors với ChromaDB

**Operations**:
- `add_documents()`: Thêm documents vào DB
- `query_documents()`: Tìm kiếm TOP_K similar docs
- `delete_by_file_id()`: Xóa file
- `list_files()`: List tất cả files

### 3. File Manager (`src/file_manager.py`)

**Chức năng**: Đọc và xử lý files (PDF/TXT)

**Pipeline**:
1. Read file (PDF → extract_text, TXT → read)
2. Chunk text (CHUNK_SIZE=400, OVERLAP=50)
3. Embed chunks
4. Store in ChromaDB

### 4. LLM Client (`src/llm_client.py`)

**Chức năng**: Generate câu trả lời

**Providers**:
- **Ollama** (default): Local GPU
- **Gemini**: Cloud API (fallback)

**Switching**:
```bash
# In .env
LLM_PROVIDER=ollama  # or "gemini"
```

### 5. RAG Pipeline (`src/rag_pipeline.py`)

**Chức năng**: Orchestrate toàn bộ RAG flow

**Steps**:
1. Embed query
2. Retrieve TOP_K docs from ChromaDB
3. Build prompt với context
4. Generate answer với LLM
5. Return answer + context

---

## 🎛️ Tùy chỉnh & Optimization

### Tăng độ chính xác

```bash
# Tăng TOP_K (retrieve nhiều context hơn)
TOP_K=7

# Tăng chunk overlap (giữ ngữ cảnh tốt hơn)
CHUNK_OVERLAP=100
```

### Tăng tốc độ

```bash
# Giảm TOP_K
TOP_K=3

# Tăng batch size
EMBEDDING_BATCH_SIZE=64
```

### Giảm VRAM usage

```bash
# Giảm batch size
EMBEDDING_BATCH_SIZE=16

# Tắt FP16
USE_FP16=false
```

### Switch LLM Provider

```bash
# Dùng Gemini (cloud, tốn phí)
LLM_PROVIDER=gemini

# Dùng Ollama (local, free)
LLM_PROVIDER=ollama
```

---

## 🐛 Troubleshooting

### CUDA out of memory

**Solution**:
```bash
# Giảm batch size
EMBEDDING_BATCH_SIZE=16
```

### Model download chậm

**Cause**: BGE-M3 ~2GB, Qwen ~2GB  
**Solution**: Đợi 5-10 phút lần đầu

### File PDF không đọc được

**Cause**: PDF scan (ảnh) hoặc encrypted  
**Solution**: Sử dụng PDF text-based hoặc OCR trước

### Ollama không connect được

**Solution**:
```powershell
# Check Ollama service
ollama list

# Restart Ollama
# System tray → Ollama → Quit → Start again
```

### PyTorch không detect GPU

**Solution**:
```powershell
# Reinstall với CUDA
pip uninstall torch torchvision torchaudio
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

---

## 📈 Optimization History

### Performance Journey

| Stage | Embedding | LLM | Query Time |
|-------|-----------|-----|------------|
| **Initial** | CPU, EN-only 2.89 it/s | Gemini API | 3-5s |
| **GPU Enabled** | GPU, 85 it/s | Ollama Local | 2-3s |
| **BGE-M3** | GPU, 50-70 it/s, Multilingual | Ollama Local | 1-2s |

### Accuracy Journey

| Stage | Vietnamese Accuracy |
|-------|---------------------|
| **BGE-large-en-v1.5** | 60-70% ⚠️ |
| **BGE-M3** | 85-90% ✅ |

---

## 📁 Project Structure

```
rag-bge-chroma-gemini/
├── app.py                      # Streamlit UI
├── .env                        # Configuration
├── requirements.txt            # Dependencies
├── README.md                   # This file
│
├── src/
│   ├── embeddings.py          # BGE-M3 GPU embeddings
│   ├── vector_store.py        # ChromaDB operations
│   ├── file_manager.py        # PDF/TXT processing
│   ├── llm_client.py          # Ollama/Gemini client
│   ├── rag_pipeline.py        # RAG orchestration
│   └── ui/
│       └── components.py      # UI components
│
├── data/
│   ├── uploads/               # Uploaded files
│   └── chroma_db/             # Vector database
│
├── config/
│   └── settings.yaml          # Alternative config
│
└── tests/                     # Unit tests
```

---

## 🔐 Security & Privacy

✅ **100% Local Processing** - No data leaves your machine  
✅ **No API Keys Required** - Ollama runs locally  
✅ **Encrypted Storage** - ChromaDB stored locally  
✅ **CUDA Security** - Using PyTorch 2.6+ (CVE fixed)  

---

## 🎯 Use Cases

- **Document Q&A**: Upload tài liệu và hỏi đáp
- **Knowledge Base**: Tạo chatbot từ documents
- **Research Assistant**: Tìm kiếm thông tin trong papers
- **Vietnamese NLP**: Xử lý tài liệu tiếng Việt
- **Offline RAG**: Hoạt động không cần internet

---

## 📚 References

- **BGE-M3**: https://huggingface.co/BAAI/bge-m3
- **Ollama**: https://ollama.com
- **ChromaDB**: https://www.trychroma.com
- **Qwen**: https://huggingface.co/Qwen

---

## 🤝 Contributing

Contributions welcome! Areas for improvement:
- Reranking implementation
- Hybrid retrieval (BM25 + Dense)
- UI/UX enhancements
- More document formats support

---

## 📝 License

MIT License - Feel free to use in your projects

---

## 💡 Tips & Best Practices

1. **Upload quality documents** - Clear text, well-formatted
2. **Use specific queries** - More specific = better results
3. **Monitor GPU** - Task Manager → Performance → GPU
4. **Batch upload** - Upload multiple docs at once for efficiency
5. **Regular cleanup** - Delete unused files to save storage

---

**System Status**: ✅ Production Ready  
**Last Updated**: 2025-12-02  
**Version**: 2.0 (BGE-M3 + Ollama optimized)

---

**Built with ❤️ for Vietnamese NLP Community**
