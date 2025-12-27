# 📊 ALQAC Benchmark Guide

## Hướng dẫn đánh giá hệ thống Legal RAG với dataset ALQAC

### Mục lục
1. [Tổng quan](#1-tổng-quan)
2. [Cài đặt](#2-cài-đặt)
3. [Cách sử dụng](#3-cách-sử-dụng)
4. [Các Metrics đánh giá](#4-các-metrics-đánh-giá)
5. [Phân tích kết quả](#5-phân-tích-kết-quả)
6. [Tối ưu hóa](#6-tối-ưu-hóa)
7. [FAQ](#7-faq)

---

## 1. Tổng quan

### Dataset ALQAC
**ALQAC** (Automated Legal Question Answering Competition) là bộ dữ liệu chuẩn cho bài toán hỏi đáp pháp luật tiếng Việt.

| Thuộc tính | Giá trị |
|------------|---------|
| Số lượng mẫu | 530 cặp Q&A |
| Ngôn ngữ | Tiếng Việt |
| Domain | Bộ luật Hình sự Việt Nam |
| Loại câu hỏi | Extractive QA (trích xuất) |
| Context trung bình | ~208 từ |
| Answer trung bình | ~15 từ |
| Extractive rate | 98.5% (câu trả lời có trong context) |

### Kiến trúc Benchmark

```
┌─────────────────────────────────────────────────────────────────┐
│                    ALQAC Benchmark Pipeline                      │
├─────────────────────────────────────────────────────────────────┤
│                                                                  │
│  ┌──────────┐    ┌──────────────┐    ┌────────────────┐        │
│  │  ALQAC   │ -> │   Retrieval  │ -> │   Generation   │        │
│  │  Dataset │    │  (Qdrant)    │    │   (Ollama)     │        │
│  └──────────┘    └──────────────┘    └────────────────┘        │
│       │                │                      │                  │
│       v                v                      v                  │
│  ┌──────────────────────────────────────────────────────┐      │
│  │              EVALUATION METRICS                        │      │
│  ├──────────────────────────────────────────────────────┤      │
│  │  Retrieval:                Generation:                │      │
│  │  • MRR                    • Exact Match               │      │
│  │  • Recall@1,3,5,10        • F1 Score                 │      │
│  │  • Precision@1,3,5        • BLEU-1,2,4               │      │
│  │  • Hit Rate               • ROUGE-1,2,L              │      │
│  │                           • BERTScore                 │      │
│  └──────────────────────────────────────────────────────┘      │
│                              │                                   │
│                              v                                   │
│  ┌──────────────────────────────────────────────────────┐      │
│  │              VISUALIZATION & REPORT                    │      │
│  │  • Radar Charts    • HTML Report   • CSV Details      │      │
│  │  • Bar Charts      • JSON Results  • Error Analysis   │      │
│  └──────────────────────────────────────────────────────┘      │
│                                                                  │
└─────────────────────────────────────────────────────────────────┘
```

---

## 2. Cài đặt

### Dependencies

```bash
# Core dependencies
pip install pandas numpy tqdm

# NLP metrics
pip install nltk rouge-score bert-score

# Vietnamese tokenizer (quan trọng!)
pip install pyvi

# Download NLTK data
python -c "import nltk; nltk.download('punkt')"
```

### Yêu cầu hệ thống
- Python 3.8+
- Qdrant Server đang chạy (Docker)
- Ollama với model LLM (qwen2.5:3b hoặc tương tự)
- GPU recommended cho BERTScore

---

## 3. Cách sử dụng

### Các lệnh cơ bản

```bash
# Test nhanh (50 mẫu, extractive prompt)
python scripts/benchmark_alqac.py --csv ALQAC.csv --sample 50

# Full test (530 mẫu)
python scripts/benchmark_alqac.py --csv ALQAC.csv --full

# Với Reranker (tăng Recall@1)
python scripts/benchmark_alqac.py --csv ALQAC.csv --full --use-reranker

# Verbose mode (trả lời dài như chatbot)
python scripts/benchmark_alqac.py --csv ALQAC.csv --full --verbose-mode

# Retrieval-only (không cần LLM)
python scripts/benchmark_alqac.py --csv ALQAC.csv --full --no-llm

# Nhanh hơn (bỏ BERTScore)
python scripts/benchmark_alqac.py --csv ALQAC.csv --full --no-bert-score
```

### Tất cả options

| Option | Mô tả | Default |
|--------|-------|---------|
| `--csv` | Path to ALQAC.csv | ALQAC.csv |
| `--sample N` | Chạy N mẫu | 50 |
| `--full` | Chạy toàn bộ 530 mẫu | False |
| `--top-k N` | Số documents retrieve | 10 |
| `--use-reranker` | Bật Cross-Encoder reranking | False |
| `--verbose-mode` | LLM trả lời dài (không extractive) | False |
| `--no-llm` | Chỉ đánh giá retrieval | False |
| `--no-bert-score` | Bỏ BERTScore (nhanh hơn) | False |
| `--output DIR` | Thư mục output | benchmark_results |

### Output files

```
benchmark_results/
├── benchmark_YYYYMMDD_HHMMSS.json      # Kết quả tổng hợp
├── benchmark_details_YYYYMMDD.csv       # Chi tiết từng mẫu
├── benchmark_report_YYYYMMDD.html       # HTML report đẹp
└── figures/
    ├── radar_metrics.png
    ├── retrieval_bars.png
    ├── generation_bars.png
    ├── recall_curve.png
    ├── time_distribution.png
    ├── metric_distributions.png
    ├── correlation_heatmap.png
    └── error_analysis.png
```

---

## 4. Các Metrics đánh giá

### 4.1 Retrieval Metrics

#### MRR (Mean Reciprocal Rank)
```
MRR = (1/N) × Σ (1/rank_i)
```
- Đo vị trí trung bình của document đúng đầu tiên
- MRR = 1.0: Luôn tìm đúng ở vị trí 1
- MRR = 0.5: Trung bình tìm đúng ở vị trí 2

#### Recall@K
```
Recall@K = (số queries có document đúng trong top-K) / (tổng số queries)
```
- Recall@1: % tìm đúng ngay vị trí đầu
- Recall@10: % tìm đúng trong top 10 (quan trọng nhất cho RAG)

#### Precision@K
```
Precision@K = (số documents đúng trong top-K) / K
```
- Đo độ "nhiễu" trong kết quả trả về

### 4.2 Generation Metrics

#### Exact Match (EM)
```python
EM = 1.0 if gold_answer in predicted_answer else 0.0
```
- Kiểm tra đáp án chuẩn có xuất hiện trong câu trả lời
- Lenient: Cho 0.8 điểm nếu prediction nằm trong gold

#### F1 Score (Token-level)
```
F1 = 2 × (Precision × Recall) / (Precision + Recall)
```
- Precision = |common_tokens| / |predicted_tokens|
- Recall = |common_tokens| / |gold_tokens|
- **Quan trọng**: Sử dụng ViTokenizer để tokenize đúng tiếng Việt

#### BLEU Score
- BLEU-1: Unigram overlap
- BLEU-2: Bigram overlap  
- BLEU-4: 4-gram overlap (khó hơn)

#### ROUGE Score
- ROUGE-1: Unigram recall
- ROUGE-2: Bigram recall
- ROUGE-L: Longest Common Subsequence

#### BERTScore
- Semantic similarity sử dụng BERT embeddings
- Không bị ảnh hưởng bởi paraphrasing
- Sử dụng `bert-base-multilingual-cased` cho tiếng Việt

### 4.3 Answer Quality Metrics

#### Answer Length Ratio
```
Ratio = len(predicted_tokens) / len(gold_tokens)
```
- Ratio = 1.0: Độ dài bằng nhau (lý tưởng cho extractive)
- Ratio > 10: Model trả lời quá dài (verbose)
- Ratio < 0.5: Model trả lời quá ngắn

#### Extractive Rate
```
Rate = % câu trả lời chuẩn có trong context
```
- ALQAC có extractive rate ~98.5%
- Nếu retrieval tốt, extractive QA sẽ dễ dàng hơn

---

## 5. Phân tích kết quả

### Kịch bản 1: Retrieval tốt, Generation kém

**Triệu chứng:**
- Recall@10 > 80% ✓
- Recall@1 < 60% ⚠️
- F1 Score < 0.3 ✗
- Length Ratio > 20 ✗

**Nguyên nhân:**
1. Document đúng bị "chìm" xuống vị trí 2-10
2. LLM trả lời quá dài (verbose)
3. Tokenizer không đúng cho tiếng Việt

**Giải pháp:**
```bash
# 1. Bật reranker để đẩy Recall@1 lên
python scripts/benchmark_alqac.py --full --use-reranker

# 2. Dùng extractive prompt (default)
# Script đã dùng EXTRACTIVE_PROMPT để ép LLM trả lời ngắn
```

### Kịch bản 2: Retrieval kém, Generation kém

**Triệu chứng:**
- Recall@10 < 70% ✗
- MRR < 0.5 ✗
- Exact Match < 30% ✗

**Nguyên nhân:**
1. Embedding model không phù hợp
2. BM25 vocabulary chưa đủ
3. Hybrid search weights chưa tối ưu

**Giải pháp:**
1. Thử embedding model khác (PhoBERT, ViBERT)
2. Rebuild BM25 với data mới
3. Tune dense_weight và sparse_weight

### Kịch bản 3: Retrieval tốt, Generation tốt

**Triệu chứng:**
- Recall@10 > 85% ✓
- Recall@1 > 70% ✓
- F1 Score > 0.6 ✓
- Length Ratio 1-3 ✓

**Kết luận:** Hệ thống đã sẵn sàng production!

---

## 6. Tối ưu hóa

### 6.1 Tối ưu Retrieval

#### Bật Reranker
```bash
python scripts/benchmark_alqac.py --full --use-reranker
```
Reranker sử dụng Cross-Encoder để chấm điểm lại top-K documents:
- Input: (query, document) pairs
- Output: relevance score
- Đẩy document đúng từ top-10 lên top-1

#### Tune Hybrid Search Weights
```python
# Trong src/qdrant_store.py
DEFAULT_DENSE_WEIGHT = 0.6  # Tăng nếu semantic search tốt hơn
DEFAULT_SPARSE_WEIGHT = 0.4  # Tăng nếu keyword search tốt hơn
```

### 6.2 Tối ưu Generation

#### Extractive Prompt (Default)
Script đã bao gồm EXTRACTIVE_PROMPT để ép LLM trả lời ngắn:
- Temperature = 0.1 (giảm creativity)
- num_predict = 50 (giới hạn output)
- System prompt yêu cầu trả lời 1-10 từ

#### Verbose Mode
Nếu muốn test với câu trả lời dài (như chatbot):
```bash
python scripts/benchmark_alqac.py --full --verbose-mode
```
⚠️ Lưu ý: F1/BLEU sẽ thấp do length ratio cao

### 6.3 Tối ưu Metrics

#### Vietnamese Tokenizer
Script sử dụng `pyvi.ViTokenizer` thay vì `split()`:
```python
# "nhà nước" -> 1 token (đúng)
# thay vì "nhà", "nước" -> 2 tokens (sai)
```

Đảm bảo cài đặt:
```bash
pip install pyvi
```

---

## 7. FAQ

### Q1: Tại sao F1 Score thấp mặc dù Exact Match cao?

**A:** Đây là vấn đề **Answer Length Ratio**. 

Ví dụ:
- Ground truth: "07 năm" (2 tokens)
- Prediction: "Theo Điều 318, hình phạt là 07 năm tù..." (20 tokens)
- Exact Match = 1.0 ✓ (có chứa "07 năm")
- F1 Score = 0.18 ✗ (18 tokens "nhiễu")

**Giải pháp:** Dùng extractive prompt (default) để LLM trả lời ngắn.

### Q2: Có cần chạy BERTScore không?

**A:** Tùy mục đích:
- **Development/Debug:** Bỏ qua (`--no-bert-score`) để nhanh hơn
- **Final evaluation:** Bật để có đầy đủ metrics

BERTScore tốn ~2-3 phút cho 530 mẫu với GPU.

### Q3: Reranker có giúp gì?

**A:** Reranker cải thiện Recall@1 đáng kể:

| Metric | Không Reranker | Có Reranker |
|--------|---------------|-------------|
| Recall@1 | ~59% | ~75% |
| MRR | ~0.65 | ~0.80 |

Reranker đẩy document đúng từ vị trí 2-10 lên vị trí 1.

### Q4: Benchmark mất bao lâu?

**A:** Ước tính thời gian:

| Config | Thời gian |
|--------|-----------|
| 50 samples, no-bert-score | ~5 phút |
| 530 samples, no-bert-score | ~50 phút |
| 530 samples, with BERTScore | ~55 phút |
| 530 samples, with reranker | ~60 phút |

### Q5: Output files lưu ở đâu?

**A:** Mặc định trong `benchmark_results/`:
- `.json`: Kết quả tổng hợp
- `.csv`: Chi tiết từng mẫu (để debug)
- `.html`: Report trực quan (mở trong browser)
- `figures/`: Các biểu đồ PNG

---

## Appendix: Example Results

### Kết quả mẫu (530 samples, extractive mode)

```
======================================================================
📊 ALQAC BENCHMARK RESULTS
======================================================================

📁 Dataset: ALQAC.csv
📝 Samples: 530 / 530
⏱️  Timestamp: 2025-12-23T11:15:47

----------------------------------------------------------------------
🔍 RETRIEVAL METRICS
----------------------------------------------------------------------
  MRR:          0.6892
  Recall@1:     0.5906
  Recall@3:     0.7868
  Recall@5:     0.8358
  Recall@10:    0.8698
  Precision@1:  0.5906
  Precision@3:  0.2629
  Precision@5:  0.1672
  Avg Time:     156.2 ms

----------------------------------------------------------------------
✍️  GENERATION METRICS (Extractive Mode)
----------------------------------------------------------------------
  Exact Match:  0.6800
  F1 Score:     0.5500
  BLEU-1:       0.4200
  BLEU-2:       0.3800
  BLEU-4:       0.3100
  ROUGE-1:      0.5100
  ROUGE-2:      0.4300
  ROUGE-L:      0.4800
  BERTScore F1: 0.7200
  Length Ratio: 2.50
  Extractive:   98.50%
  Avg Time:     850.0 ms

======================================================================
✅ Benchmark completed!
======================================================================
```

---

*Document version: 1.0 - December 2025*
*Legal RAG Benchmark Suite for Vietnamese*
