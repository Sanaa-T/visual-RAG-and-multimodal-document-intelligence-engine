# Week 3 Retrieval Benchmark Log Template

Use this template to run an apples-to-apples page-level retrieval benchmark comparing your **Week 1 Text-RAG baseline**, **Week 2 Single-Vector CLIP**, and **Week 3 ColQwen2** (both exact FP16 MaxSim and 1-bit Binary Quantized → FP16 rerank).

> **Tip:** Reuse the exact same **3–5 visually dense PDFs** and **10 queries** (5 pure text + 5 visual/chart/table/equation) from [`week-1/failure_log_template.md`](../week-1/failure_log_template.md) and [`week-2/vlm_comparison_template.md`](../week-2/vlm_comparison_template.md). Record the **1-based rank** of the ground-truth page for every query (or `>K` / `Miss` if it did not appear in your evaluated cutoff).

---

## 1. Aggregate Metrics Summary Table

Compute each metric using your `compute_retrieval_metrics` function in [`visual_retrieval_workbook.ipynb`](visual_retrieval_workbook.ipynb) and record the aggregate results below.

| Retriever | Recall@1 (All) | Recall@1 (Visual Only) | Recall@3 (All) | MRR | NDCG@5 | Index Size (MB) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `Week 1 Text-RAG (MiniLM + FAISS)` | | | | | | |
| `Week 2 Single-Vector CLIP` | | | | | | |
| `Week 3 ColQwen2 (FP16 MaxSim)` | | | | | | |
| `Week 3 ColQwen2 (Binary Quantized -> FP16 Rerank)` | | | | | | |

---

## 2. Per-Query Head-to-Head Log Table (10 Queries)

Replace the example row below with your **10 queries** (5 pure text + 5 visual/chart/table/equation). Note that **MaxSim scores are unbounded above `1.0`** and scale with query token length—so compare scores across documents for the *same* query, not directly across different queries.

| Query # | Query Type | Query | Ground-Truth (Doc, Page) | Text-RAG Rank | CLIP Rank | ColQwen2 FP16 Rank | ColQwen2 BQ Rank | Top-1 MaxSim Score | Notes |
| :-: | :--- | :--- | :--- | :-: | :-: | :-: | :-: | :-: | :--- |
| 1 | *Chart (Example)* | *What is the latency at batch size 16 shown in Figure 3?* | `report.pdf`, p. 5 | `Miss` | `4` | `1` | `1` | `18.42` | *Heatmap peaked sharply on the Fig. 3 bar axis and `"16"` tick label* |
| 2 | | | | | | | | | |
| 3 | | | | | | | | | |
| 4 | | | | | | | | | |
| 5 | | | | | | | | | |
| 6 | | | | | | | | | |
| 7 | | | | | | | | | |
| 8 | | | | | | | | | |
| 9 | | | | | | | | | |
| 10 | | | | | | | | | |

---

## 3. Storage & Latency Footprint Table

Log your empirical memory footprint and scoring speed from [`visual_retrieval_workbook.ipynb`](visual_retrieval_workbook.ipynb).

| Metric | Value | Notes / Formula |
| :--- | :---: | :--- |
| **Pages Indexed ($N_{\text{pages}}$)** | | Total rendered PDF pages across your 3–5 PDFs |
| **Average Patches per Page ($N_d$)** | | Variable in ColQwen2 (dynamic aspect ratio) |
| **Raw FP16 Index Size (MB)** | | $N_{\text{pages}} \times N_d \times 128 \times 2\text{ bytes}$ |
| **1-Bit Binary Index Size (MB)** | | $N_{\text{pages}} \times N_d \times 16\text{ bytes}$ (1 bit per dim) |
| **Compression Ratio ($\text{FP16} \div \text{Binary}$)** | | Theoretical target: $\sim 16\times$ |
| **Avg. Per-Query Latency — FP16 MaxSim (ms)** | | Full exhaustive MaxSim over all indexed pages |
| **Avg. Per-Query Latency — BQ → FP16 Rerank (ms)** | | Stage 1 Hamming pre-filter (top-$M$) + Stage 2 FP16 MaxSim |

---

## 4. Reflection

Answer the three guiding questions below in 2–4 sentences each:

1. **Why did MaxSim beat single-vector CLIP on visually cluttered pages?**
   *(Cite at least one specific table, chart, or multi-column page where global pooling diluted the signal for CLIP, and explain how per-token `max` over patches rescued the match.)*

2. **What did the token-to-patch similarity heatmaps reveal about how ColQwen2 "reads"?**
   *(Describe the 2 visual queries you plotted: did tokens like numbers, axis labels, or table headers light up the exact corresponding pixel regions—and were there any surprising background or stopword activations?)*

3. **Did binary quantization lose any Top-1 accuracy?**
   *(Compare `ColQwen2 FP16 Rank` vs. `ColQwen2 BQ Rank` across your 10 queries. Did any query drop in rank when switching to 1-bit sign vectors + FP16 reranking, and was the memory/latency savings worth the trade-off?)*
