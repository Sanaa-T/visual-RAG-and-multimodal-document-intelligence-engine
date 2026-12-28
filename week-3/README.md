# Week 3: Patch-Level Visual Retrieval, Late Interaction & MaxSim (ColPali / ColQwen2)

Welcome to Week 3. In Week 1, you broke classic Text-RAG on visually dense PDFs. In Week 2, you saw a Vision-Language Model (`Qwen2.5-VL-3B-Instruct`) read those exact pages straight from pixels—yet you also hit two hard walls: you cannot feed 500 page images into a VLM prompt on every query, and **single-vector CLIP retrieval** blurs small charts, table cells, and equations into one diluted embedding.

This week, we solve the visual retrieval bottleneck from first principles using **late-interaction multi-vector retrieval**—specifically **ColQwen2**, the dynamic-resolution successor to ColPali. As always, there are **zero black-box orchestration frameworks** (no LangChain, no LlamaIndex): every equation below turns directly into NumPy and PyTorch code inside [`visual_retrieval_workbook.ipynb`](visual_retrieval_workbook.ipynb).

---

## Week 3 Goal & Study Budget (~7–8 Hours Total)

| Block | Time | Activity | Output |
| :--- | :--- | :--- | :--- |
| **1. Read** | 25–30 min | Read Chapters 1–5 carefully (focus on the MaxSim toy math, ColQwen2 vs. ColPali, and binary quantization) | Mental model of late-interaction visual retrieval and ranking metrics |
| **2. Watch** | 3–3.5 hrs | Complete the curated deep-dive video track in order | Intuition for ColBERT, ColPali, binary quantization, and evaluation metrics |
| **3. Build & Benchmark** | 3–4 hrs | Complete [`visual_retrieval_workbook.ipynb`](visual_retrieval_workbook.ipynb) on a Colab **T4 GPU** and fill out [`retrieval_benchmark_template.md`](retrieval_benchmark_template.md) | Working ColQwen2 retriever, patch heatmaps & head-to-head benchmark |

---

## Chapter 1: The Retrieval Trilemma — Single-Vector vs. Cross-Encoder vs. Late Interaction

In Week 2, you tried using vanilla CLIP to search over rendered PDF pages. On a slide whose entire canvas is a giant bar chart labeled `"Q3 Revenue"`, CLIP usually succeeded. On a dense academic paper or earnings filing containing **three charts, two tables, 400 words of prose, an equation, and a footnote**, CLIP frequently stumbled.

The root cause is **visual semantic dilution**: CLIP pools hundreds of image patches into a *single* vector $\hat{\mathbf{v}} \in \mathbb{R}^{512}$ (or $\mathbb{R}^{768}$). If a user asks about a single cell occupying 2% of the page area—say, `"LayerNorm ablation accuracy in Table 2"`—the visual signal from that tiny cell gets averaged into the other 98% of the page. The same compression problem affects Week 1's `all-MiniLM-L6-v2` on long text chunks.

Information retrieval has historically offered two extreme ways to score a query $Q$ against a document $D$:

1. **Bi-Encoder (Single-Vector):**
   Encode $Q$ into **one** vector $\mathbf{q} \in \mathbb{R}^d$ and each document $D$ into **one** vector $\mathbf{d} \in \mathbb{R}^d$ *independently*. At query time, rank documents with a single dot product $\mathbf{q}^\top \mathbf{d}$.
   - **Strength:** Blazingly fast. Every document vector is precomputed offline and searched in milliseconds with FAISS or HNSW.
   - **Weakness:** Severe information bottleneck. One vector must anticipate *every possible question* a user might ever ask about that page.

2. **Cross-Encoder (Full Joint Attention):**
   Concatenate the query tokens and document tokens together (`[Q_1, ..., Q_n, D_1, ..., D_m]`) and run a *full Transformer forward pass* for every `(query, document)` pair. Every query token attends directly to every document token across all layers.
   - **Strength:** Maximum accuracy. Fine-grained token-to-token matching captures exact numbers, negation, and localized details.
   - **Weakness:** Impossible to scale as a first-stage retriever. Because the query and document are fused *before* the encoder runs, **nothing can be precomputed**. Searching $N = 10{,}000$ pages requires $O(N)$ full Transformer forward passes *per user question*—minutes of GPU time for one query.

### 1.1 The Pareto Sweet Spot: Late Interaction (ColBERT)

In 2020, Khattab & Zaharia introduced **ColBERT** (*Contextualized Late Interaction over BERT*) to break out of this trade-off. The idea is remarkably clean:

- Keep the encoders **separate** (like a Bi-Encoder) so every document representation is still **precomputed offline once**.
- **Stop pooling** the document into a single vector. Instead, keep **one contextualized vector per token** (or, for PDFs, **per image patch**).
- Defer the cross-matching between query tokens and document tokens until query time, using a cheap, parameter-free matrix operator called **MaxSim**.

| Architecture | Vectors per Page | Document Precomputable? | Query-Time Complexity | Fine-Grained Matching | Best Role |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Bi-Encoder (Single-Vector)** | `1` | Yes (offline) | $O(N \cdot d)$ — sub-ms (ANN) | Weak (semantic dilution) | Fast coarse filtering over millions |
| **Cross-Encoder (Joint Attn)** | `N/A` (coupled) | **No** (fused with query) | $O(N \cdot L^2)$ Transformer passes | Strongest (full attention) | Reranking top-10 to top-50 only |
| **Late Interaction (ColBERT / ColQwen2)** | $N_d$ ($\sim 750\text{–}1{,}024$) | Yes (offline) | $O(N \cdot N_q \cdot N_d \cdot d)$ matrix ops | **Very strong** (token-to-patch) | **Primary visual document retriever** |

> **Key Insight:** Late interaction asks: *"Why throw away spatial resolution before we even know what the user is going to ask?"* By keeping every patch as its own vector, the document representation stays rich and localized—yet still completely offline-precomputable.

---

## Chapter 2: The Math of MaxSim — Late Interaction from First Principles

Suppose our model has encoded:
- A **query** $Q$ into $N_q$ L2-normalized token vectors $\{\mathbf{q}_1, \mathbf{q}_2, \dots, \mathbf{q}_{N_q}\}$, stacked into a matrix $\mathbf{Q} \in \mathbb{R}^{N_q \times d}$, where $d = 128$ and $\|\mathbf{q}_i\|_2 = 1$.
- A **document page** $D$ into $N_d$ L2-normalized patch vectors $\{\mathbf{d}_1, \mathbf{d}_2, \dots, \mathbf{d}_{N_d}\}$, stacked into a matrix $\mathbf{D} \in \mathbb{R}^{N_d \times d}$, where $d = 128$ and $\|\mathbf{d}_j\|_2 = 1$.

Because every vector is L2-normalized, the dot product $\mathbf{q}_i^\top \mathbf{d}_j \in [-1, 1]$ is the exact **cosine similarity** between query token $i$ and document patch $j$. Multiplying $\mathbf{Q} \mathbf{D}^\top$ produces a $N_q \times N_d$ similarity matrix $S$, where $S_{ij} = \mathbf{q}_i^\top \mathbf{d}_j$.

### 2.1 The MaxSim Equation

The **MaxSim** relevance score between query $Q$ and document $D$ is:

$$
\text{Score}(Q, D) = \sum_{i=1}^{N_q} \max_{j \in \{1, \dots, N_d\}} \left( \mathbf{q}_i^\top \mathbf{d}_j \right)
$$

Read this formula from the inside out:
1. Take query token $i$ (for example, `"revenue"`).
2. Compare it against **every single patch** $j = 1, \dots, N_d$ on the PDF page.
3. Keep **only the single highest similarity** ($\max_j$) — asking, *"Does this query token appear strongly anywhere on the page?"*
4. **Sum** those winning peak scores across all $N_q$ query tokens.

It is a differentiable, matrix-friendly version of **soft exact matching**.

### 2.2 Worked Toy Example ($2 \times 3$ Similarity Matrix)

Let us compute MaxSim by hand for a tiny query with $N_q = 2$ tokens (`"revenue"`, `"chart"`) against a page with just $N_d = 3$ patches (say: Patch 1 = header text, Patch 2 = a bar chart of Q3 revenue, Patch 3 = footer boilerplate).

Suppose the projected, L2-normalized vectors in $\mathbb{R}^2$ (simplified from $d = 128$ for readability) are:

- $\mathbf{q}_1$ (`"revenue"`)$\ = [1.0,\; 0.0]$
- $\mathbf{q}_2$ (`"chart"`)$\ = [0.0,\; 1.0]$
- $\mathbf{d}_1$ (header prose)$\ = [0.6,\; -0.8]$
- $\mathbf{d}_2$ (bar chart)$\ = [0.8,\; 0.6]$
- $\mathbf{d}_3$ (footer text)$\ = [-0.2,\; -0.98]$

**Step 1 — Compute the $2 \times 3$ similarity matrix $S = \mathbf{Q}\mathbf{D}^\top$:**

$$
S = \begin{bmatrix} 1.0 & 0.0 \\ 0.0 & 1.0 \end{bmatrix}
\begin{bmatrix} 0.6 & 0.8 & -0.2 \\ -0.8 & 0.6 & -0.98 \end{bmatrix}
= \begin{bmatrix}
0.60 & \mathbf{0.80} & -0.20 \\
-0.80 & \mathbf{0.60} & -0.98
\end{bmatrix}
$$

| Query Token | Patch 1 (Header) | Patch 2 (Bar Chart) | Patch 3 (Footer) | Row `max` | Row `mean` |
| :--- | :---: | :---: | :---: | :---: | :---: |
| $\mathbf{q}_1$ (`"revenue"`) | `0.60` | **`0.80`** | `-0.20` | **`0.80`** | `0.40` |
| $\mathbf{q}_2$ (`"chart"`) | `-0.80` | **`0.60`** | `-0.98` | **`0.60`** | `-0.39` |

**Step 2 — Take the row-wise maximum:**
- Best match for `"revenue"`: $\max(0.60,\; 0.80,\; -0.20) = \mathbf{0.80}$ (won by Patch 2, the bar chart!).
- Best match for `"chart"`: $\max(-0.80,\; 0.60,\; -0.98) = \mathbf{0.60}$ (also won by Patch 2!).

**Step 3 — Sum across query tokens:**

$$
\text{Score}_{\text{MaxSim}}(Q, D) = 0.80 + 0.60 = \mathbf{1.40}
$$

Now compare that against **mean pooling** across patches: $0.40 + (-0.39) = \mathbf{0.01}$! Even with only *two* distracting patches, averaging nearly erased the signal.

### 2.3 Why `max` Beats `mean` on Dense PDFs

Now scale that toy example up to a real research paper page with $N_d = 750$ patches.
Suppose query token `"revenue"` hits the exact bar chart title patch at `0.94`, while the other **749 patches** (margins, equations, body paragraphs, footer) are unrelated and score near `0.0`:

- **With `mean`:** $\frac{0.94 + 749 \times 0.0}{750} \approx \mathbf{0.00125}$ — the needle is completely drowned by the haystack.
- **With `max`:** $\max(0.94, 0.0, \dots, 0.0) = \mathbf{0.94}$ — the exact match passes straight through untouched.

Notice an equally powerful property: **two different query tokens are free to match two different patches.** On a multi-column financial statement, `"CapEx"` can light up a column header at the top of the page while `"2024"` lights up row 14 near the bottom—and MaxSim rewards the page for containing *both*, even if they sit inches apart.

> **Practical Nuance — MaxSim Scores Are Unbounded Above `1.0`:**
> Unlike single-vector cosine similarity (always in $[-1, 1]$), MaxSim **sums** $N_q$ maximum cosine similarities, so its theoretical range is $[-N_q, +N_q]$. A 12-token query can easily produce a score of `9.8`, while a 25-token query produces `19.4`. Because scores scale roughly linearly with query length $N_q$, **MaxSim scores are directly comparable across documents for the *same* query, NOT across queries of different lengths.** Always rank documents within one query (or divide by $N_q$ only if you need a rough normalized diagnostic).

---

## Chapter 3: From ColBERT to ColPali & ColQwen2 — Patch-Level Visual Retrieval

ColBERT proved late interaction works brilliantly on *text tokens*. In 2024, **ColPali** (Faysse et al.) asked a bold question: *Why run OCR at all when a Vision-Language Model already outputs one contextualized embedding per image patch?*

If you replace ColBERT's text encoder with a VLM, you never extract strings, never parse tables, never run LaTeX OCR, and never split chunks. **Every document page is indexed purely as an image.**

### 3.1 Architecture: Shared VLM Backbone + `d=128` Projection

Here is the end-to-end architecture of ColPali / ColQwen2:

```text
  OFFLINE INDEXING (Run Once per PDF Page)
  ┌──────────────────┐   ┌─────────────────────────────┐   ┌──────────────────────┐   ┌───────────────────────┐
  │ Rendered PDF     │──▶│ VLM Backbone                │──▶│ Linear Projection    │──▶│ Multi-Vector Matrix   │
  │ Page Image       │   │ (Qwen2-VL / PaliGemma)      │   │ (d_llm -> d = 128)   │   │ D ∈ R^(N_patches×128) │
  │ (no OCR!)        │   │ Vision Tower + LLM Layers   │   │ + L2 Normalization     │   │ (stored in index)     │
  └──────────────────┘   └─────────────────────────────┘   └──────────────────────┘   └───────────────────────┘
                                                                                                  │
                                                                                                  ▼
                                                                                       ┌─────────────────────┐
                                                                                       │  MaxSim(Q, D) =     │
                                                                                       │  Σ_i max_j (q_i^T d_j)
                                                                                       └─────────────────────┘
                                                                                                  ▲
  ONLINE QUERYING (Run per User Question)                                                         │
  ┌──────────────────┐   ┌─────────────────────────────┐   ┌──────────────────────┐   ┌───────────────────────┐
  │ User Text Query  │──▶│ Same VLM Text Pathway       │──▶│ Same Linear Proj.    │──▶│ Multi-Vector Matrix   │
  │ "Q3 revenue in   │   │ (LLM text tokens only)      │   │ (d_llm -> d = 128)   │   │ Q ∈ R^(N_q × 128)     │
  │  Fig. 2?"        │   │                             │   │ + L2 Normalization     │   │                       │
  └──────────────────┘   └─────────────────────────────┘   └──────────────────────┘   └───────────────────────┘
```

Look closely at **how the projector learns** to map text words directly onto visual patches without OCR:
1. Both rendered document pages and user queries pass through the **same pretrained VLM** (which already understands typography, tables, and charts inside its LLM hidden states because of Week 2's visual instruction tuning).
2. A lightweight linear projection layer shrinks the wide LLM hidden states (e.g., `d_llm = 1536` or `2048`) down to a compact **$d = 128$**, followed by L2 normalization.
3. The entire model (typically using LoRA adapters + the projection layer) is fine-tuned on `(query, relevant_page_image)` pairs with an **in-batch contrastive MaxSim loss** (specifically, a pairwise softmax / hard-negative objective over MaxSim scores):
   - Push $\text{MaxSim}(Q_i, D_i)$ **up** for the matching page $D_i$.
   - Push $\text{MaxSim}(Q_i, D_j)$ **down** for every non-matching page $D_j$ ($j \neq i$) in the batch.

Because gradients flow directly through the `max` operator of MaxSim, the model receives surgical credit assignment: **only the winning patch** for each query token gets updated to move closer to that token's embedding. Over training, the patch containing a bar chart's y-axis literally aligns to the word `"latency"`, a matrix cell aligns to `"EBITDA"`, and a rendered equation aligns to `"loss"`.

### 3.2 ColPali vs. ColQwen2 — Solving the Resolution Trap

Not all visual late-interaction models handle page geometry the same way. Compare the two flagship architectures:

| Feature | **ColPali** | **ColQwen2** (`vidore/colqwen2-v1.0-hf`) |
| :--- | :--- | :--- |
| **VLM Backbone** | PaliGemma-3B (SigLIP + Gemma) | Qwen2-VL-2B |
| **Image Preprocessing** | Forced square resize to **$448 \times 448$** | **Dynamic native aspect ratio** (multiples of 28 px) |
| **Patches per Page ($N_d$)** | Fixed: $32 \times 32 = \mathbf{1{,}024}$ visual patches | **Variable** (typically $\sim 600\text{–}900$ depending on shape & budget) |
| **Aspect Ratio Distortion** | Squishes portrait PDFs and widescreen slides | **Zero distortion** — preserves true page proportions |
| **Small Text / Table Legibility** | Good, but hurt on very tall/wide pages | **Stronger** — solves Week 2's Resolution Trap |
| **Storage Flexibility** | Fixed $1{,}024$ vectors/page (+ template tokens) | Adaptive: fewer tokens for simple slides, more for dense pages |

In our Week 3 workbook, we use **`vidore/colqwen2-v1.0-hf`** directly through Hugging Face `transformers` (native `ColQwen2ForRetrieval` + `ColQwen2Processor`, zero wrapper libraries). It runs comfortably in `fp16` / `bf16` on a free Google Colab **T4 GPU** while preserving crisp native aspect ratios across portrait papers, landscape slides, and tall financial filings.

### 3.3 Bonus Superpower: Free Spatial Interpretability (Similarity Heatmaps)

Late interaction gives us something single-vector retrieval can never provide: **zero-cost visual explainability**.

Recall that while computing MaxSim, we already calculated the row vector:

$$
\mathbf{s}_i = \mathbf{q}_i^\top \mathbf{D}^\top \in \mathbb{R}^{N_d}
$$

That single row holds the cosine similarity between **one specific query token** (say, `"revenue"` or `"16"`) and **every single patch** on the page. Because those $N_d$ patches come from a 2D image grid of height $n_H$ and width $n_W$ (where $n_H \times n_W = N_d$), we simply **reshape $\mathbf{s}_i$ back to $(n_H, n_W)$**, normalize/upsample it to the rendered page size, and overlay it as a translucent heatmap!

- Bright red/yellow hotspots reveal *exactly* which table column, chart bar, or equation term convinced ColQwen2 to return that page.
- No extra model call. No Grad-CAM backward pass. It drops straight out of the forward MaxSim matrix.

> **Key Insight:** Similarity heatmaps are both a **debugging tool** (you immediately catch spurious background matches) and a **bridge to Week 4**—where we move from fuzzy patch heatmaps to crisp `[x1, y1, x2, y2]` bounding-box citations generated by a VLM.

---

## Chapter 4: The Multi-Vector Tax — Storage, Latency & Binary Quantization

Nothing in systems engineering is free. Multi-vector retrieval eliminates semantic dilution, **but it multiplies the number of vectors you must store and score by ~750×.**

### 4.1 Back-of-the-Envelope Memory Math

Compare the raw memory required to store **1 page** (and **1 million pages**) across our three retrieval generations:

- **Week 1 Text-RAG (`all-MiniLM-L6-v2`, single vector, FP32):**
  $$1 \times 384 \times 4\text{ bytes} = \mathbf{1{,}536\text{ bytes} \approx 1.5\text{ KB / chunk}}$$
  For 1M chunks: $\mathbf{\sim 1.5\text{ GB}}$ (fits easily in laptop RAM).

- **Week 3 ColQwen2 (FP16 multi-vector, ~750 patches/page, $d = 128$):**
  $$750 \times 128 \times 2\text{ bytes} = \mathbf{192{,}000\text{ bytes} \approx 192\text{ KB / page}}$$
  For 1M pages: $\mathbf{\sim 192\text{ GB}}$ (requires an expensive RAM cluster just to hold the embeddings!).

- **Week 3 ColQwen2 (1-Bit Binary Quantized, ~750 patches/page, $d = 128$):**
  $$750 \times \frac{128}{8}\text{ bytes} = 750 \times 16\text{ bytes} = \mathbf{12{,}000\text{ bytes} \approx 12\text{ KB / page}}$$
  For 1M pages: $\mathbf{\sim 12\text{ GB}}$ (**$16\times$ smaller than FP16**, **$32\times$ smaller than FP32**!).

| Representation | Bytes / Vector | Vectors / Page | Bytes / Page | Size for 1M Pages |
| :--- | :---: | :---: | :---: | :---: |
| **Single-Vector Text (FP32, $d=384$)** | `1,536 B` | `1` | `~1.5 KB` | `~1.5 GB` |
| **ColQwen2 Multi-Vector (FP32, $d=128$)** | `512 B` | `~750` | `~384 KB` | `~384 GB` |
| **ColQwen2 Multi-Vector (FP16, $d=128$)** | `256 B` | `~750` | `~192 KB` | `~192 GB` |
| **ColQwen2 1-Bit Binary ($d=128$ bits)** | **`16 B`** | `~750` | **`~12 KB`** | **`~12 GB`** |

### 4.2 Remedy 1: 1-Bit Binary Quantization (Sign Bit + Hamming Distance)

Why does **1-bit binary quantization** work surprisingly well on high-dimensional L2-normalized embeddings?

In a 128-dimensional space, most of the angular information between two vectors is carried by the **sign** of each coordinate (which of the $2^{128}$ orthants the vector lives in), rather than its exact 16-bit decimal mantissa:

$$
b_k = \mathbb{1}[x_k > 0] \in \{0, 1\}, \quad k = 1, \dots, 128
$$

Packing 128 bits into `uint8` (or two `uint64` integers) compresses each vector from **256 bytes (FP16) down to 16 bytes**.

Better yet, similarity computation turns from floating-point multiply-add into **hardware-native bitwise instructions**:
1. Take the bitwise `XOR` ($\oplus$) of two 128-bit packed vectors (produces `1` wherever the signs disagree).
2. Count the set bits using `popcount` — that is the **Hamming distance** $d_H \in [0, 128]$.
3. Convert to an approximate cosine similarity proxy:
   $$\hat{s}_{\text{bin}}(\mathbf{q}, \mathbf{d}) = 1 - \frac{2\, d_H(\mathbf{b}_q, \mathbf{b}_d)}{128}$$

Modern CPUs execute `XOR` + `POPCNT` in a single clock cycle per 64 bits—making binary MaxSim **dramatically faster** in addition to $16\times$ smaller.

### 4.3 Remedy 2: Two-Stage Retrieval & Token Pooling

Binary quantization alone can occasionally blur close ties (e.g., two nearly identical financial tables from FY24 and FY25). Production engines solve this with a **two-stage funnel**:

```text
  All N Pages (1-bit Binary Index in RAM, ~12 KB/page)
         │
         ▼  Stage 1: Fast Binary MaxSim (XOR + popcount) — scans everything cheaply
  Top-M Candidate Pages (e.g., M = 20 or M = 50)
         │
         ▼  Stage 2: Exact FP16 MaxSim (load FP16 vectors ONLY for those M pages from disk/SSD)
  Final Top-K Pages (e.g., K = 1–3) ──▶ Handed to VLM in Week 4
```

- **Why this wins:** You never pay the 192 GB RAM bill for the whole corpus—only the tiny binary index stays resident in RAM. Then Stage 2 re-scores just $M = 20$ candidates with full FP16 precision, recovering **nearly identical Recall@1 and MRR** at a fraction of the memory and latency.
- **Bonus optimization — Token Pooling:** Neighboring patches across a blank white margin carry almost identical vectors. Clustering similar document patch vectors (e.g., hierarchical pooling by factor 2 or 3) cuts $N_d$ even further before indexing with minimal accuracy loss.

> **Key Insight:** Never choose between *accurate* and *scalable* when you can cascade them. **Binary Stage 1 for recall, FP16 Stage 2 for precision** is the standard production blueprint for multi-vector search.

---

## Chapter 5: Measuring Retrieval Properly — Recall@k, MRR, and NDCG@k (Bridge to Week 4)

In Week 1, we logged `Passed` vs. `Failed`. In Week 3, we upgrade to **rigorous information retrieval (IR) metrics** so we can measure exactly how much ColQwen2 improves over Text-RAG and CLIP—and whether binary quantization loses any accuracy.

Let $Q$ be our set of $|Q| = 10$ evaluation queries. For each query $q$, assume there is a verified ground-truth page $p_q^*$ (or a small set of relevant pages), and our retriever returns a ranked list of pages where $r_q \in \{1, 2, 3, \dots\}$ is the **1-based rank** of $p_q^*$.

### 5.1 Recall@k (Hit Rate@k for Single Ground-Truth Page)

**Question answered:** *"Did the right page enter the top-$k$ window we hand to the VLM?"*

$$
\text{Recall@}k = \frac{1}{|Q|} \sum_{q \in Q} \mathbb{1}\!\left[r_q \le k\right]
$$

- If the ground-truth page is at Rank 1, 2, or 3, then `Recall@3` counts it as a `1` (hit); if it is at Rank 4 or lower, it counts as `0`.
- **Why it matters in Visual RAG:** Since our Week 4 VLM only inspects the top $k \approx 1\text{–}3$ pages, **Recall@3 is the hard ceiling** on end-to-end answer accuracy. No VLM can answer from a page the retriever never found.

### 5.2 Mean Reciprocal Rank (MRR)

**Question answered:** *"How high up did the right page land?"*

$$
\text{MRR} = \frac{1}{|Q|} \sum_{q \in Q} \frac{1}{r_q}
$$

- Rank 1 earns `1.00`; Rank 2 earns `0.50`; Rank 3 earns `0.33`; Rank 5 earns `0.20`; outside the cutoff earns `0.00`.
- Unlike `Recall@3` (which treats Rank 1 and Rank 3 identically), MRR **strongly rewards putting the exact right page first**—critical when you only want to send 1 page image to an expensive VLM.

### 5.3 NDCG@k (Normalized Discounted Cumulative Gain)

**Question answered:** *"How close is our ranking to an ideal ranking, with smooth position decay?"*

NDCG is the **headline metric on the ViDoRe** (*Visual Document Retrieval*) benchmark used to evaluate ColPali and ColQwen2. For graded or binary relevance $rel_i \in \{0, 1\}$ at rank position $i \in \{1, \dots, k\}$:

$$
\text{DCG@}k = \sum_{i=1}^{k} \frac{2^{rel_i} - 1}{\log_2(i + 1)}, \qquad
\text{NDCG@}k = \frac{\text{DCG@}k}{\text{IDCG@}k}
$$

where $\text{IDCG@}k$ is the maximum possible DCG if all relevant pages were placed at the very top. For a single binary ground-truth page ($rel = 1$ at rank $r_q \le k$):
- `IDCG@k = 1.0`, so $\text{NDCG@}k = \frac{1}{\log_2(r_q + 1)}$ (and `0.0` if $r_q > k$).
- Notice the **logarithmic discount**: Rank 1 scores `1.00`, Rank 2 scores `0.63`, Rank 3 scores `0.50`, Rank 4 scores `0.43`, Rank 5 scores `0.39`—smoother than MRR's sharp `1/r` cliff.

### 5.4 Bridge to Week 4: From Pages to Crisp Visual Citations

By the end of this week, you will have a complete, pure-Python visual retriever that:
1. Finds the **right page** out of dozens or hundreds—even when the answer lives exclusively inside a plot, equation, or multi-column table.
2. Produces **per-token similarity heatmaps** showing roughly where on the page the match occurred.

That sets up **Week 4: VLM Multimodal Reasoning & Exact Bounding-Box Visual Grounding**. Next week, we feed the top retrieved pages directly into our VLM to generate answers anchored by **crisp `[x1, y1, x2, y2]` bounding-box citations**—turning fuzzy patch heatmaps into auditable, click-to-verify evidence boxes.

---

## Deep-Dive Video Curriculum (~3–3.5 Hours)

Watch these in order. Videos 1–3 build rock-solid intuition for late interaction, ColBERT, and ColBERTv2; Videos 4–5 walk straight into ColPali and its creator's design rationale; Video 6 shows binary quantization in production; Video 7 locks in Recall@k, MRR, and NDCG@k.

| # | Topic | Video Title | Link |
| :-: | :--- | :--- | :--- |
| 1 | Late Interaction Overview | Why Single-Vector Search Fails: Late Interaction, ColBERT, ColPali & MaxSim Explained | https://www.youtube.com/watch?v=c4ok3GbsvYA |
| 2 | Contextualized Late Interaction | Supercharge Your RAG with Contextualized Late Interactions (Prompt Engineering) | https://www.youtube.com/watch?v=xTzUn3G9YA0 |
| 3 | ColBERT & ColBERTv2 | ColBERT + ColBERTv2: Late Interaction at a Reasonable Inference Cost (Weaviate) | https://www.youtube.com/watch?v=1hDK7gZbJqQ |
| 4 | ColPali Walkthrough | ColPali: Vision Language Models for Efficient Document Retrieval (Prompt Engineering) | https://www.youtube.com/watch?v=rhJJynv47Pw |
| 5 | Author Deep Dive | ColPali: Document Retrieval with Vision-Language Models only (with Manuel Faysse) (Zeta Alpha) | https://www.youtube.com/watch?v=5zbwT4j_9KY |
| 6 | Binary Quantization | Optimizing Document Retrieval with ColPali and Qdrant's Binary Quantization (Qdrant) | https://www.youtube.com/watch?v=_A90A-grwIc |
| 7 | Evaluation Metrics | RAG Retrieval Evaluation Metrics Explained: Recall@K, Precision@K, MRR, MAP, NDCG (Praveen Reddy Learnings) | https://www.youtube.com/watch?v=-dIm4EyUrrM |

<details>
<summary>Optional Deep-Dive Reading & Reference Docs</summary>

If you prefer written technical references alongside or after the video track, bookmark these official resources:

- **ColPali Paper (arXiv:2407.01449):** [ColPali: Efficient Document Retrieval with Vision Language Models](https://arxiv.org/abs/2407.01449)
- **Hugging Face Blog:** [ColPali: Efficient Document Retrieval with Vision Language Models](https://huggingface.co/blog/manu/colpali)
- **Hugging Face Transformers Docs:** [ColQwen2 Model Documentation](https://huggingface.co/docs/transformers/en/model_doc/colqwen2)
- **Model Card:** [`vidore/colqwen2-v1.0-hf` (Hugging Face)](https://huggingface.co/vidore/colqwen2-v1.0-hf)
- **Official Native Cookbook:** [Use Transformers Native ColQwen2 (`colpali-cookbooks`)](https://github.com/tonywu71/colpali-cookbooks/blob/main/examples/use_transformers_native_colqwen2.ipynb)

</details>

---

## Week 3 Hands-On Milestone & Submission Checklist

Now put every concept from this mini-book into code—and watch late-interaction visual retrieval run head-to-head against your Week 1 Text-RAG and Week 2 CLIP baselines.

### Step-by-Step Instructions

1. **Reuse Your Week 1–2 Testbed**
   Bring the exact same **3–5 visually dense PDFs** and **10 queries** (5 pure text + 5 visual/chart/table/equation) with verified ground-truth `(doc, page)` pairs.

2. **Open [`visual_retrieval_workbook.ipynb`](visual_retrieval_workbook.ipynb) on a Google Colab T4 GPU**
   - Switch runtime to **GPU → T4** (`Runtime → Change runtime type → T4 GPU`).
   - Run through the workbook cells in order—no paid API keys or orchestration frameworks required.

3. **Implement Core Primitives from Scratch**
   - Implement `maxsim_score(query_emb, doc_emb)` in pure NumPy/PyTorch and verify it against the worked $2 \times 3$ toy matrix from Chapter 2.
   - Implement `compute_retrieval_metrics(ranks, k_values)` computing **Recall@1**, **Recall@3**, **MRR**, and **NDCG@5**.

4. **Index & Inspect with `vidore/colqwen2-v1.0-hf`**
   - Render every PDF page to an image and index all pages using **`vidore/colqwen2-v1.0-hf`** (native `transformers` API).
   - Generate **token-to-patch similarity heatmaps** for **at least 2 visual queries** and inspect which exact chart bars, table headers, or equation symbols light up.

5. **Benchmark Storage, Latency & Quantization**
   - Pack the FP16 patch embeddings into **1-bit binary vectors** and run the two-stage **Binary Quantized → FP16 Rerank** pipeline.
   - Measure FP16 vs. binary index size, compression ratio, and average per-query scoring latency.
   - Populate every table and reflection question in [`retrieval_benchmark_template.md`](retrieval_benchmark_template.md).

### Submission Checklist

- [ ] [`visual_retrieval_workbook.ipynb`](visual_retrieval_workbook.ipynb) runs end-to-end on a free Colab **T4 GPU** runtime with saved cell outputs.
- [ ] `maxsim_score` and `compute_retrieval_metrics` implemented from scratch and verified on the toy example.
- [ ] All PDF pages indexed with `vidore/colqwen2-v1.0-hf` and **token-to-patch similarity heatmaps** generated for **at least 2 visual queries**.
- [ ] **FP16 vs. 1-bit Binary Quantized → FP16 Rerank** benchmark completed with memory and latency measurements.
- [ ] Completed [`retrieval_benchmark_template.md`](retrieval_benchmark_template.md) (aggregate table, all 10 queries head-to-head, storage/latency table, and all 3 reflection questions answered).
