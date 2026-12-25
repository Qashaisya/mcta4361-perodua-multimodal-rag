# Perodua Multimodal RAG — 3D Modality (Round 1)

**Course:** MCTA 4361 Natural Language Processing (Semester 1, 2026/2027)  
**Modality Owner:** 3D / CAD (`cad-*`)  
**Milestone:** Week 13 Checkpoint — Round 1 Individual Evaluation

---

## 1. Repository Structure

```text
perodua_rag_3d/
├── src/
│   └── rag_3d_eval_round1.ipynb    # Indexing, retrieval, judge & agreement notebook
├── data/
│   └── sources.csv                 # Item IDs, descriptions, source types & licences
├── queries/
│   └── 3d_owner.csv                # 10 test queries (incl. cross-modal) + ground truth
├── eval/
│   ├── outputs.csv                 # Raw retrieval & generator outputs per query
│   └── outputs_judged.csv          # Judge scores + manual human faithfulness scores
└── README.md
```

> **Heavy files (`.stl`, `.png`, `.faiss`):** Stored in Google Drive (`perodua_rag_3d/`) to keep the GitHub repository lightweight.  
> **Drive link:** https://drive.google.com/drive/folders/1olSHMGQGFRqgeptz_DtPbPy5JDtB4y5L?usp=sharing

---

## 2. Models & Prompts

- **Multimodal Retriever:** `siglip_3d` (`google/siglip-base-patch16-224`, 86M)
- **Text-Only Baseline:** `bge_text` (`BAAI/bge-small-en-v1.5`, 33M)
- **Generator (answers):** `qwen2.5:7b-instruct` (temperature `0`)
- **Automated Judge:** `llama3.2:3b` (temperature `0`)
- **Rubric (Groundedness / Faithfulness):**
  - `2` = every claim in the answer is supported by the retrieved items
  - `1` = partly supported
  - `0` = not supported

---

## 3. Week 13 (Round 1) — Evaluation Results

Evaluated on **20 rows** (`q3d-01` to `q3d-10`, across both `siglip_3d` and `bge_text`). All 10 queries are cross-modal (8 Text-to-3D, 2 Image-to-3D).

| System | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Cross-modal R@10 | Faithfulness (Judge) | Faithfulness (Human) | Judge-Human Agreement | Median Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `siglip_3d` (multimodal) | `0.80` | `1.00` | `1.00` | `0.8450` | `1.00` | `0.90` | `1.50` | `30.0%` (κ = `0.1304`) | `1805.9` |
| `bge_text` (text-only) | `0.90` | `1.00` | `1.00` | `0.9500` | `1.00` | `0.90` | `1.50` | `30.0%` (κ = `0.1304`) | `1732.1` |

### Judge vs. Human Agreement Summary
- **Evaluated rows:** 20
- **Exact Agreement:** **30.0%** (6 / 20 exact matches)
- **Cohen's Kappa:** **0.1304** (slight agreement)
- **Takeaway:** Both retrievers achieved **100% Recall@5, Recall@10, and Cross-modal R@10**, and identical average faithfulness (`1.50` human vs `0.90` automated judge). `bge_text` edged ahead on Text-to-3D ranking (`MRR@10 = 0.9500` vs `0.8450`) and median latency (`1732.1 ms` vs `1805.9 ms`). The `0.6`-point faithfulness gap reflects that the smaller `llama3.2:3b` judge is overly conservative—frequently capping accurate, well-cited answers at `1` instead of awarding a `2`.

---

## 4. Error Analysis (3 Key Cases)

1. **`q3d-07` — Windshield wiper frame (Text to 3D)**
   - **What came back:** Both `bge_text` (`MRR = 1.00`, `cad-15` at Rank #1) and `siglip_3d` (`MRR = 0.25`, `cad-15` at Rank #4) returned *"Not found in the maintenance and inspection records."* (`0` from both human and judge).
   - **Why it failed:** This was a **generation refusal error**, not a retrieval miss—the correct model (`cad-15`) was inside the top 5 for both systems, but `qwen2.5:7b-instruct` refused to answer from it.
   - **Proposed fix:** Tighten the answer prompt to explicitly instruct the generator to cite any matching `cad-*` item description in the retrieved context, and verify whether `cad-15`'s metadata wording matches the query phrasing.

2. **`q3d-08` — Front bumper (Text to 3D)**
   - **What came back:** `bge_text` retrieved `cad-16` at Rank #1 (`MRR = 1.00`, `1607.7 ms`) and cited `[cad-16]` (`GrabCAD - Bumper (exercise)`). `siglip_3d` retrieved `cad-17` at Rank #5 (`MRR = 0.20`, `1586.2 ms`) behind door panels (`cad-14`, `cad-13`, `cad-12`) and side mirror (`cad-22`), and cited `[cad-17]` (`2013 Porsche Cayman front bumper`).
   - **Why it failed:** Visual/3D embeddings (`siglip_3d`) confused smooth body-panel renders (`cad-12`/`13`/`14`) with a bumper, while keyword matching (`bge_text`) locked directly onto the word *"bumper"* in the metadata.
   - **Proposed fix:** Add multi-angle 2D renders with clearer lighting/silhouettes for body-panel CAD parts, or combine `siglip_3d` and `bge_text` scores using hybrid retrieval / reranking.

3. **`q3d-10` — Leaking shock absorber (Image to 3D)**
   - **What came back:** `siglip_3d` retrieved `cad-21` at Rank #1 and `cad-20` at Rank #3 (`MRR = 1.00`, `1630.1 ms`), citing `[cad-21] shock absorber strut`. `bge_text` ranked `cad-23` (piston) at Rank #1 and `cad-21` at Rank #2 (`MRR = 0.50`, `942.5 ms`), citing `[cad-21]`.
   - **Why it failed:** In this **Image-to-3D** query, `bge_text` struggled without an exact text match and pulled a piston (`cad-23`) first, whereas `siglip_3d` matched the strut geometry directly at Rank #1.
   - **Proposed fix:** Use image-embedding retrieval (`siglip_3d`) as the primary signal for Image-to-3D queries, and route Text-to-3D queries through hybrid text + visual fusion.

---

## 5. How to Reproduce Round 1
1. Open `src/rag_3d_eval_round1.ipynb` in Google Colab.
2. Mount Google Drive containing the `perodua_rag_3d/` folder (with `.stl`, `.png`, and `.faiss` assets).
3. Run all cells to execute retrieval, generate answers with `qwen2.5:7b-instruct`, run `llama3.2:3b` judging, and compute the agreement metrics from `eval/outputs_judged.csv`.
