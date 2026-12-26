# Perodua Multimodal RAG — 3D Modality (Round 1)

**Course:** MCTA 4361 Natural Language Processing (Semester 1, 2026/2027)  
**Modality Owner:** 3D / CAD (`cad-*`) — **Qashrina Aisya binti Mohd Nazarudin (`2315184`)**  
**Milestone:** Week 13 Checkpoint — Round 1 Individual Evaluation

---

## 1. Repository Structure

```text
perodua_rag_3d/
├── src/
│   └── rag_3d_eval_round1.ipynb    # Indexing, retrieval, judge, merge & rubric notebook
├── data/
│   └── sources.csv                 # Item IDs, descriptions, source types & licences
├── queries/
│   └── 3d_owner.csv                # 10 test queries (incl. cross-modal) + ground truth
├── eval/
│   ├── outputs.csv                 # Raw retrieval & generator outputs per query
│   ├── human_scoring_sheet.csv     # Manual human faithfulness scores (0/1 observed)
│   ├── outputs_judged.csv          # Merged automated judge + human scores (20/20 rows)
│   └── round1_rubric_table.csv     # Final aggregated Round 1 metrics table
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
- **Rubric (Groundedness / Faithfulness — Proposal `0 / 1 / 2` Prompt):**
  - `2` = every claim in the answer is supported by the retrieved items
  - `1` = partly supported
  - `0` = not supported / over-abstention despite relevant retrieval
  - **Round 1 note:** The judge prompt and parser in `src/rag_3d_eval_round1.ipynb` follow the proposal's `0 / 1 / 2` scale (`\b([012])\b`), but empirically all 20 executed rows scored `0` or `1` (no `2`s) from both `llama3.2:3b` and manual human review.

---

## 3. Week 13 (Round 1) — Evaluation Results

Evaluated on **20 rows** (`q3d-01` to `q3d-10`, across both `siglip_3d` and `bge_text`, `0` missing human scores). All 10 queries are cross-modal (8 Text-to-3D, 2 Image-to-3D).

| System | Recall@1 | Recall@5 | Recall@10 | MRR@10 | Cross-modal R@10 | Faithfulness (Judge) | Faithfulness (Human) | Judge-Human Agreement | Cohen's Kappa (κ) | Median Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `siglip_3d` (multimodal) | `0.80` | `1.00` | `1.00` | `0.845` | `1.00` | `1.00` | `0.90` | `90.0%` (`0.9`) | `0.0` | `1439.0` |
| `bge_text` (text-only) | `0.90` | `1.00` | `1.00` | `0.950` | `1.00` | `0.90` | `0.90` | `100.0%` (`1.0`) | `1.0` | `1604.7` |

### Judge vs. Human Agreement Summary
- **Evaluated rows:** 20 (`Remaining NaN human_score rows: 0 / 20`)
- **Exact Agreement:** **95.0%** overall (19 / 20 exact matches) — **100%** (`10/10`) for `bge_text`, **90%** (`9/10`) for `siglip_3d`
- **Cohen's Kappa:** **`1.0`** for `bge_text`; **`0.0`** for `siglip_3d` (prevalence paradox)
- **Takeaway:** Both retrievers achieved **100% Recall@5, Recall@10, and Cross-modal R@10**. `bge_text` led on top-1 ranking (`MRR@10 = 0.950` vs `0.845`), while `siglip_3d` was faster (`1439.0 ms` vs `1604.7 ms`). On `siglip_3d`, 9 of 10 rows shared the same positive score and only one row (`q3d-07`) disagreed, which collapses Cohen's Kappa to `0.0` despite high raw agreement (`90%`).

---

## 4. Error Analysis (3 Key Cases)

1. **`q3d-07` — Windshield wiper frame (Text to 3D)**
   - **What came back:** Both `bge_text` (`R@1 = 1.0`, `MRR = 1.0`, `cad-15` at Rank #1) and `siglip_3d` (`R@1 = 0.0`, `MRR = 0.25`, `cad-15` at Rank #4) returned *"Not found in the maintenance and inspection records."*
   - **Scores:** `bge_text`: `Judge = 0`, `Human = 0` | `siglip_3d`: `Judge = 1`, `Human = 0` (the lone judge–human disagreement).
   - **Why it failed:** This was a **generator over-abstention error** and a **judge mismatch**, not a retrieval miss—`cad-15` was in the top 5 for both systems, yet `qwen2.5:7b-instruct` refused to answer, and `llama3.2:3b` still awarded `1` on `siglip_3d`.
   - **Proposed fix:** Tighten the abstention/grounding prompt to explicitly cite any matching `cad-*` item description in the retrieved context, and pass top-1/top-3 context (or enrich inspection metadata) to reduce prompt-to-corpus mismatch.

2. **`q3d-08` — Front bumper (Text to 3D)**
   - **What came back:** `bge_text` retrieved `cad-16` at Rank #1 (`MRR = 1.0`) and cited `[cad-16]` (`GrabCAD - Bumper (exercise)`). `siglip_3d` retrieved `cad-17` at Rank #5 (`MRR = 0.20`) behind door panels (`cad-14`, `cad-13`, `cad-12`) and side mirror (`cad-22`), and cited `[cad-17]` (`Porsche Cayman front bumper`).
   - **Scores:** `Judge = 1`, `Human = 1` on both systems.
   - **Observation:** Rank noise did not break grounding—both systems cited one valid relevant ID (`cad-16` or `cad-17`). For Round 2, multi-angle renders or hybrid `siglip_3d` + `bge_text` reranking can improve top-1 precision on smooth body panels.

3. **`q3d-10` — Leaking shock absorber (Image to 3D)**
   - **What came back:** `siglip_3d` retrieved `cad-21` at Rank #1 and `cad-20` at Rank #3 (`MRR = 1.0`), citing `[cad-21] shock absorber strut`. `bge_text` ranked `cad-23` (piston) at Rank #1 and `cad-21` at Rank #2 (`MRR = 0.50`), citing `[cad-21]`.
   - **Scores:** `Judge = 1`, `Human = 1` on both systems.
   - **Observation:** In this **Image-to-3D** query, `siglip_3d` matched the strut geometry directly at Rank #1, while `bge_text` pulled a piston first. Using `siglip_3d` as the primary signal for Image-to-3D queries and hybrid fusion for Text-to-3D queries is the main Round 2 routing takeaway.

---

## 5. How to Reproduce Round 1
1. Open `src/rag_3d_eval_round1.ipynb` in Google Colab (CUDA / T4 GPU recommended) with Ollama running locally on `http://localhost:11434`.
2. Mount Google Drive containing the `perodua_rag_3d/` folder (with `.stl`, `.png`, and `.faiss` assets).
3. Run the retrieval, generation (`qwen2.5:7b-instruct`, temperature `0`), and judging (`llama3.2:3b`, temperature `0`) pass to produce fresh `eval/outputs.csv` and `eval/outputs_judged.csv`.
4. Merge manual scores from `eval/human_scoring_sheet.csv` into `eval/outputs_judged.csv`, then run the rubric/agreement cell to generate `eval/round1_rubric_table.csv`.
5. **Execution-order caveat:** In the submitted notebook, the merge and rubric cells were executed post-run out of strict cell order (merge cell at execution `4`, rubric cell at execution `9`), so avoid blind *Run All* if you want to preserve previously merged `human_score` values without first confirming `eval/human_scoring_sheet.csv` is populated.
