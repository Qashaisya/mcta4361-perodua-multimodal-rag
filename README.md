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
