<div align="center">

<img src="https://capsule-render.vercel.app/api?type=waving&amp;color=gradient&amp;customColorList=12,20,24&amp;height=180&amp;section=header&amp;text=RecommendIQ%20AI&amp;fontSize=52&amp;fontColor=ffffff&amp;desc=Project%2006%20%2F%2060&amp;descAlignY=75" alt="RecommendIQ AI — Project 06" width="100%" />

# 🛒 RecommendIQ AI
### Intelligent E-Commerce Recommendation Engine
**PROJECT 06 / 60 · DATA SCIENCE & ML ENGINEERING · CORPORATE PORTFOLIO 2027**

![Python](https://img.shields.io/badge/Python-ML-3776AB?style=for-the-badge) ![Gradio](https://img.shields.io/badge/Gradio-12_Tabs-F59E0B?style=for-the-badge) ![FastAPI](https://img.shields.io/badge/FastAPI-12_Endpoints-009688?style=for-the-badge)

![Data](https://img.shields.io/badge/Interactions-200K-7C3AED?style=for-the-badge) ![NDCG](https://img.shields.io/badge/NDCG%4010-0.04775-2563EB?style=for-the-badge) ![Tests](https://img.shields.io/badge/API_Tests-38%2F38-16A34A?style=for-the-badge)

![Government career](https://img.shields.io/badge/Former_Service-Govt_of_India-FF9933?style=for-the-badge) ![Ordnance Factories](https://img.shields.io/badge/Former_Service-Ordnance_Factories-138808?style=for-the-badge)

## 👤 Author — Narendra Nandyala

<img src="https://images.openai.com/static-rsc-4/ZdVwGmOoBaPXEub0ZgLNbB6iLiMuv-NvXBIRg4JlPQ9WlFNgfYW4EW6yjGMA5HJguTxhDLuzMCYOmhvWxENzFoNRiRlHFNmm6vr1CTIBs2saxo703xyhXRaugeNgMApaaf43PE8ScsJXTeAI0AF-d9YBJNxMa7yYwag6bwJ8tzs?purpose=inline" alt="Indian National Emblem" width="90" /> &nbsp; &nbsp; <img src="https://images.openai.com/static-rsc-4/hDqRg0U15a-dAR4w4Uxq3ScU5IajI3SW9LFUVTCiKQFW5ylN0FVDcztN3bcqtANGm9gN5qPS3qAVtpBkz9KoLH3pFp1QiMhK5ASx4lKIZW06-ckxx9ZfjhfIdu7sqwy3pqtq6lWf11F2UsYAS8BDfIG8O-gAkiYG2jZSz7WNUMs?purpose=inline" alt="Ordnance Factories insignia" width="90" />

**Former Government Service — Historical Professional Background**

**Former Jr Works Manager (Group-B Gazetted, Ministry of Defence, Govt of India)**

Former Government of India / Ordnance Factories professional  
**MCA (Cyber Security) — SRM-IST, Pursuing**

[![Portfolio](https://img.shields.io/badge/Professional_Portfolio-2027-7C3AED?style=for-the-badge)](https://naren-profile2027.netlify.app/) [![GitHub](https://img.shields.io/badge/GitHub-narenmrkp-24292F?style=for-the-badge&logo=github)](https://github.com/narenmrkp)

</div>

> Independent personal portfolio project. Former service is biographical; no government affiliation or endorsement is implied.




[Full standalone report](RecommendIQ_Full_Report.html) · [API evidence](api_evidence/tests.csv)

## 🟣 Business requirements & purpose
Rank unseen products for existing customers, discover similar products, provide popularity fallback for new customers, expose ranking explanations and authenticated APIs. This is a synthetic offline prototype, not a deployed retail service.

## 🟣 Executive summary
5,000 customers, 1,000 products, 200,000 weighted interactions, five algorithms, 12 Gradio modules and 12 REST endpoints. Hybrid NDCG@10 is 0.047752 versus popularity 0.009378 (about 5.09×).

## 🟣 Dataset & experimental design
Seed 42; ten categories; 40 unique products per customer. First 30 interactions train (150,000), next five validation (25,000), last five test (25,000). Per-user event order, not global timestamps. Fixed training model; validation items excluded during test ranking.

## 🟣 Architecture & process
Synthetic catalogue and interactions → sparse user-item matrix → popularity, content cosine features, item-item cosine similarity and 40-component truncated SVD → min-max score normalization and weighted hybrid → seen-item filtering → Top-K ranking → Gradio / FastAPI → evidence exports.

## 🟣 Hybrid selection
Four candidate weight combinations evaluated on validation NDCG@10. Selected popularity 0.1, content 0.6, ItemCF 0.2, SVD 0.1. Ranking scores are not purchase probabilities.

## 🟣 Business interpretation
Customer 1024: Books dominate training preferences; hybrid ranks product 763 first (score 0.98046), popularity ranks product 345 first. Hybrid top ten has one category and mean pairwise content distance 0.0037. ItemCF coverage@10 is 76.2% versus hybrid 41.1%. No measured revenue or conversion lift.

## 🟣 API & reproducibility
38/38 tests passed: 17 functional, 15 validation, 6 authentication. 100,000 reference rows, six verified near-tie mismatches, zero invalid users, max score error 4.91738e-7. Mean 7.13 ms, p95 8.34 ms over 20 sequential in-process requests, excluding network.

## 🟣 Limitations & future improvements
Low absolute recall@10 (6.116%); synthetic preferences and simple catalogue features; no global timestamps, separate cold-start evaluation, online A/B tests, production load tests or measured revenue. History is in memory. Improve diversity with re-ranking, use real interaction data and temporal holdout. Tab 08 stacked bars are not appropriate for comparing K; use grouped charts supplied here.

## 🟣 Setup & evidence provenance
Private Colab source and trained model retained by author; available to recruiters on request. Run Phase 1 then corrected Phase 2 and Phase 3 with the original ZIP in /content. Dependencies: numpy, pandas, scipy, scikit-learn, joblib, matplotlib, plotly, Gradio 6.5.1, FastAPI, httpx, Pydantic 2. Reports are recorded outputs, not live inference. API keys must not be published.

## 📊 Independent test metrics
| model | k | precision | recall | ndcg | hit_rate | mrr | coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Popularity | 5 | 0.005760 | 0.005760 | 0.005810 | 0.028800 | 0.013337 | 0.009000 |
| Popularity | 10 | 0.006200 | 0.012400 | 0.009378 | 0.060000 | 0.017306 | 0.015000 |
| Popularity | 20 | 0.006210 | 0.024840 | 0.014645 | 0.118000 | 0.021204 | 0.027000 |
| Content | 5 | 0.031440 | 0.031440 | 0.030942 | 0.149000 | 0.067663 | 0.225000 |
| Content | 10 | 0.030040 | 0.060080 | 0.046452 | 0.264200 | 0.082662 | 0.319000 |
| Content | 20 | 0.029300 | 0.117200 | 0.070638 | 0.457000 | 0.095765 | 0.465000 |
| ItemCF | 5 | 0.029880 | 0.029880 | 0.030485 | 0.139000 | 0.067907 | 0.648000 |
| ItemCF | 10 | 0.030120 | 0.060240 | 0.046963 | 0.264400 | 0.084390 | 0.762000 |
| ItemCF | 20 | 0.027940 | 0.111760 | 0.068794 | 0.438600 | 0.096194 | 0.899000 |
| SVD | 5 | 0.028040 | 0.028040 | 0.028824 | 0.133200 | 0.065280 | 0.584000 |
| SVD | 10 | 0.026360 | 0.052720 | 0.042220 | 0.234800 | 0.078621 | 0.709000 |
| SVD | 20 | 0.025040 | 0.100160 | 0.062347 | 0.398600 | 0.089809 | 0.836000 |
| Hybrid | 5 | 0.031440 | 0.031440 | 0.031698 | 0.149800 | 0.070797 | 0.316000 |
| Hybrid | 10 | 0.030580 | 0.061160 | 0.047752 | 0.268400 | 0.086139 | 0.411000 |
| Hybrid | 20 | 0.028880 | 0.115520 | 0.070884 | 0.445000 | 0.098381 | 0.556000 |

## Architecture
```mermaid
flowchart LR
 A[Interactions] --> B[Sparse matrix]
 B --> C[Four rankers]
 C --> D[Hybrid ranking]
 D --> E[Top K]
 E --> F[Gradio and FastAPI]
```

## Original work proof

### 01 — Executive dashboard
![Executive dashboard](screenshots/01.png)

### 02 — Personalized recommendations (Popularity selected)
![Personalized recommendations (Popularity selected)](screenshots/02.png)

### 03 — Similar products
![Similar products](screenshots/03.png)

### 04 — Customer preferences
![Customer preferences](screenshots/04.png)

### 05 — Cold start
![Cold start](screenshots/05.png)

### 06 — Hybrid weights
![Hybrid weights](screenshots/06.png)

### 07 — Model comparison
![Model comparison](screenshots/07.png)

### 08 — Top-K analytics
![Top-K analytics](screenshots/08.png)

### 09 — Coverage and diversity
![Coverage and diversity](screenshots/09.png)

### 10 — Batch recommendations
![Batch recommendations](screenshots/10.png)

### 11 — Ranking explanations
![Ranking explanations](screenshots/11.png)

### 12 — Reports and history
![Reports and history](screenshots/12.png)

## Evaluation charts
![coverage](charts/coverage.png)
![hit_rate](charts/hit_rate.png)
![mrr](charts/mrr.png)
![ndcg](charts/ndcg.png)
![precision](charts/precision.png)
![recall](charts/recall.png)
