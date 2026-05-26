# 📊 Design and Development of Recommender Systems for Online Movie Streaming Industry

**Student ID:** ykwx38
**Module:** Recommender Systems / Machine Learning Project
**Author:** Belnadino Mgimba

---

# 📌 Overview

This project investigates the design, implementation, and evaluation of **hybrid recommender systems** for an online movie streaming platform.

Two systems are developed and compared:

* **RS1:** Hybrid recommender combining
  Collaborative Filtering (SVD) + Content-Based Filtering (TF-IDF)

* **RS2:** Advanced hybrid recommender combining
  Graph-based Collaborative Filtering (CombGCN) + Content-Based Filtering (TF-IDF)

Both systems are evaluated using **ranking accuracy (NDCG@K)** and **diversity metrics**, with a focus on balancing **relevance, novelty, and ethical recommendation behaviour**.

---

# 🎯 Domain of Application & Purpose

## Domain

Online movie streaming platforms where users interact with large-scale and continuously growing catalogues.

## Purpose

* Increase **user engagement and retention**
* Improve **content discovery and personalization**
* Enhance **platform profitability through better recommendations**

📚 Based on: Harper & Konstan (2015), Koren et al. (2009), Roy & Dutta (2022)

---

# 📂 Datasets & Data Preparation

## Datasets Used

| Dataset               | Size          | Content                                           |
| --------------------- | ------------- | ------------------------------------------------- |
| MovieLens 20M         | 138,000 users | 20M ratings                                       |
| Kaggle Movies Dataset | 27,000 movies | Metadata (genres, cast, director, overview, year) |

## Metadata Features

* Genres
* Keywords
* Overview
* Cast / Actors
* Director
* Release Year

---

## Data Preprocessing Steps

* Merged MovieLens + Kaggle metadata → **11,815 overlapping movies**
* Cleaned invalid ratings → **440,574 valid interactions**
* Filtered users with ≥ 5 ratings
* Train/Test split: **80% / 20%**
* Built user watch histories for filtering seen items

📚 Based on Ricci et al. (2011)

---

# 📊 Data Analysis Insights

## Rating Distribution

* Ratings heavily skewed toward **3–5 stars**
* Risk of CF over-predicting high ratings

### Mitigation

* Use of **matrix factorization (SVD / GCN)** with:

  * user bias
  * item bias
  * latent factors

---

# 🧠 Recommender System Design

## Hybrid Strategy

Both systems combine:

* Collaborative Filtering (CF)
* Content-Based Filtering (CBF)

## Why Hybrid?

| Method | Strength                | Weakness                |
| ------ | ----------------------- | ----------------------- |
| CF     | Captures user behaviour | Cold start + sparsity   |
| CBF    | Solves cold-start       | Limited personalization |
| Hybrid | Combines both strengths | More complex            |

📚 Koren et al. (2009), Zhang et al. (2019)

---

# ⚙️ RS1: System Design

## Components

### Collaborative Filtering (SVD)

* Latent factor model
* 15 latent dimensions
* Handles user-item interactions

### Content-Based Filtering (TF-IDF)

* Max features: 3000
* Uses movie metadata

## Hybrid Formula

```
Final Score = 0.2 * CF + 0.8 * CBF
```

### Key Design Choice

* α = 0.2 selected after experiments balancing:

  * NDCG (accuracy)
  * Diversity (novelty)

---

## RS1 Pipeline

* Build user-item matrix
* Train SVD model
* Compute TF-IDF similarity
* Combine scores (weighted fusion)
* Generate Top-5 recommendations per user

---

# ⚙️ RS2: System Design (Advanced Model)

## Improvements over RS1

### Collaborative Filtering (CombGCN)

* Graph-based neural recommender
* User-item graph + user-user relationships
* 64 embedding dimensions
* 2 GCN layers

### Content-Based Filtering

* Same TF-IDF representation

## Hybrid Formula

```
Final Score = 0.2 * CombGCN + 0.8 * CBF
```

---

## RS2 Pipeline

* Build interaction graph
* Train CombGCN embeddings
* Compute TF-IDF vectors
* Combine graph + content signals
* Generate Top-5 recommendations

---

# 🧪 Evaluation Metrics

## 1. NDCG@K

Measures ranking quality:

* Higher score = better relevance at top positions

## 2. Diversity@K

Measures variety of recommendations:

* Higher = less repetitive, more exploratory

📚 Harper & Konstan (2015)

---

# 📈 Experimental Results Summary

## RS1 Results

* CF: Low accuracy but high diversity
* CBF: Moderate accuracy
* Hybrid: Best balance for RS1

### Observations

* NDCG low overall (~0.002–0.022)
* Diversity improves with hybridization

---

## RS2 Results

* CombGCN improves ranking vs SVD
* Hybrid achieves:

  * Higher NDCG (~0.023–0.059)
  * High diversity (~0.88+)

### Key Insight

RS2 improves both:

* Relevance ✔
* Diversity ✔

---

# ⚖️ RS1 vs RS2 Comparison

| Metric              | RS1      | RS2          |
| ------------------- | -------- | ------------ |
| NDCG                | Lower    | Higher       |
| Diversity           | Moderate | High         |
| Explainability      | Easier   | More complex |
| Overall Performance | Baseline | Best         |

---

## Conclusion

* RS2 significantly outperforms RS1 in both:

  * Ranking quality
  * Recommendation diversity

* RS1 provides better interpretability

* RS2 provides better real-world recommendation quality

📌 Final conclusion:
**RS2 is the superior system due to better balance between relevance and novelty.**

---

# ⚠️ Ethical Considerations

## Key Issues

### 1. Filter Bubble

* RS1 reduces repetition but still limited relevance
* RS2 improves exploration and novelty

### 2. User Satisfaction

* RS2 leads to higher satisfaction due to better ranking

### 3. Explainability

* RS1 easier to explain
* RS2 more complex (graph-based reasoning)

### 4. Transparency Trade-off

* Performance vs interpretability

---

# 📁 Project Structure

```
movielens/
The_movie_dataset/

processed/              # Preprocessed data + models + outputs
evaluation/             # Graphs, Excel results

processed_data.py      # Data preprocessing pipeline
alphafind.py           # Alpha tuning experiments

train_RS1.py           # Train SVD + TF-IDF model
train_RS2.py           # Train CombGCN + TF-IDF model

evaluation_RS1.py      # Evaluate RS1
evaluation_RS2.py      # Evaluate RS2
run_eval.py            # Compare RS1 vs RS2

RS1.py                 # CLI recommender (RS1)
RS2.py                 # CLI recommender (RS2)

models.py              # Core ML models
```

---

# ▶️ Usage

## 1. Prepare Data

```bash
python3 processed_data.py
```

## 2. Train RS1

```bash
python3 train_RS1.py
```

## 3. Train RS2

```bash
python3 train_RS2.py
```

## 4. Evaluate RS1

```bash
python3 evaluation_RS1.py
```

## 5. Evaluate RS2

```bash
python3 evaluation_RS2.py
```

## 6. Compare Systems

```bash
python3 run_eval.py
```

## 7. Run CLI Recommender

```bash
python3 RS1.py
python3 RS2.py
```

---

# 🚀 Future Work

* Replace TF-IDF with SBERT embeddings
* Improve GCN architecture (LightGCN / NGCF tuning)
* Deploy as web-based recommendation API
* Add real-time recommendation updates
* Integrate explainable AI (XAI)

---
