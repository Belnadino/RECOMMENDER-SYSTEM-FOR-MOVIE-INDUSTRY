# run_eval.py
import pandas as pd
import numpy as np
import pickle
import torch
import matplotlib.pyplot as plt
from sklearn.preprocessing import MultiLabelBinarizer
from sklearn.metrics.pairwise import cosine_similarity
import os

from models import CFRecommenderSVD, CBFRecommender, CombiGCNRecommender

# ---------------------------
# Settings
# ---------------------------
K_VALUES = [5, 10, 20, 30, 50, 100, 120]
ALPHA_RS1 = 0.2
ALPHA_RS2 = 0.2
PLOT_PATH = "evaluation/plots"
os.makedirs(PLOT_PATH, exist_ok=True)

# ---------------------------
# Helper Functions
# ---------------------------
def safe_list(x):
    return x if isinstance(x, list) else []

def ndcg_at_k(recommended_items, relevant_items, k):
    dcg = 0.0
    relevant_set = set(relevant_items)
    for rank, item in enumerate(recommended_items[:k], start=1):
        if item in relevant_set:
            dcg += 1.0 / np.log2(rank + 1)
    ideal_hits = min(len(relevant_set), k)
    idcg = sum(1.0 / np.log2(rank + 1) for rank in range(1, ideal_hits + 1))
    return dcg / idcg if idcg > 0 else 0.0

def get_topk_recommendations(scores, seen_items, k):
    scores_series = pd.Series(scores)
    scores_series = scores_series.drop(labels=list(seen_items), errors="ignore")
    return scores_series.nlargest(k).index.tolist()

# ---------------------------
# Hybrid Scoring
# ---------------------------
def get_hybrid_scores_rs1(user_id, cf_model, cbf_model, alpha=0.2):
    n_items = cbf_model.num_items
    cbf_scores = cbf_model.get_user_scores(user_id)
    cf_scores_aligned = np.zeros(n_items, dtype=np.float32)
    if user_id in cf_model.cf_preds_df.index:
        cf_row = cf_model.cf_preds_df.loc[user_id]
        for item_id, score in cf_row.items():
            if item_id < n_items:
                cf_scores_aligned[item_id] = score
    return alpha * cf_scores_aligned + (1 - alpha) * cbf_scores

def get_hybrid_scores_rs2(user_id, combi_model, cbf_model, alpha=0.2):
    n_items = cbf_model.num_items
    cbf_scores = cbf_model.get_user_scores(user_id)
    combi_scores_aligned = np.zeros(n_items, dtype=np.float32)
    if user_id in combi_model.user2idx:
        combi_raw = combi_model.get_user_scores(user_id)
        common_items = set(combi_model.item2idx.keys()) & set(cbf_model.item2id.keys())
        for raw_item_id in common_items:
            combi_idx = combi_model.item2idx[raw_item_id]
            cbf_idx = cbf_model.item2id[raw_item_id]
            combi_scores_aligned[cbf_idx] = combi_raw[combi_idx]
    if np.all(combi_scores_aligned == 0):
        return cbf_scores.copy()
    return alpha * combi_scores_aligned + (1 - alpha) * cbf_scores

# ---------------------------
# Evaluation
# ---------------------------
def evaluate_hybrid(model_name, hybrid_score_fn, test_user_items, train_user_history, item_profiles, k_values, mlb_global):
    rows = []
    users = sorted(test_user_items.keys())
    for k in k_values:
        ndcg_scores, diversity_scores = [], []
        for user_id in users:
            relevant_items = test_user_items.get(user_id, set())
            seen_items = train_user_history.get(user_id, set())
            if not relevant_items:
                continue
            scores = hybrid_score_fn(user_id)
            recommended_items = get_topk_recommendations(scores, seen_items, k)
            ndcg_scores.append(ndcg_at_k(recommended_items, relevant_items, k))
            diversity_scores.append(diversity_at_k(recommended_items, item_profiles, k, mlb_global))
        rows.append({
            "Model": model_name,
            "K": k,
            "NDCG@K": round(np.mean(ndcg_scores), 4) if ndcg_scores else 0.0,
            "Diversity@K": round(np.mean(diversity_scores), 4) if diversity_scores else 0.0
        })
    return pd.DataFrame(rows)

# ---------------------------
# Diversity Function
# ---------------------------
def diversity_at_k(recommended_items, item_profiles, k, mlb_global):
    top_items = recommended_items[:k]
    if len(top_items) < 2:
        return 0.0

    rec_movies = item_profiles.iloc[top_items].copy()
    rec_movies["genres_list"] = rec_movies["genres_list"].apply(safe_list)
    genre_matrix = mlb_global.transform(rec_movies["genres_list"])
    if genre_matrix.shape[0] < 2:
        return 0.0

    sim_matrix = cosine_similarity(genre_matrix)
    n = sim_matrix.shape[0]
    sum_sim = sim_matrix.sum() - n  # remove diagonal
    avg_sim = sum_sim / (n * (n - 1))
    return float(np.clip(1.0 - avg_sim, 0.0, 1.0))

# ---------------------------
# Plotting
# ---------------------------
def plot_comparison(summary_df):
    plt.figure(figsize=(8,6))
    plt.plot(summary_df['K'], summary_df['NDCG@K_RS1'], marker='o', label='RS1 NDCG')
    plt.plot(summary_df['K'], summary_df['NDCG@K_RS2'], marker='s', label='RS2 NDCG')
    plt.xlabel('Top-K')
    plt.ylabel('NDCG@K')
    plt.title('RS1 vs RS2 NDCG@K Comparison')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOT_PATH}/NDCG_RS1_vs_RS2.png")
    plt.close()

    plt.figure(figsize=(8,6))
    plt.plot(summary_df['K'], summary_df['Diversity@K_RS1'], marker='o', label='RS1 Diversity')
    plt.plot(summary_df['K'], summary_df['Diversity@K_RS2'], marker='s', label='RS2 Diversity')
    plt.xlabel('Top-K')
    plt.ylabel('Diversity@K')
    plt.title('RS1 vs RS2 Diversity@K Comparison')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f"{PLOT_PATH}/Diversity_RS1_vs_RS2.png")
    plt.close()

# ---------------------------
# Main
# ---------------------------
def main():
    print("Loading data...")
    item_profiles = pd.read_pickle("processed/item_profiles.pkl")
    train_df = pd.read_pickle("processed/train_df.pkl")
    test_df = pd.read_pickle("processed/test_df.pkl")
    item2id = pickle.load(open("processed/item2id.pkl", "rb"))

    # Ensure genres_list exists
    if "genres_list" not in item_profiles.columns:
        item_profiles["genres_list"] = [[] for _ in range(len(item_profiles))]
    else:
        item_profiles["genres_list"] = item_profiles["genres_list"].apply(safe_list)

    # Fit global MultiLabelBinarizer
    mlb_global = MultiLabelBinarizer()
    mlb_global.fit(item_profiles["genres_list"])

    # Prepare user histories
    train_user_history = train_df.groupby("user")["item"].apply(set).to_dict()
    test_user_items = test_df.groupby("user")["item"].apply(set).to_dict()

    # -----------------------------
    # Build RS1
    # -----------------------------
    print("Building RS1...")
    cf_model = CFRecommenderSVD(train_df, num_factors=15)
    cbf_rs1 = CBFRecommender(item_profiles, train_df, item2id)
    cbf_rs1.build_feature_matrix_tfidf(max_features=3000)

    # -----------------------------
    # Build RS2
    # -----------------------------
    print("Building RS2...")
    combi_model = CombiGCNRecommender(
        train_df,
        num_factors=64,
        num_layers=2,
        lr=0.01,
        epochs=50,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        model_path="processed/combigcn_model.pth"
    )
    cbf_rs2 = CBFRecommender(item_profiles, train_df, item2id)
    cbf_rs2.build_feature_matrix_tfidf(max_features=3000)

    # -----------------------------
    # Evaluate RS1
    # -----------------------------
    print("Evaluating RS1...")
    rs1_results = evaluate_hybrid(
        "RS1",
        lambda uid: get_hybrid_scores_rs1(uid, cf_model, cbf_rs1, alpha=ALPHA_RS1),
        test_user_items,
        train_user_history,
        item_profiles,
        K_VALUES,
        mlb_global
    )

    # -----------------------------
    # Evaluate RS2
    # -----------------------------
    print("Evaluating RS2...")
    rs2_results = evaluate_hybrid(
        "RS2",
        lambda uid: get_hybrid_scores_rs2(uid, combi_model, cbf_rs2, alpha=ALPHA_RS2),
        test_user_items,
        train_user_history,
        item_profiles,
        K_VALUES,
        mlb_global
    )

    # Combine results
    results_df = pd.concat([rs1_results, rs2_results], ignore_index=True)
    summary_df = results_df.pivot(index="K", columns="Model", values=["NDCG@K", "Diversity@K"])
    summary_df.columns = [f"{metric}_{model}" for metric, model in summary_df.columns]
    summary_df = summary_df.reset_index().round(4)

    # -----------------------------
    # Show results
    # -----------------------------
    print("\n===== FULL EVALUATION RESULTS =====")
    print(results_df.to_string(index=False))
    
    print("\n===== COMPARISON SUMMARY =====")
    print(summary_df.to_string(index=False))

    # Save CSVs
    results_df.to_csv("evaluation/evaluation_results_long.csv", index=False)
    summary_df.to_csv("evaluation/evaluation_results_summary.csv", index=False)
    print("Saved CSVs.")

    # Plot RS1 vs RS2 comparison
    plot_comparison(summary_df)
    print(f"Plots saved in {PLOT_PATH}")

if __name__ == "__main__":
    main()