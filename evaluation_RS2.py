import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from models import CBFRecommender, CombiGCNRecommender, WeightedHybridCombiGCN
from sklearn.metrics.pairwise import cosine_similarity


# -----------------------------
# Evaluation Metrics
# -----------------------------
def ndcg_at_k(ranked_list, relevant_set, k):
    dcg = 0.0
    for i, item in enumerate(ranked_list[:k]):
        if item in relevant_set:
            dcg += 1 / np.log2(i + 2)

    idcg = sum(1 / np.log2(i + 2) for i in range(min(len(relevant_set), k)))
    return dcg / idcg if idcg > 0 else 0.0


def diversity_at_k(ranked_items, feature_matrix, k):
    """
    Compute diversity@K = 1 - average pairwise cosine similarity
    ranked_items must be in CBF internal item-index space
    """
    items = ranked_items[:k]
    if len(items) <= 1:
        return 0.0

    vectors = feature_matrix[items]

    if hasattr(vectors, "toarray"):
        vectors = vectors.toarray()

    sim_matrix = cosine_similarity(vectors)
    n = len(items)

    sum_sim = sim_matrix.sum() - n
    avg_sim = sum_sim / (n * (n - 1))

    return max(0.0, min(1.0, 1.0 - avg_sim))


# -----------------------------
# Helpers for aligned evaluation
# -----------------------------
def map_raw_items_to_internal(raw_items, item2id):
    return set(item2id[item] for item in raw_items if item in item2id)


def get_seen_items(user_id, train_df, item2id):
    raw_seen = train_df.loc[train_df['user'] == user_id, 'item'].values
    return map_raw_items_to_internal(raw_seen, item2id)


def get_relevant_items(user_id, test_df, item2id):
    raw_relevant = test_df.loc[test_df['user'] == user_id, 'item'].values
    return map_raw_items_to_internal(raw_relevant, item2id)


def get_cbf_scores_aligned(user_id, cbf_model):
    """
    CBF already returns scores in CBF internal item-index space.
    """
    return cbf_model.get_user_scores(user_id).copy()


def get_combigcn_scores_aligned(user_id, combi_model, cbf_model):
    """
    Align CombiGCN scores to CBF internal item-index space.
    """
    num_items = cbf_model.num_items
    aligned_scores = np.full(num_items, np.nan, dtype=np.float32)

    if user_id not in combi_model.user2idx:
        return np.zeros(num_items, dtype=np.float32)

    combi_raw = combi_model.get_user_scores(user_id)

    for raw_item_id, cbf_idx in cbf_model.item2id.items():
        if raw_item_id in combi_model.item2idx:
            combi_idx = combi_model.item2idx[raw_item_id]
            aligned_scores[cbf_idx] = combi_raw[combi_idx]

    if np.isnan(aligned_scores).all():
        return np.zeros(num_items, dtype=np.float32)

    min_val = np.nanmin(aligned_scores)
    aligned_scores = np.where(np.isnan(aligned_scores), min_val, aligned_scores)
    return aligned_scores


def get_hybrid_scores_aligned(user_id, hybrid_model):
    """
    Hybrid already returns scores in CBF internal item-index space.
    Disable seen-item removal here so evaluation handles it consistently.
    """
    return hybrid_model.get_hybrid_scores(user_id, remove_seen=False).copy()


# -----------------------------
# RS2 Evaluation
# -----------------------------
def evaluate_rs2(
    train_df,
    test_df,
    item_profiles,
    item2id,
    user_list,
    K_list=[5, 10, 20, 30, 50, 100],
    alpha=0.2
):
    os.makedirs('evaluation', exist_ok=True)
    print("Building RS2 models (CBF + CombiGCN Hybrid)...")

    cbf_model = CBFRecommender(item_profiles, train_df, item2id)
    cbf_model.build_feature_matrix_tfidf(max_features=3000)

    combi_model = CombiGCNRecommender(train_df)
    hybrid_model = WeightedHybridCombiGCN(cbf_model, combi_model, alpha=alpha)

    feature_matrix = cbf_model.feature_matrix
    all_results = []

    for K in K_list:
        ndcg_scores, div_scores = {}, {}

        for model_name in ['CBF', 'CombiGCN', 'Hybrid']:
            ndcg_list, div_list = [], []

            for user_id in user_list:
                seen_items = get_seen_items(user_id, train_df, item2id)
                relevant_items = get_relevant_items(user_id, test_df, item2id)

                if len(relevant_items) == 0:
                    continue

                if model_name == 'CBF':
                    scores = get_cbf_scores_aligned(user_id, cbf_model)
                elif model_name == 'CombiGCN':
                    scores = get_combigcn_scores_aligned(user_id, combi_model, cbf_model)
                else:
                    scores = get_hybrid_scores_aligned(user_id, hybrid_model)

                scores = scores.copy()

                # remove train-seen items consistently for all models
                if len(seen_items) > 0:
                    scores[list(seen_items)] = -np.inf

                ranked_items = np.argsort(scores)[::-1]

                ndcg_list.append(ndcg_at_k(ranked_items, relevant_items, K))
                div_list.append(diversity_at_k(ranked_items, feature_matrix, K))

            ndcg_scores[model_name] = np.mean(ndcg_list) if ndcg_list else 0.0
            div_scores[model_name + '_div'] = np.mean(div_list) if div_list else 0.0

        row = {'alpha': alpha, 'K': K, **ndcg_scores, **div_scores}
        all_results.append(row)
        print(f"K={K} | NDCG: {ndcg_scores} | Div: {div_scores}")

    results_df = pd.DataFrame(all_results)
    results_df.to_csv(f'evaluation/RS2_alpha{alpha}_results.csv', index=False)
    print(f"\nRS2 evaluation results saved to evaluation/RS2_alpha{alpha}_results.csv")

    # Plot NDCG@K
    plt.figure(figsize=(8, 6))
    for model_name in ['CBF', 'CombiGCN', 'Hybrid']:
        plt.plot(results_df['K'], results_df[model_name], marker='o', label=model_name)
    plt.xlabel('Top-K')
    plt.ylabel('NDCG@K')
    plt.title(f'RS2 NDCG@K (alpha={alpha})')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'evaluation/NDCG_RS2_alpha{alpha}.png')
    plt.close()

    # Plot Diversity@K
    plt.figure(figsize=(8, 6))
    for model_name in ['CBF', 'CombiGCN', 'Hybrid']:
        plt.plot(results_df['K'], results_df[model_name + '_div'], marker='s', label=model_name)
    plt.xlabel('Top-K')
    plt.ylabel('Diversity@K')
    plt.title(f'RS2 Diversity@K (alpha={alpha})')
    plt.grid(True)
    plt.legend()
    plt.tight_layout()
    plt.savefig(f'evaluation/Diversity_RS2_alpha{alpha}.png')
    plt.close()

    print("RS2 plots saved to evaluation/ folder.")


# -----------------------------
# Run evaluation
# -----------------------------
if __name__ == "__main__":
    train_df = pd.read_pickle('processed/train_df.pkl')
    test_df = pd.read_pickle('processed/test_df.pkl')
    item_profiles = pd.read_pickle('processed/item_profiles.pkl')

    item2id = {item: i for i, item in enumerate(item_profiles['movieId'].values)}
    user_list = sorted(set(train_df['user'].unique()) & set(test_df['user'].unique()))

    evaluate_rs2(
        train_df=train_df,
        test_df=test_df,
        item_profiles=item_profiles,
        item2id=item2id,
        user_list=user_list
    )