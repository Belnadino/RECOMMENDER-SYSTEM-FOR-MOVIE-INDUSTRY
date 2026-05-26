# alphafind.py
import pickle
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from tqdm import tqdm

# =============================
# Load processed data
# =============================
with open('processed/item_profiles.pkl', 'rb') as f:
    item_profiles = pickle.load(f)
with open('processed/train_df.pkl', 'rb') as f:
    train_df = pickle.load(f)
with open('processed/test_df.pkl', 'rb') as f:
    test_df = pickle.load(f)
with open('processed/item2id.pkl', 'rb') as f:
    item2id = pickle.load(f)

# =============================
# Import your recommender classes
# Make sure these are in the same folder or installed as module
# =============================
from models import CBFRecommender, CFRecommenderSVD, WeightedHybridRecommender
# For RS2: from recommenders import CombiGCNRecommender, WeightedHybridCombiGCN

# =============================
# Create Models (RS1: CBF + SVD)
# =============================
cbf_model = CBFRecommender(item_profiles, train_df, item2id)
cbf_model.build_feature_matrix_tfidf(max_features=3000)

cf_model = CFRecommenderSVD(train_df, num_factors=15)
hybrid_model = WeightedHybridRecommender(cbf_model, cf_model, alpha=0.2)

# =============================
# Evaluation Metrics
# =============================
def ndcg_at_k(r, k):
    r = np.asarray(r)[:k]
    if r.sum() == 0:
        return 0.0
    gains = 2 ** r - 1
    discounts = np.log2(np.arange(2, r.size + 2))
    dcg = (gains / discounts).sum()
    ideal = np.sort(r)[::-1]
    idcg = (2 ** ideal - 1 / np.log2(np.arange(2, ideal.size + 2))).sum()
    return dcg / idcg if idcg > 0 else 0.0

def diversity_at_k(recs, item_profiles):
    genres_list = item_profiles['genres_list'].tolist()
    rec_genres = [genres_list[i] for i in recs]
    pair_count = 0
    dist = 0
    for i in range(len(rec_genres)):
        for j in range(i+1, len(rec_genres)):
            g1 = set(rec_genres[i])
            g2 = set(rec_genres[j])
            pair_count +=1
            dist += 1 - len(g1 & g2) / len(g1 | g2) if g1 | g2 else 0
    return dist / pair_count if pair_count > 0 else 0.0

# =============================
# Alpha & K grid
# =============================
alpha_values = [0.1 * i for i in range(1, 10)]
K_values = [5,10,20,30,50,100,120]

results = []

# =============================
# Loop over users, alpha, K
# =============================
users = test_df['user'].unique().tolist()

for alpha in tqdm(alpha_values, desc="Alpha Loop"):
    hybrid_model.alpha = alpha
    for K in K_values:
        ndcgs = []
        divs = []
        for user in users:
            scores = hybrid_model.get_hybrid_scores(user)
            top_k_items = np.argsort(scores)[::-1][:K]

            # Get ratings for these items
            user_test_items = test_df[test_df['user']==user]
            r = np.array([user_test_items[user_test_items['item']==i]['rating'].values[0] 
                          if i in user_test_items['item'].values else 0 
                          for i in top_k_items])
            ndcgs.append(ndcg_at_k(r, K))
            divs.append(diversity_at_k(top_k_items, item_profiles))

        results.append({
            'alpha': alpha,
            'K': K,
            'ndcg': np.mean(ndcgs),
            'diversity': np.mean(divs)
        })

# =============================
# Save results
# =============================
results_df = pd.DataFrame(results)
results_df.to_csv('evaluation/alpha_ndcg_diversity.csv', index=False)
print("Results saved to 'evaluation/alpha_ndcg_diversity.csv'")

# =============================
# Plot Example for K=5
# =============================
plt.figure(figsize=(8,6))
for K in K_values:
    subset = results_df[results_df['K']==K]
    plt.plot(subset['alpha'], subset['ndcg'], marker='o', label=f'NDCG@{K}')
    plt.plot(subset['alpha'], subset['diversity'], marker='s', label=f'Diversity@{K}')

plt.xlabel('Alpha (weight on CF)')
plt.ylabel('Metric Value')
plt.title('Hybrid RS: NDCG and Diversity vs Alpha for different K')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig('evaluation/alpha_ndcg_diversity_plot.png', dpi=300)
plt.show()