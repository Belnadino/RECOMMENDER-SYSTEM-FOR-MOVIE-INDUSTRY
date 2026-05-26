import pandas as pd
import pickle
from collections import Counter
from models import CBFRecommender, CombiGCNRecommender, WeightedHybridCombiGCN

# ---------------------------
# Load processed data
# ---------------------------
item_profiles = pd.read_pickle('processed/item_profiles.pkl')
if 'year' not in item_profiles.columns:
    item_profiles['year'] = 'N/A'
else:
    item_profiles['year'] = item_profiles['year'].fillna('N/A')

train_df = pd.read_pickle('processed/train_df.pkl')
user2id = pickle.load(open('processed/user2id.pkl', 'rb'))
item2id = pickle.load(open('processed/item2id.pkl', 'rb'))

print("Processed data loaded.")

# ---------------------------
# Train CombiGCN
# ---------------------------
print("Training CombiGCN model...")
gnn = CombiGCNRecommender(
    train_df,
    num_factors=64,
    num_layers=2,
    lr=0.01,
    epochs=50,
    model_path="processed/combigcn_model.pth"
)

# ---------------------------
# Train CBF model
# ---------------------------
print("Training CBF model...")
cbf = CBFRecommender(item_profiles, train_df, item2id)
cbf.build_feature_matrix_tfidf(max_features=3000)

# ---------------------------
# Build hybrid RS2 model (CombiGCN + CBF)
# ---------------------------
alpha = 0.2  # CBF contribution
hybrid = WeightedHybridCombiGCN(cbf, gnn, alpha=alpha)
print(f"RS2 hybrid model built with alpha={alpha} (CBF weight).")

# ---------------------------
# Precompute top 5 recommendations per user
# ---------------------------
print("Precomputing top 5 recommendations for all users...")

train_user_history = train_df.groupby("user")["item"].apply(set).to_dict()
top5_dict = {}
relevance_dict = {}
reason_dict = {}

user_ids = list(gnn.user2idx.keys())

# Optional: user keywords for explanations
user_keywords = {}
for uid in user_ids:
    rated_items = train_df[train_df['user'] == uid]['item'].values
    words = []
    for idx in rated_items:
        words.extend(cbf.item_profiles.iloc[idx]['token'].split())
    word_counts = Counter(words)
    top_words = [w for w, c in word_counts.most_common(5)]
    user_keywords[uid] = top_words

# Compute per-user top5 recommendations safely
for uid in user_ids:
    scores = hybrid.get_hybrid_scores(uid)  # length = num_items
    scores_series = pd.Series(scores)

    # Remove already seen items
    seen = train_user_history.get(uid, set())
    scores_series = scores_series.drop(labels=list(seen), errors="ignore")

    # Take top 10 first to allow some diversity
    top_candidates = scores_series.nlargest(10).index.tolist()

    # Map indices to movieId safely
    top_raw_ids = []
    relevance_dict[uid] = {}
    reason_dict[uid] = {}
    user_max = scores_series.max() if not scores_series.empty else 1

    for idx in top_candidates[:5]:  # select first 5
        if idx >= len(item_profiles):
            continue
        movie_id = item_profiles.iloc[idx]['movieId']
        top_raw_ids.append(movie_id)
        relevance = round((scores[idx] / user_max) * 100, 1)
        relevance_dict[uid][movie_id] = relevance
        reason_dict[uid][movie_id] = f"Matches your preferences by Relevance of {relevance}%"

    # Ensure exactly 5 recommendations
    while len(top_raw_ids) < 5:
        top_raw_ids.append(None)

    top5_dict[uid] = top_raw_ids

# ---------------------------
# Save recommendations, relevance, and reasons
# ---------------------------
with open("processed/top5_recommendations_RS2.pkl", "wb") as f:
    pickle.dump(top5_dict, f)
with open("processed/relevance_dict_RS2.pkl", "wb") as f:
    pickle.dump(relevance_dict, f)
with open("processed/reason_dict_RS2.pkl", "wb") as f:
    pickle.dump(reason_dict, f)

print("Top 5 RS2 recommendations with relevance and reasons saved.")

# ---------------------------
# Movie lookup for display
# ---------------------------
movie_lookup = item_profiles[["movieId", "title", "genres_list", "cast_list", "year"]].copy()
movie_lookup.to_pickle("processed/movie_lookup_RS2.pkl")

# ---------------------------
# Save user history
# ---------------------------
with open("processed/train_user_history_RS2.pkl", "wb") as f:
    pickle.dump(train_user_history, f)

print("Saved RS2 user watch history.")
print("RS2 training finished successfully.")