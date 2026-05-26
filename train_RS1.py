
import pandas as pd
import pickle
from models import CFRecommenderSVD, CBFRecommender, WeightedHybridRecommender
from collections import Counter

# ---------------------------
# Load processed data
# ---------------------------
item_profiles = pd.read_pickle('processed/item_profiles.pkl')

# Ensure 'year' exists, fill missing with 'N/A'
if 'year' not in item_profiles.columns:
    item_profiles['year'] = 'N/A'
else:
    item_profiles['year'] = item_profiles['year'].fillna('N/A')

train_df = pd.read_pickle('processed/train_df.pkl')
user2id = pickle.load(open('processed/user2id.pkl', 'rb'))
item2id = pickle.load(open('processed/item2id.pkl', 'rb'))

print("Processed data loaded.")

# ---------------------------
# Train models
# ---------------------------
print("Training CF model...")
cf = CFRecommenderSVD(train_df, num_factors=15)

print("Training CBF model...")
cbf = CBFRecommender(item_profiles, train_df, item2id)
cbf.build_feature_matrix_tfidf(max_features=3000)

print("Building hybrid model...")
hybrid = WeightedHybridRecommender(cbf, cf, alpha=0.2)

# ---------------------------
# Precompute top 5 recommendations per user
# ---------------------------
print("Precomputing top 5 recommendations for all users...")

train_user_history = train_df.groupby("user")["item"].apply(set).to_dict()
top5_dict = {}
relevance_dict = {}
reason_dict = {}

user_ids = list(cf.cf_preds_df.index)
id2movie = {v: k for k, v in item2id.items()}

# Optional: build user keywords (not displayed)
user_keywords = {}
for uid in user_ids:
    rated_items = train_df[train_df['user'] == uid]['item'].values
    words = []
    for idx in rated_items:
        words.extend(cbf.item_profiles.iloc[idx]['token'].split())
    word_counts = Counter(words)
    top_words = [w for w, c in word_counts.most_common(5)]
    user_keywords[uid] = top_words

# Compute top5, relevance, and reason
for uid in user_ids:
    scores = hybrid.get_hybrid_scores(uid)
    scores_series = pd.Series(scores)

    # remove seen items
    seen = train_user_history.get(uid, set())
    scores_series = scores_series.drop(labels=list(seen), errors="ignore")

    # top 5 internal IDs
    top_items = scores_series.nlargest(5).index.tolist()

    # map to raw movieIds
    top_raw_ids = [id2movie[i] for i in top_items if i in id2movie]
    top5_dict[uid] = top_raw_ids

    # relevance normalized per user
    user_max = scores_series.max() if not scores_series.empty else 1
    relevance_dict[uid] = {id2movie[i]: round((scores[i] / user_max) * 100, 1) for i in top_items}

    # reason simplified
    reason_dict[uid] = {id2movie[i]: f"Matches your preferences by Relevance of {relevance_dict[uid][id2movie[i]]}%"
                        for i in top_items}

# ---------------------------
# Save recommendations, relevance, and reasons
# ---------------------------
with open("processed/top5_recommendations_RS1.pkl", "wb") as f:
    pickle.dump(top5_dict, f)
with open("processed/relevance_dict_RS1.pkl", "wb") as f:
    pickle.dump(relevance_dict, f)
with open("processed/reason_dict_RS1.pkl", "wb") as f:
    pickle.dump(reason_dict, f)

print("Top 5 recommendations with relevance and reasons saved.")

# ---------------------------
# Movie lookup for display
# ---------------------------
movie_lookup = item_profiles[["movieId", "title", "genres_list", "cast_list", "year"]].copy()
movie_lookup.to_pickle("processed/movie_lookup_RS1.pkl")

# ---------------------------
# Save user history
# ---------------------------
with open("processed/train_user_history_RS1.pkl", "wb") as f:
    pickle.dump(train_user_history, f)

print("Saved user watch history.")
print("Training finished successfully.")