import pandas as pd
import pickle

# ---------------------------
# Load processed files
# ---------------------------
user2id = pickle.load(open("processed/user2id.pkl", "rb"))
top5_recommendations = pickle.load(open("processed/top5_recommendations_RS1.pkl", "rb"))
movie_lookup = pd.read_pickle("processed/movie_lookup_RS1.pkl")
relevance_dict = pickle.load(open("processed/relevance_dict_RS1.pkl", "rb"))
reason_dict = pickle.load(open("processed/reason_dict_RS1.pkl", "rb"))

# ---------------------------
# Recommendation function
# ---------------------------
def recommend_movies_fast(user_raw_id):
    if user_raw_id not in user2id:
        print(f"User ID {user_raw_id} not found in trained data.")
        return

    uid = user2id[user_raw_id]

    if uid not in top5_recommendations:
        print(f"No recommendations found for user {user_raw_id}.")
        return

    top_raw_ids = top5_recommendations[uid]
    recs = movie_lookup[movie_lookup["movieId"].isin(top_raw_ids)].copy()
    recs["rank"] = recs["movieId"].map({mid: idx for idx, mid in enumerate(top_raw_ids)})
    recs = recs.sort_values("rank")

    print("\nHere are the top 5 movie recommendations you may like:\n")

    for rank, (_, row) in enumerate(recs.iterrows(), start=1):
        movie_id = row['movieId']

        # --- Safe year conversion ---
        try:
            year_display = int(row['year'])
        except (ValueError, TypeError):
            year_display = 'N/A'

        movie_name = f"🎬 {row['title']} ({year_display})"
        actors = ', '.join(row['cast_list'][:3]) if 'cast_list' in row and row['cast_list'] else "N/A"
        genres = ', '.join(row['genres_list']) if 'genres_list' in row else "N/A"

        relevance = relevance_dict.get(uid, {}).get(movie_id, 0)
        reason = reason_dict.get(uid, {}).get(
            movie_id, f"Matches your preferences by Relevance of {relevance:.1f}%"
        )

        print(f"{rank}.{movie_name:<30} 🎭 Actor: {actors}")
        print(f"Genres: {genres:<30}  💡 Reason: {reason}\n")

# ---------------------------
# CLI loop
# ---------------------------
if __name__ == "__main__":
    while True:
        user_input = input("\nEnter User ID (or 'exit' to quit): ")
        if user_input.lower() == "exit":
            break
        try:
            user_id = int(user_input)
            recommend_movies_fast(user_id)
        except ValueError:
            print("Please enter a valid integer User ID.")