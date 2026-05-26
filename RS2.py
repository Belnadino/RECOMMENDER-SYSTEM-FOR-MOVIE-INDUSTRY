import pandas as pd
import pickle

# ---------------------------
# Load processed files
# ---------------------------
user2id = pickle.load(open("processed/user2id.pkl", "rb"))
top5_recommendations = pickle.load(open("processed/top5_recommendations_RS2.pkl", "rb"))
movie_lookup = pd.read_pickle("processed/movie_lookup_RS2.pkl")
relevance_dict = pickle.load(open("processed/relevance_dict_RS2.pkl", "rb"))
reason_dict = pickle.load(open("processed/reason_dict_RS2.pkl", "rb"))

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

    # Get top raw IDs
    top_raw_ids = top5_recommendations[uid]

    # Build a list of valid movies (skip missing)
    valid_movies = []
    for mid in top_raw_ids:
        movie_row = movie_lookup[movie_lookup["movieId"] == mid]
        if movie_row.empty:
            continue
        movie_row = movie_row.iloc[0]
        title = movie_row['title']
        if pd.notnull(title) and title.strip():
            valid_movies.append(movie_row)

    if not valid_movies:
        print("No valid movies to recommend for this user.")
        return

    print("\nHere are the top RS2 movie recommendations you may like:\n")

    for rank, row in enumerate(valid_movies, start=1):
        movie_id = row['movieId']

        # Safe title
        movie_title = row['title'] if pd.notnull(row['title']) and row['title'].strip() else "Unknown Movie"

        # Safe year
        try:
            year_display = int(row['year'])
        except (ValueError, TypeError):
            year_display = "N/A"

        movie_name = f"🎬 {movie_title} ({year_display})"

        # Safe actors/genres
        actors = ', '.join(row['cast_list'][:3]) if 'cast_list' in row and row['cast_list'] else "N/A"
        genres = ', '.join(row['genres_list']) if 'genres_list' in row and row['genres_list'] else "N/A"

        # Relevance & reason
        relevance = relevance_dict.get(uid, {}).get(movie_id, 0)
        reason = reason_dict.get(uid, {}).get(
            movie_id, f"Matches your preferences by Relevance of {relevance:.1f}%"
        )

        print(f"{rank}.{movie_name:<40} 🎭 Actor: {actors}")
        print(f"Genres: {genres:<40}  💡 Reason: {reason}\n")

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