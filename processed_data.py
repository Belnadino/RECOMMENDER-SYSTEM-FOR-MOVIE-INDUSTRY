import pandas as pd
import numpy as np
import ast
from sklearn.model_selection import train_test_split
import pickle

# ---------------------------
# Utility Functions
# ---------------------------
def extract_year(date_str):
    """Extract the year from a date string."""
    try:
        return int(date_str[:4])
    except:
        return None

def get_list(x):
    """Extract list of names from JSON-like string; return empty list if fails."""
    if isinstance(x, str):
        try:
            return [i['name'] for i in ast.literal_eval(x)]
        except:
            return []
    return []

def get_director(x):
    """Extract director's name from JSON-like string; return empty string if fails."""
    if isinstance(x, str):
        try:
            for i in ast.literal_eval(x):
                if i.get('job') == 'Director':
                    return i.get('name', '')
        except:
            return ""
    return ""

def create_token(row):
    """Combine all features into a single string token for NLP/recommendation."""
    kw = ' '.join(row['keywords_list'])
    cast = ' '.join([name.replace(" ", "") for name in row['cast_list']])
    director = row['director'].replace(" ", "")
    genres = ' '.join(row['genres_list'])
    overview = row['overview']
    year = str(row['year']) if pd.notnull(row['year']) else ''
    return f"{kw} {cast} {director} {genres} {overview} {year}".lower()

# ---------------------------
# Load raw datasets
# ---------------------------
movielens_path = "movielens/"
ratings = pd.read_csv(movielens_path + "ratings.csv")
movies_ml = pd.read_csv(movielens_path + "movies.csv") 
links = pd.read_csv(movielens_path + "links.csv")  

the_kaggle_path = "the_movie_dataset/"
metadata = pd.read_csv(the_kaggle_path + "metadata.csv", low_memory=False)
keywords = pd.read_csv(the_kaggle_path + "keywords.csv")
credits = pd.read_csv(the_kaggle_path + "credits.csv")

print("Datasets loaded.")

# ---------------------------
# Clean Kaggle Metadata
# ---------------------------
metadata_clean = metadata.drop_duplicates(subset=['id']).copy()
keywords_clean = keywords.drop_duplicates(subset=['id']).copy()
credits_clean = credits.drop_duplicates(subset=['id']).copy()

# Ensure numeric IDs
for df in [metadata_clean, keywords_clean, credits_clean]:
    df['id'] = pd.to_numeric(df['id'], errors='coerce')

# Extract release year **after metadata_clean exists**
metadata_clean['year'] = metadata_clean['release_date'].fillna('').apply(extract_year)

# Extract lists and director
metadata_clean['genres_list'] = metadata_clean['genres'].apply(get_list)
keywords_clean['keywords_list'] = keywords_clean['keywords'].apply(get_list)
credits_clean['cast_list'] = credits_clean['cast'].apply(lambda x: get_list(x)[:3])
credits_clean['director'] = credits_clean['crew'].apply(get_director)

# ---------------------------
# Merge to create item_profiles
# ---------------------------
links_unique = links.dropna(subset=['tmdbId']).drop_duplicates(subset=['tmdbId']).copy()
item_profiles = links_unique.merge(
    metadata_clean[['id', 'title', 'overview', 'genres_list', 'year']], 
    left_on='tmdbId', right_on='id', how='left'
)

item_profiles = item_profiles.merge(
    keywords_clean[['id', 'keywords_list']], on='id', how='left'
)
item_profiles = item_profiles.merge(
    credits_clean[['id', 'cast_list', 'director']], on='id', how='left'
)

# Fill missing values
for col in ['keywords_list', 'cast_list', 'genres_list']:
    item_profiles[col] = item_profiles[col].apply(lambda x: x if isinstance(x, list) else [])
item_profiles['director'] = item_profiles['director'].fillna('')
item_profiles['overview'] = item_profiles['overview'].fillna('')
item_profiles['year'] = item_profiles['year'].fillna('N/A')

# Create token for CBF
item_profiles['token'] = item_profiles.apply(create_token, axis=1)

print(f"Processed {len(item_profiles)} movies into item_profiles.")

# ---------------------------
# Filter Ratings for valid movies
# ---------------------------
valid_movie_ids = item_profiles['movieId'].unique()
ratings_filtered = ratings[ratings['movieId'].isin(valid_movie_ids)]

# Keep users with >=5 ratings
ratings_filtered = ratings_filtered.groupby('userId').filter(lambda x: len(x) >= 5)

# Train-test split
train_df, test_df = train_test_split(
    ratings_filtered,
    test_size=0.2,
    stratify=ratings_filtered['userId'],
    random_state=42
)

# Build mappings
user2id = {u: i for i, u in enumerate(ratings_filtered['userId'].unique())}
item2id = {m: i for i, m in enumerate(valid_movie_ids)}

# Map IDs in train/test
train_df['user'] = train_df['userId'].map(user2id)
train_df['item'] = train_df['movieId'].map(item2id)

test_df['user'] = test_df['userId'].map(user2id)
test_df['item'] = test_df['movieId'].map(item2id)

# ---------------------------
# Save processed data
# ---------------------------
with open('processed/item_profiles.pkl', 'wb') as f:
    pickle.dump(item_profiles, f)
with open('processed/train_df.pkl', 'wb') as f:
    pickle.dump(train_df, f)
with open('processed/test_df.pkl', 'wb') as f:
    pickle.dump(test_df, f)
with open('processed/user2id.pkl', 'wb') as f:
    pickle.dump(user2id, f)
with open('processed/item2id.pkl', 'wb') as f:
    pickle.dump(item2id, f)

print("Processed data saved in 'processed/' folder.")