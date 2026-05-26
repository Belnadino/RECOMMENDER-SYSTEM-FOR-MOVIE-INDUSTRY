from scipy.sparse import csr_matrix
from scipy.sparse.linalg import svds
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import pandas as pd
import numpy as np
import pickle
from collections import Counter
import torch
import os
import torch.nn as nn
import torch.nn.functional as F
from scipy.sparse import coo_matrix, diags

# ---------------------------
# Collaborative Filtering
# ---------------------------
class CFRecommenderSVD:
    def __init__(self, train_df, num_factors=15):
        self.train_df = train_df
        self.num_factors = num_factors
        self.build_svd()

    def build_svd(self):
        # Global mean
        self.mu = self.train_df['rating'].mean()

        # Compute user/item biases
        self.user_bias = self.train_df.groupby('user')['rating'].mean() - self.mu
        self.item_bias = self.train_df.groupby('item')['rating'].mean() - self.mu

        # Bias-corrected ratings
        df_bias = self.train_df.copy()
        df_bias['rating_bias'] = (
            df_bias['rating']
            - self.mu
            - df_bias['user'].map(self.user_bias)
            - df_bias['item'].map(self.item_bias)
        )

        # Pivot to create user-item matrix
        pivot = df_bias.pivot(index='user', columns='item', values='rating_bias')
        self.pivot_matrix = pivot
        self.pivot_sparse = csr_matrix(pivot.fillna(0).values)  # SVD requires dense input

        # Perform SVD
        U, sigma, Vt = svds(self.pivot_sparse, k=self.num_factors)
        sigma = np.diag(sigma)
        latent_preds = U @ sigma @ Vt

        # Align biases
        user_bias_vec = self.user_bias.reindex(pivot.index).fillna(0).values
        item_bias_vec = self.item_bias.reindex(pivot.columns).fillna(0).values
        all_user_pred_ratings = latent_preds + self.mu + user_bias_vec[:, None] + item_bias_vec[None, :]

        # --- Per-user normalization ---
        user_min = all_user_pred_ratings.min(axis=1)[:, None]
        user_max = all_user_pred_ratings.max(axis=1)[:, None]
        all_user_pred_ratings_norm = (all_user_pred_ratings - user_min) / (user_max - user_min + 1e-8)

        # Save predictions as DataFrame: rows=users, columns=items
        self.cf_preds_df = pd.DataFrame(
            all_user_pred_ratings_norm,
            index=pivot.index,
            columns=pivot.columns
        )

    def get_user_scores(self, user_internal_id):
        if user_internal_id not in self.cf_preds_df.index:
            return np.zeros(len(self.cf_preds_df.columns), dtype=float)
        return self.cf_preds_df.loc[user_internal_id].values


# ---------------------------
# Content-Based Filtering
# ---------------------------
class CBFRecommender:
    def __init__(self, item_profiles, train_df, item2id):
        self.item_profiles = item_profiles.reset_index(drop=True).copy()
        self.train_df = train_df
        self.item2id = item2id  # movieId -> internal index
        self.num_items = len(self.item_profiles)
        self.feature_matrix = None

        # Build user history in internal indices
        self.user_watched_history = self.train_df.groupby('user')['item'].apply(
            lambda x: set([self.item2id[i] for i in x if i in self.item2id])
        ).to_dict()

    def build_feature_matrix_tfidf(self, max_features=3000):
        tfidf = TfidfVectorizer(stop_words='english', max_features=max_features)
        token_matrix = tfidf.fit_transform(self.item_profiles['token'].fillna(''))
        self.feature_matrix = token_matrix
        print("TF-IDF feature matrix created.")

    def build_user_profile(self, user_internal_id):
        user_ratings = self.train_df[self.train_df['user'] == user_internal_id]
        if user_ratings.empty or self.feature_matrix is None:
            return np.zeros(self.feature_matrix.shape[1])
    
        # Map movie IDs to internal indices
        valid_items_mask = user_ratings['item'].isin(self.item2id)
        if not valid_items_mask.any():
            return np.zeros(self.feature_matrix.shape[1])
    
        valid_ratings = user_ratings[valid_items_mask]
        item_indices = [self.item2id[i] for i in valid_ratings['item'].values]
        weights = valid_ratings['rating'].values
    
        vectors = self.feature_matrix[item_indices]
    
        # Weighted sum of TF-IDF vectors
        weighted_profile = np.asarray(vectors.multiply(weights[:, None]).sum(axis=0)).ravel()
        profile_norm = weights.sum()
        if profile_norm == 0:
            return np.zeros(self.feature_matrix.shape[1])
        return weighted_profile / profile_norm

    def get_user_scores(self, user_internal_id):
        profile = self.build_user_profile(user_internal_id).reshape(1, -1)
        if profile.sum() == 0:
            return np.zeros(self.num_items)
        sims = cosine_similarity(profile, self.feature_matrix)[0]
        return sims

    def recommend(self, user_internal_id, top_k=10):
        sims = self.get_user_scores(user_internal_id)
        sim_scores = pd.Series(sims, index=range(self.num_items))

        # Remove already seen items
        seen = self.user_watched_history.get(user_internal_id, set())
        recommendations = sim_scores.drop(labels=list(seen), errors='ignore')
        top_indices = recommendations.sort_values(ascending=False).head(top_k).index.tolist()

        recs = self.item_profiles.iloc[top_indices][['movieId', 'title', 'genres_list']].copy()
        return recs
# ---------------------------
# Weighted Hybrid
# ---------------------------
class WeightedHybridRecommender:
    def __init__(self, cbf_model, cf_model, alpha=0.2):
        self.cbf_model = cbf_model
        self.cf_model = cf_model
        self.alpha = alpha
        self.num_items = cbf_model.num_items  # total items

    def get_hybrid_scores(self, user_id, remove_seen=True):
        # 1. Get CBF scores
        cbf_scores = self.cbf_model.get_user_scores(user_id)

        # 2. Align CF scores
        cf_scores = np.full(self.num_items, np.nan, dtype=np.float32)
        if user_id in self.cf_model.cf_preds_df.index:
            cf_row = self.cf_model.cf_preds_df.loc[user_id]
            for item_id, cbf_idx in self.cbf_model.item2id.items():
                if item_id in cf_row.index:
                    cf_scores[cbf_idx] = cf_row[item_id]

        # Fill missing CF with min score
        cf_scores = np.where(np.isnan(cf_scores), np.nanmin(cf_scores), cf_scores)

        # Normalize
        cbf_scores = (cbf_scores - cbf_scores.min()) / (cbf_scores.max() - cbf_scores.min() + 1e-8)
        cf_scores = (cf_scores - cf_scores.min()) / (cf_scores.max() - cf_scores.min() + 1e-8)

        hybrid_scores = (1 - self.alpha) * cbf_scores + self.alpha * cf_scores

        # 3. Remove seen items **only here**
        if remove_seen:
            seen = self.cbf_model.user_watched_history.get(user_id, set())
            hybrid_scores[list(seen)] = -np.inf  # mark seen items as lowest

        return hybrid_scores

class CombiGCNRecommender:
    def __init__(
        self,
        train_df,
        num_factors=64,
        num_layers=2,
        lr=0.01,
        epochs=50,
        device='cuda' if torch.cuda.is_available() else 'cpu',
        model_path="processed/combigcn_model.pth"
    ):
        self.train_df = train_df
        self.num_factors = num_factors
        self.num_layers = num_layers
        self.lr = lr
        self.epochs = epochs
        self.device = device
        self.model_path = model_path

        self.users = sorted(train_df['user'].unique())
        self.items = sorted(train_df['item'].unique())
        self.num_users = len(self.users)
        self.num_items = len(self.items)

        self.user2idx = {u: i for i, u in enumerate(self.users)}
        self.item2idx = {it: i for i, it in enumerate(self.items)}
        self.idx2user = {i: u for u, i in self.user2idx.items()}
        self.idx2item = {i: it for it, i in self.item2idx.items()}

        self.user_pos_dict = self._build_user_pos_dict()

        self.adj_ui = self.build_ui_graph()
        self.adj_uu = self.build_uu_graph()

        self.user_emb = nn.Embedding(self.num_users, self.num_factors).to(self.device)
        self.item_emb = nn.Embedding(self.num_items, self.num_factors).to(self.device)
        nn.init.xavier_uniform_(self.user_emb.weight)
        nn.init.xavier_uniform_(self.item_emb.weight)

        self.user_emb_final = None
        self.item_emb_final = None

        if os.path.exists(self.model_path):
            loaded = self.load_model(self.model_path)
            if loaded:
                print(f"Loaded CombiGCN model from {self.model_path}")
            else:
                print("Saved model could not be loaded. Training new CombiGCN model...")
                self.train_model()
                self.save_model(self.model_path)
        else:
            print("Training new CombiGCN model...")
            self.train_model()
            self.save_model(self.model_path)

    def _build_user_pos_dict(self):
        user_pos = {}
        grouped = self.train_df.groupby('user')['item'].apply(list).to_dict()
        for raw_user, raw_items in grouped.items():
            uidx = self.user2idx[raw_user]
            user_pos[uidx] = set(self.item2idx[it] for it in raw_items if it in self.item2idx)
        return user_pos

    def build_ui_graph(self):
        user_idx = self.train_df['user'].map(self.user2idx).to_numpy()
        item_idx = self.train_df['item'].map(self.item2idx).to_numpy()

        row = np.concatenate([user_idx, item_idx + self.num_users])
        col = np.concatenate([item_idx + self.num_users, user_idx])
        data = np.ones(len(row), dtype=np.float32)

        adj = coo_matrix(
            (data, (row, col)),
            shape=(self.num_users + self.num_items, self.num_users + self.num_items)
        )

        deg = np.array(adj.sum(axis=1)).flatten()
        deg_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
        deg_inv_sqrt[deg == 0] = 0.0
        D_inv_sqrt = diags(deg_inv_sqrt)

        norm_adj = D_inv_sqrt @ adj @ D_inv_sqrt
        return torch.tensor(norm_adj.toarray(), dtype=torch.float32, device=self.device)

    def build_uu_graph(self):
        raw_user_items = self.train_df.groupby('user')['item'].apply(set).to_dict()
        users_list = self.users

        row, col, data = [], [], []

        for i, u1 in enumerate(users_list):
            items1 = raw_user_items.get(u1, set())
            for j in range(i + 1, len(users_list)):
                u2 = users_list[j]
                items2 = raw_user_items.get(u2, set())

                union = len(items1 | items2)
                if union == 0:
                    continue

                sim = len(items1 & items2) / union
                if sim > 0:
                    row.extend([i, j])
                    col.extend([j, i])
                    data.extend([sim, sim])

        if len(data) == 0:
            adj = coo_matrix((self.num_users, self.num_users), dtype=np.float32)
        else:
            adj = coo_matrix((data, (row, col)), shape=(self.num_users, self.num_users), dtype=np.float32)

        deg = np.array(adj.sum(axis=1)).flatten()
        deg_inv_sqrt = np.power(deg, -0.5, where=deg > 0)
        deg_inv_sqrt[deg == 0] = 0.0
        D_inv_sqrt = diags(deg_inv_sqrt)

        norm_adj = D_inv_sqrt @ adj @ D_inv_sqrt
        return torch.tensor(norm_adj.toarray(), dtype=torch.float32, device=self.device)

    def propagate_embeddings(self):
        user_emb_0 = self.user_emb.weight
        item_emb_0 = self.item_emb.weight

        user_emb = user_emb_0
        item_emb = item_emb_0

        user_emb_list = [user_emb_0]
        item_emb_list = [item_emb_0]

        for _ in range(self.num_layers):
            joint_emb = torch.cat([user_emb, item_emb], dim=0)

            u_from_ui = torch.matmul(self.adj_ui[:self.num_users, :], joint_emb)
            u_from_uu = torch.matmul(self.adj_uu, user_emb)
            new_user_emb = 0.5 * (u_from_ui + u_from_uu)

            joint_emb_for_items = torch.cat([user_emb, item_emb], dim=0)
            new_item_emb = torch.matmul(self.adj_ui[self.num_users:, :], joint_emb_for_items)

            user_emb = new_user_emb
            item_emb = new_item_emb

            user_emb_list.append(user_emb)
            item_emb_list.append(item_emb)

        self.user_emb_final = torch.stack(user_emb_list, dim=0).mean(dim=0)
        self.item_emb_final = torch.stack(item_emb_list, dim=0).mean(dim=0)

    def bpr_loss(self, user_idx, pos_idx, neg_idx):
        u = self.user_emb_final[user_idx]
        i = self.item_emb_final[pos_idx]
        j = self.item_emb_final[neg_idx]

        pos_scores = torch.sum(u * i, dim=1)
        neg_scores = torch.sum(u * j, dim=1)

        loss = -torch.mean(torch.log(torch.sigmoid(pos_scores - neg_scores) + 1e-8))
        return loss

    def sample_triplets(self, batch_size=2048):
        valid_users = [u for u, pos in self.user_pos_dict.items() if len(pos) > 0 and len(pos) < self.num_items]
        sampled_users = np.random.choice(valid_users, size=batch_size, replace=True)

        pos_items = []
        neg_items = []

        for u in sampled_users:
            pos = np.random.choice(list(self.user_pos_dict[u]))

            neg = np.random.randint(0, self.num_items)
            while neg in self.user_pos_dict[u]:
                neg = np.random.randint(0, self.num_items)

            pos_items.append(pos)
            neg_items.append(neg)

        return (
            torch.tensor(sampled_users, dtype=torch.long, device=self.device),
            torch.tensor(pos_items, dtype=torch.long, device=self.device),
            torch.tensor(neg_items, dtype=torch.long, device=self.device),
        )

    def train_model(self):
        optimizer = torch.optim.Adam(
            list(self.user_emb.parameters()) + list(self.item_emb.parameters()),
            lr=self.lr
        )

        for epoch in range(self.epochs):
            self.propagate_embeddings()
            users, pos_items, neg_items = self.sample_triplets(batch_size=2048)

            loss = self.bpr_loss(users, pos_items, neg_items)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            if (epoch + 1) % 5 == 0:
                print(f"Epoch {epoch + 1}/{self.epochs} - BPR Loss: {loss.item():.4f}")

        self.propagate_embeddings()
        self.user_emb_final = self.user_emb_final.detach()
        self.item_emb_final = self.item_emb_final.detach()

    def get_user_scores(self, user_id):
        idx = self.user2idx.get(user_id)
        if idx is None:
            return np.zeros(self.num_items, dtype=np.float32)

        user_vec = self.user_emb_final[idx]
        scores = torch.matmul(self.item_emb_final, user_vec).detach().cpu().numpy()

        min_score = scores.min()
        max_score = scores.max()
        if max_score - min_score < 1e-8:
            return np.zeros_like(scores, dtype=np.float32)

        scores = (scores - min_score) / (max_score - min_score)
        return scores.astype(np.float32)

    def save_model(self, path=None):
        path = path or self.model_path
        torch.save({
            'user_emb': self.user_emb.weight.data.cpu(),
            'item_emb': self.item_emb.weight.data.cpu(),
            'user_emb_final': self.user_emb_final.cpu(),
            'item_emb_final': self.item_emb_final.cpu(),
            'user2idx': self.user2idx,
            'item2idx': self.item2idx,
            'users': self.users,
            'items': self.items
        }, path)
        print(f"CombiGCN model saved to {path}.")

    def load_model(self, path=None):
        path = path or self.model_path
        if not os.path.exists(path):
            return False

        checkpoint = torch.load(path, map_location=self.device)

        self.user2idx = checkpoint['user2idx']
        self.item2idx = checkpoint['item2idx']
        self.users = checkpoint.get('users', self.users)
        self.items = checkpoint.get('items', self.items)

        if checkpoint['user_emb'].shape != self.user_emb.weight.shape:
            return False
        if checkpoint['item_emb'].shape != self.item_emb.weight.shape:
            return False

        self.user_emb.weight.data = checkpoint['user_emb'].to(self.device)
        self.item_emb.weight.data = checkpoint['item_emb'].to(self.device)
        self.user_emb_final = checkpoint['user_emb_final'].to(self.device)
        self.item_emb_final = checkpoint['item_emb_final'].to(self.device)
        return True

# ===========================
# RS2 Hybrid (CBF + CombiGCN)
# ===========================
class WeightedHybridCombiGCN:
    def __init__(self, cbf_model, combi_model, alpha=0.2):
        self.cbf_model = cbf_model
        self.combi_model = combi_model
        self.alpha = alpha
        self.num_items = cbf_model.num_items

    def get_hybrid_scores(self, user_id, remove_seen=True):
        # 1. Get CBF scores
        cbf_scores = self.cbf_model.get_user_scores(user_id)

        # 2. Align CombiGCN scores
        combi_scores_aligned = np.full(self.num_items, np.nan, dtype=np.float32)
        if user_id in self.combi_model.user2idx:
            combi_raw = self.combi_model.get_user_scores(user_id)
            for item_id, cbf_idx in self.cbf_model.item2id.items():
                if item_id in self.combi_model.item2idx:
                    combi_idx = self.combi_model.item2idx[item_id]
                    combi_scores_aligned[cbf_idx] = combi_raw[combi_idx]

        # Fill missing with min
        if np.isnan(combi_scores_aligned).all():
            combi_scores_aligned = np.zeros(self.num_items, dtype=np.float32)
        else:
            min_val = np.nanmin(combi_scores_aligned)
            combi_scores_aligned = np.where(np.isnan(combi_scores_aligned), min_val, combi_scores_aligned)

        # Normalize
        cbf_scores = (cbf_scores - cbf_scores.min()) / (cbf_scores.max() - cbf_scores.min() + 1e-8)
        combi_scores_aligned = (combi_scores_aligned - combi_scores_aligned.min()) / (
            combi_scores_aligned.max() - combi_scores_aligned.min() + 1e-8
        )

        hybrid_scores = (1 - self.alpha) * cbf_scores + self.alpha * combi_scores_aligned

        # 3. Remove seen items **only at recommendation time**
        if remove_seen:
            uidx = self.combi_model.user2idx.get(user_id)
            if uidx is not None:
                seen = self.combi_model.user_pos_dict.get(uidx, set())
                hybrid_scores[list(seen)] = -np.inf

        return hybrid_scores