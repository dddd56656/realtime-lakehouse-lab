"""TF-IDF cosine similarity, multi-way recall, and NumPy L2 Logistic Regression ranker.

Uses a reproducible synthetic user/job dataset with strict user-level train/test
splitting and train-only popularity/standardization statistics to prevent data leakage.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass
import math
import random
import re
from typing import Sequence

import numpy as np

TOKEN_PATTERN = re.compile(r"[a-z0-9_+#.-]+|[\u4e00-\u9fff]+")
CITIES = ("北京", "上海", "深圳", "杭州", "武汉", "成都")
SENIORITY_LEVELS = ("junior", "mid", "senior")

DOMAIN_SPECS: dict[str, dict[str, list[str]]] = {
    "data_eng": {
        "titles": ["数据仓库工程师", "实时数仓开发", "大数据平台工程师", "ETL开发工程师"],
        "skills": ["hive", "spark", "flink", "kafka", "clickhouse", "sql", "etl", "scd2", "datax", "数仓", "拉链表"],
    },
    "backend": {
        "titles": ["后端开发工程师", "微服务开发", "Java/Go平台开发", "API架构工程师"],
        "skills": ["java", "spring", "go", "redis", "mysql", "grpc", "rocketmq", "docker", "微服务", "并发"],
    },
    "ai_llm": {
        "titles": ["LLM应用工程师", "RAG智能体开发", "机器学习工程师", "NLP算法工程师"],
        "skills": ["python", "pytorch", "rag", "llm", "agent", "tfidf", "embedding", "qlora", "微调", "推荐"],
    },
    "frontend": {
        "titles": ["前端开发工程师", "React全栈开发", "多端应用开发", "可视化前端"],
        "skills": ["react", "typescript", "vue", "vite", "flutter", "zustand", "echarts", "css", "前端", "多端"],
    },
    "devops": {
        "titles": ["云原生运维工程师", "SRE稳定性工程师", "DevOps平台开发", "容器平台工程师"],
        "skills": ["kubernetes", "helm", "jenkins", "harbor", "linux", "prometheus", "terraform", "nginx", "容器", "运维"],
    },
    "robotics": {
        "titles": ["ROS2机器人工程师", "导航规划开发", "嵌入式视觉开发", "自主巡检系统"],
        "skills": ["ros2", "nav2", "slam", "tf2", "gazebo", "opencv", "cpp", "urdf", "机器人", "激光雷达"],
    },
}


@dataclass(frozen=True)
class JobItem:
    job_id: str
    title: str
    domain: str
    city: str
    seniority: str
    tags: tuple[str, ...]
    text: str


@dataclass(frozen=True)
class UserProfile:
    user_id: str
    preferred_domains: tuple[str, ...]
    city: str
    seniority: str
    skills: tuple[str, ...]
    query_text: str


@dataclass(frozen=True)
class Interaction:
    user_id: str
    job_id: str
    label: int


def tokenize_text(text: str) -> list[str]:
    """Tokenize mixed English/alphanumeric terms and Chinese segments (with bigrams)."""
    tokens: list[str] = []
    for match in TOKEN_PATTERN.findall(text.lower()):
        if re.fullmatch(r"[\u4e00-\u9fff]+", match):
            if len(match) <= 2:
                tokens.append(match)
            else:
                tokens.extend(match[i : i + 2] for i in range(len(match) - 1))
        else:
            tokens.append(match)
    return tokens


class TfidfVectorizerLite:
    """Minimal NumPy TF-IDF vectorizer with smooth IDF and L2 row normalization."""

    def __init__(self) -> None:
        self.vocab_: dict[str, int] = {}
        self.idf_: np.ndarray = np.empty(0, dtype=np.float64)

    def fit(self, corpus: Sequence[str]) -> "TfidfVectorizerLite":
        n_docs = len(corpus)
        if n_docs == 0:
            raise ValueError("Cannot fit TF-IDF vectorizer on an empty corpus")
        df: Counter[str] = Counter()
        for doc in corpus:
            for term in set(tokenize_text(doc)):
                df[term] += 1
        sorted_terms = sorted(df.keys())
        self.vocab_ = {term: idx for idx, term in enumerate(sorted_terms)}
        self.idf_ = np.array(
            [math.log((1.0 + n_docs) / (1.0 + df[term])) + 1.0 for term in sorted_terms],
            dtype=np.float64,
        )
        return self

    def transform(self, documents: Sequence[str]) -> np.ndarray:
        if not self.vocab_:
            raise ValueError("Vectorizer must be fitted before transform")
        mat = np.zeros((len(documents), len(self.vocab_)), dtype=np.float64)
        for row_idx, doc in enumerate(documents):
            counts = Counter(tokenize_text(doc))
            if not counts:
                continue
            for term, cnt in counts.items():
                col_idx = self.vocab_.get(term)
                if col_idx is not None:
                    mat[row_idx, col_idx] = (1.0 + math.log(cnt)) * self.idf_[col_idx]
            norm = float(np.linalg.norm(mat[row_idx]))
            if norm > 0.0:
                mat[row_idx] /= norm
        return mat

    def fit_transform(self, corpus: Sequence[str]) -> np.ndarray:
        return self.fit(corpus).transform(corpus)


def cosine_similarity_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Compute pairwise cosine similarity between row-L2-normalized matrices."""
    a_norm = np.linalg.norm(a, axis=1, keepdims=True)
    b_norm = np.linalg.norm(b, axis=1, keepdims=True)
    a_safe = np.divide(a, a_norm, out=np.zeros_like(a, dtype=np.float64), where=a_norm > 0.0)
    b_safe = np.divide(b, b_norm, out=np.zeros_like(b, dtype=np.float64), where=b_norm > 0.0)
    return a_safe @ b_safe.T


def _sigmoid(z: np.ndarray) -> np.ndarray:
    clipped = np.clip(z, -35.0, 35.0)
    return 1.0 / (1.0 + np.exp(-clipped))


class LogisticRegressionL2:
    """Binary Logistic Regression trained by L2-regularized full-batch gradient descent."""

    def __init__(
        self,
        learning_rate: float = 0.25,
        l2_reg: float = 0.5,
        epochs: int = 350,
    ) -> None:
        self.learning_rate = learning_rate
        self.l2_reg = l2_reg
        self.epochs = epochs
        self.weights_: np.ndarray = np.empty(0, dtype=np.float64)
        self.bias_: float = 0.0
        self.feature_mean_: np.ndarray = np.empty(0, dtype=np.float64)
        self.feature_std_: np.ndarray = np.empty(0, dtype=np.float64)
        self.loss_history: list[float] = []

    def _standardize_fit(self, x: np.ndarray) -> np.ndarray:
        self.feature_mean_ = np.mean(x, axis=0)
        std = np.std(x, axis=0)
        self.feature_std_ = np.where(std > 1e-8, std, 1.0)
        return (x - self.feature_mean_) / self.feature_std_

    def _standardize_apply(self, x: np.ndarray) -> np.ndarray:
        return (x - self.feature_mean_) / self.feature_std_

    def fit(self, x: np.ndarray, y: np.ndarray) -> "LogisticRegressionL2":
        x_arr = np.asarray(x, dtype=np.float64)
        y_arr = np.asarray(y, dtype=np.float64)
        if x_arr.ndim != 2 or len(x_arr) != len(y_arr):
            raise ValueError("Invalid feature matrix or label vector shape")

        x_std = self._standardize_fit(x_arr)
        n_samples, n_features = x_std.shape
        self.weights_ = np.zeros(n_features, dtype=np.float64)
        self.bias_ = 0.0
        self.loss_history = []

        eps = 1e-12
        for _ in range(self.epochs):
            probs = _sigmoid(x_std @ self.weights_ + self.bias_)
            probs_safe = np.clip(probs, eps, 1.0 - eps)
            bce = -np.mean(y_arr * np.log(probs_safe) + (1.0 - y_arr) * np.log(1.0 - probs_safe))
            reg = 0.5 * (self.l2_reg / n_samples) * float(np.dot(self.weights_, self.weights_))
            self.loss_history.append(float(bce + reg))

            err = probs - y_arr
            grad_w = (x_std.T @ err) / n_samples + (self.l2_reg / n_samples) * self.weights_
            grad_b = float(np.mean(err))
            self.weights_ -= self.learning_rate * grad_w
            self.bias_ -= self.learning_rate * grad_b
        return self

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        x_std = self._standardize_apply(np.asarray(x, dtype=np.float64))
        return _sigmoid(x_std @ self.weights_ + self.bias_)


def compute_roc_auc(y_true: Sequence[int], y_score: Sequence[float]) -> float:
    """Compute exact ROC-AUC using tie-averaged Mann-Whitney U rank statistic."""
    labels = np.asarray(y_true, dtype=np.int64)
    scores = np.asarray(y_score, dtype=np.float64)
    n_pos = int(np.sum(labels == 1))
    n_neg = int(np.sum(labels == 0))
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC requires both positive and negative labels")

    order = np.argsort(scores, kind="mergesort")
    sorted_scores = scores[order]
    ranks = np.empty(len(scores), dtype=np.float64)

    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        avg_rank = 0.5 * (i + j) + 1.0  # 1-based average rank for ties
        ranks[order[i : j + 1]] = avg_rank
        i = j + 1

    pos_rank_sum = float(np.sum(ranks[labels == 1]))
    auc = (pos_rank_sum - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
    return float(auc)


def precision_at_k(ranked_labels: Sequence[int], k: int) -> float:
    if k <= 0:
        return 0.0
    top = ranked_labels[:k]
    return sum(top) / float(k)


def recall_at_k(ranked_labels: Sequence[int], total_positives: int, k: int) -> float:
    if total_positives <= 0 or k <= 0:
        return 0.0
    return sum(ranked_labels[:k]) / float(total_positives)


def ndcg_at_k(ranked_labels: Sequence[int], k: int) -> float:
    if k <= 0:
        return 0.0
    top = ranked_labels[:k]
    dcg = sum(rel / math.log2(idx + 2.0) for idx, rel in enumerate(top))
    ideal_top = sorted(ranked_labels, reverse=True)[:k]
    idcg = sum(rel / math.log2(idx + 2.0) for idx, rel in enumerate(ideal_top))
    if idcg == 0.0:
        return 0.0
    return dcg / idcg


def _jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return 0.0
    return len(a & b) / float(len(a | b))


def _seniority_score(user_sen: str, job_sen: str) -> float:
    u = SENIORITY_LEVELS.index(user_sen)
    j = SENIORITY_LEVELS.index(job_sen)
    return 1.0 - abs(u - j) / 2.0


def generate_synthetic_dataset(
    seed: int = 42,
    num_users: int = 120,
    num_jobs: int = 80,
) -> tuple[list[UserProfile], list[JobItem], list[Interaction]]:
    """Generate a reproducible bilingual job/user recommendation dataset with noisy signal."""
    rng = random.Random(seed)
    domain_names = sorted(DOMAIN_SPECS.keys())

    jobs: list[JobItem] = []
    for idx in range(num_jobs):
        domain = domain_names[idx % len(domain_names)]
        spec = DOMAIN_SPECS[domain]
        title = rng.choice(spec["titles"])
        city = rng.choice(CITIES)
        seniority = rng.choice(SENIORITY_LEVELS)
        primary_tags = rng.sample(spec["skills"], k=4)
        cross_domain = rng.choice([d for d in domain_names if d != domain])
        cross_tag = rng.choice(DOMAIN_SPECS[cross_domain]["skills"])
        tags = tuple(dict.fromkeys([*primary_tags, cross_tag]))
        text = f"{title} {domain} {city} {seniority} " + " ".join(tags)
        jobs.append(
            JobItem(
                job_id=f"JOB-{idx + 1:03d}",
                title=title,
                domain=domain,
                city=city,
                seniority=seniority,
                tags=tags,
                text=text,
            )
        )

    users: list[UserProfile] = []
    for idx in range(num_users):
        primary = domain_names[idx % len(domain_names)]
        want_secondary = rng.random() < 0.35
        if want_secondary:
            secondary = rng.choice([d for d in domain_names if d != primary])
            pref_domains = (primary, secondary)
            skills = rng.sample(DOMAIN_SPECS[primary]["skills"], k=4) + rng.sample(
                DOMAIN_SPECS[secondary]["skills"], k=2
            )
        else:
            pref_domains = (primary,)
            skills = rng.sample(DOMAIN_SPECS[primary]["skills"], k=5)
        city = rng.choice(CITIES)
        seniority = rng.choice(SENIORITY_LEVELS)
        query_text = f"{city} {seniority} " + " ".join(skills)
        users.append(
            UserProfile(
                user_id=f"USR-{idx + 1:03d}",
                preferred_domains=pref_domains,
                city=city,
                seniority=seniority,
                skills=tuple(dict.fromkeys(skills)),
                query_text=query_text,
            )
        )

    # Generate implicit click/apply labels driven by domain/skill/city/seniority affinity + noise
    interactions: list[Interaction] = []
    for user in users:
        u_skills = set(user.skills)
        for job in jobs:
            domain_hit = 1.0 if job.domain in user.preferred_domains else 0.0
            tag_jac = _jaccard(u_skills, set(job.tags))
            city_hit = 1.0 if job.city == user.city else 0.0
            sen_fit = _seniority_score(user.seniority, job.seniority)
            logit = -2.85 + 2.4 * domain_hit + 3.2 * tag_jac + 0.85 * city_hit + 0.7 * sen_fit
            logit += rng.gauss(0.0, 0.85)
            prob = 1.0 / (1.0 + math.exp(-max(-20.0, min(20.0, logit))))
            label = 1 if rng.random() < prob else 0
            interactions.append(Interaction(user_id=user.user_id, job_id=job.job_id, label=label))

    return users, jobs, interactions


def multi_way_recall(
    user_idx: int,
    user: UserProfile,
    jobs: Sequence[JobItem],
    sim_row: np.ndarray,
    popularity_scores: np.ndarray,
    per_channel_k: int = 12,
) -> tuple[list[int], dict[str, int]]:
    """Combine content (TF-IDF cosine), popularity, and tag-overlap recall channels."""
    u_skills = set(user.skills)
    tag_scores = np.array(
        [_jaccard(u_skills, set(job.tags)) for job in jobs],
        dtype=np.float64,
    )

    content_top = np.argsort(-sim_row, kind="mergesort")[:per_channel_k].tolist()
    pop_top = np.argsort(-popularity_scores, kind="mergesort")[:per_channel_k].tolist()
    tag_top = np.argsort(-tag_scores, kind="mergesort")[:per_channel_k].tolist()

    union: dict[int, set[str]] = defaultdict(set)
    for idx in content_top:
        union[int(idx)].add("content")
    for idx in pop_top:
        union[int(idx)].add("popularity")
    for idx in tag_top:
        union[int(idx)].add("tag_overlap")

    merged = sorted(union.keys())
    channel_counts = {
        "content": len(content_top),
        "popularity": len(pop_top),
        "tag_overlap": len(tag_top),
        "union": len(merged),
    }
    return merged, channel_counts


def _build_pair_features(
    user: UserProfile,
    job: JobItem,
    tfidf_cos: float,
    pop_norm: float,
) -> list[float]:
    tag_jac = _jaccard(set(user.skills), set(job.tags))
    city_match = 1.0 if user.city == job.city else 0.0
    sen_score = _seniority_score(user.seniority, job.seniority)
    domain_hit = 1.0 if job.domain in user.preferred_domains else 0.0
    return [tfidf_cos, tag_jac, city_match, sen_score, pop_norm, domain_hit]


def run_recommender_experiment(
    seed: int = 42,
    num_users: int = 120,
    num_jobs: int = 80,
    top_k: int = 5,
    per_channel_k: int = 12,
    learning_rate: float = 0.25,
    l2_reg: float = 0.5,
    epochs: int = 350,
) -> dict:
    """Run full TF-IDF + multi-way recall + L2 Logistic Regression evaluation."""
    users, jobs, interactions = generate_synthetic_dataset(
        seed=seed, num_users=num_users, num_jobs=num_jobs
    )

    user_index = {u.user_id: idx for idx, u in enumerate(users)}
    job_index = {j.job_id: idx for idx, j in enumerate(jobs)}
    label_matrix = np.zeros((len(users), len(jobs)), dtype=np.int64)
    for inter in interactions:
        label_matrix[user_index[inter.user_id], job_index[inter.job_id]] = inter.label

    # Strict user-level split (70% train / 30% test) to avoid user leakage
    rng = random.Random(seed + 101)
    user_ids = list(range(len(users)))
    rng.shuffle(user_ids)
    split_at = int(len(user_ids) * 0.7)
    train_user_ids = sorted(user_ids[:split_at])
    test_user_ids = sorted(user_ids[split_at:])

    # Fit TF-IDF on job corpus + transform user profiles
    vectorizer = TfidfVectorizerLite()
    job_tfidf = vectorizer.fit_transform([j.text for j in jobs])
    user_tfidf = vectorizer.transform([u.query_text for u in users])
    sim_matrix = cosine_similarity_matrix(user_tfidf, job_tfidf)

    # Compute popularity prior strictly from train users (no test target leakage).
    # For training rows, subtract the user's own label (leave-one-user-out) to prevent self-label leakage.
    train_pos_counts = np.sum(label_matrix[train_user_ids], axis=0).astype(np.float64)
    n_train = max(1, len(train_user_ids))
    pop_norm = train_pos_counts / float(n_train)

    # Build train matrix and train L2-regularized Logistic Regression
    x_train_rows: list[list[float]] = []
    y_train_rows: list[int] = []
    loo_denom = float(max(1, len(train_user_ids) - 1))
    for u_idx in train_user_ids:
        user = users[u_idx]
        for j_idx, job in enumerate(jobs):
            own_label = int(label_matrix[u_idx, j_idx])
            loo_pop = (float(train_pos_counts[j_idx]) - own_label) / loo_denom
            x_train_rows.append(
                _build_pair_features(user, job, float(sim_matrix[u_idx, j_idx]), loo_pop)
            )
            y_train_rows.append(own_label)

    model = LogisticRegressionL2(learning_rate=learning_rate, l2_reg=l2_reg, epochs=epochs)
    model.fit(np.array(x_train_rows, dtype=np.float64), np.array(y_train_rows, dtype=np.int64))

    # Build test matrix for pairwise AUC comparison (unseen users)
    x_test_rows: list[list[float]] = []
    y_test_rows: list[int] = []
    tfidf_test_scores: list[float] = []
    pop_test_scores: list[float] = []
    for u_idx in test_user_ids:
        user = users[u_idx]
        for j_idx, job in enumerate(jobs):
            cos_val = float(sim_matrix[u_idx, j_idx])
            pop_val = float(pop_norm[j_idx])
            x_test_rows.append(_build_pair_features(user, job, cos_val, pop_val))
            y_test_rows.append(int(label_matrix[u_idx, j_idx]))
            tfidf_test_scores.append(cos_val)
            pop_test_scores.append(pop_val)

    lr_test_scores = model.predict_proba(np.array(x_test_rows, dtype=np.float64))
    auc_lr = compute_roc_auc(y_test_rows, lr_test_scores)
    auc_tfidf = compute_roc_auc(y_test_rows, tfidf_test_scores)
    auc_pop = compute_roc_auc(y_test_rows, pop_test_scores)

    # Evaluate multi-way recall coverage and Top-K ranking metrics on unseen test users
    recall_coverage_list: list[float] = []
    avg_pool_sizes: list[int] = []
    lr_p, lr_r, lr_ndcg = [], [], []
    tfidf_p, tfidf_r, tfidf_ndcg = [], [], []
    pop_p, pop_r, pop_ndcg = [], [], []

    for u_idx in test_user_ids:
        user = users[u_idx]
        total_pos = int(np.sum(label_matrix[u_idx]))
        if total_pos == 0:
            continue
        candidates, ch_counts = multi_way_recall(
            u_idx, user, jobs, sim_matrix[u_idx], pop_norm, per_channel_k=per_channel_k
        )
        avg_pool_sizes.append(ch_counts["union"])
        cand_labels = [int(label_matrix[u_idx, j_idx]) for j_idx in candidates]
        recall_coverage_list.append(sum(cand_labels) / float(total_pos))

        cand_feats = np.array(
            [
                _build_pair_features(user, jobs[j_idx], float(sim_matrix[u_idx, j_idx]), float(pop_norm[j_idx]))
                for j_idx in candidates
            ],
            dtype=np.float64,
        )
        cand_lr_scores = model.predict_proba(cand_feats)
        cand_tfidf_scores = [float(sim_matrix[u_idx, j_idx]) for j_idx in candidates]
        cand_pop_scores = [float(pop_norm[j_idx]) for j_idx in candidates]

        lr_order = np.argsort(-cand_lr_scores, kind="mergesort")
        tfidf_order = np.argsort(-np.array(cand_tfidf_scores), kind="mergesort")
        pop_order = np.argsort(-np.array(cand_pop_scores), kind="mergesort")

        lr_ranked = [cand_labels[int(i)] for i in lr_order]
        tfidf_ranked = [cand_labels[int(i)] for i in tfidf_order]
        pop_ranked = [cand_labels[int(i)] for i in pop_order]

        lr_p.append(precision_at_k(lr_ranked, top_k))
        lr_r.append(recall_at_k(lr_ranked, total_pos, top_k))
        lr_ndcg.append(ndcg_at_k(lr_ranked, top_k))

        tfidf_p.append(precision_at_k(tfidf_ranked, top_k))
        tfidf_r.append(recall_at_k(tfidf_ranked, total_pos, top_k))
        tfidf_ndcg.append(ndcg_at_k(tfidf_ranked, top_k))

        pop_p.append(precision_at_k(pop_ranked, top_k))
        pop_r.append(recall_at_k(pop_ranked, total_pos, top_k))
        pop_ndcg.append(ndcg_at_k(pop_ranked, top_k))

    def _mean(vals: Sequence[float]) -> float:
        return round(float(sum(vals) / len(vals)), 4) if vals else 0.0

    # Sample top-3 recommendations for first test user
    sample_u_idx = test_user_ids[0]
    sample_user = users[sample_u_idx]
    sample_cands, _ = multi_way_recall(
        sample_u_idx, sample_user, jobs, sim_matrix[sample_u_idx], pop_norm, per_channel_k=per_channel_k
    )
    sample_feats = np.array(
        [
            _build_pair_features(
                sample_user, jobs[j_idx], float(sim_matrix[sample_u_idx, j_idx]), float(pop_norm[j_idx])
            )
            for j_idx in sample_cands
        ],
        dtype=np.float64,
    )
    sample_scores = model.predict_proba(sample_feats)
    top_sample_order = np.argsort(-sample_scores, kind="mergesort")[:3]
    top_sample = [
        {
            "job_id": jobs[sample_cands[int(i)]].job_id,
            "title": jobs[sample_cands[int(i)]].title,
            "domain": jobs[sample_cands[int(i)]].domain,
            "city": jobs[sample_cands[int(i)]].city,
            "score": round(float(sample_scores[int(i)]), 4),
            "label": int(label_matrix[sample_u_idx, sample_cands[int(i)]]),
        }
        for i in top_sample_order
    ]

    feature_names = ["tfidf_cosine", "tag_jaccard", "city_match", "seniority_fit", "popularity", "domain_hit"]
    return {
        "dataset": {
            "num_users": num_users,
            "num_jobs": num_jobs,
            "train_users": len(train_user_ids),
            "test_users": len(test_user_ids),
            "positive_rate_test": round(float(np.mean(y_test_rows)), 4),
            "vocab_size": len(vectorizer.vocab_),
        },
        "recall": {
            "per_channel_k": per_channel_k,
            "avg_candidate_pool_size": _mean(avg_pool_sizes),
            "recall_coverage": _mean(recall_coverage_list),
        },
        "lr_training": {
            "epochs": epochs,
            "initial_loss": round(model.loss_history[0], 4),
            "final_loss": round(model.loss_history[-1], 4),
            "weights": {name: round(float(w), 4) for name, w in zip(feature_names, model.weights_)},
            "bias": round(model.bias_, 4),
        },
        "metrics": {
            "k": top_k,
            "lr_ranker": {
                "auc": round(auc_lr, 4),
                f"precision@{top_k}": _mean(lr_p),
                f"recall@{top_k}": _mean(lr_r),
                f"ndcg@{top_k}": _mean(lr_ndcg),
            },
            "tfidf_baseline": {
                "auc": round(auc_tfidf, 4),
                f"precision@{top_k}": _mean(tfidf_p),
                f"recall@{top_k}": _mean(tfidf_r),
                f"ndcg@{top_k}": _mean(tfidf_ndcg),
            },
            "popularity_baseline": {
                "auc": round(auc_pop, 4),
                f"precision@{top_k}": _mean(pop_p),
                f"recall@{top_k}": _mean(pop_r),
                f"ndcg@{top_k}": _mean(pop_ndcg),
            },
        },
        "sample_user": {
            "user_id": sample_user.user_id,
            "preferred_domains": list(sample_user.preferred_domains),
            "city": sample_user.city,
            "skills": list(sample_user.skills),
            "top3": top_sample,
        },
    }
