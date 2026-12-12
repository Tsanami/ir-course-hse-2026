#!/usr/bin/env python3
"""Собирает сабмит VK MARCO по готовым парам из objects.csv."""

import argparse
from collections import Counter
from functools import lru_cache
import math
from pathlib import Path
import re
from time import perf_counter
import unicodedata
from urllib.parse import unquote, urlsplit

import numpy as np
import pandas as pd


BI_ENCODERS = {
    "e5-small": {
        "checkpoint": "intfloat/multilingual-e5-small",
        "revision": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
        "query_prefix": "query: ",
        "document_prefix": "passage: ",
    },
    "rubert-tiny2": {
        "checkpoint": "cointegrated/rubert-tiny2",
        "revision": "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae",
        "query_prefix": "",
        "document_prefix": "",
    },
    "user-bge-m3": {
        "checkpoint": "deepvk/USER-bge-m3",
        "revision": "0cc6cfe48e260fb0474c753087a69369e88709ae",
        "query_prefix": "",
        "document_prefix": "",
    },
}
PIPELINE_BI_ENCODERS = {
    "e5_small": "e5-small",
    "rubert_tiny2": "rubert-tiny2",
    "USER-bge-m3": "user-bge-m3",
}
DITY_CHECKPOINT = "DiTy/cross-encoder-russian-msmarco"
DITY_REVISION = "9029bab08103ad171724b510d312befa5b476293"
BGE_CHECKPOINT = "BAAI/bge-reranker-v2-m3"
BGE_REVISION = "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e"
# В сохранённых CSV имя осталось прежним после перехода на 1024 токена.
BGE_SCORE_COLUMN = "bge_2048"
SEED = 42
TRAIN_LIMIT = 600
SELECTION_LIMIT = 200
VALIDATION_LIMIT = 300
BODY_CHAR_LIMIT = 8000
STACK_BI_BODY_CHARS = 4000
STACK_BI_MAX_LENGTH = 1024
STACK_BI_BATCH_SIZE = 16
STACK_CROSS_MAX_LENGTH = 1024
STACK_CROSS_BATCH_SIZE = 32
CASCADE_TOP_K = 15
CASCADE_E5_BODY_CHARS = 4000
CASCADE_E5_MAX_LENGTH = 256


def read_queries(path):
    """QueryId -> QueryText."""
    queries = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            query_id, text = line.rstrip('\n').split('\t', 1)
            queries[int(query_id)] = text
    return queries


def read_qrels(path):
    """QueryId -> {DocumentId -> Label}. Формат строки: QueryId 0 DocumentId Label."""
    qrels = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            query_id, _, doc_id, label = line.split()
            qrels.setdefault(int(query_id), {})[doc_id] = int(label)
    return qrels


def read_docs(path, doc_ids=None):
    """DocumentId -> (URL, Title, Body). Если передан doc_ids, читает только эти документы."""
    docs = {}
    with open(path, encoding='utf-8') as f:
        for line in f:
            fields = line.rstrip('\n').split('\t')
            fields += [''] * (4 - len(fields))
            doc_id, url, title, body = fields[:4]
            if doc_ids is None or doc_id in doc_ids:
                docs[doc_id] = (url, title, body)
    return docs


WORD_RE = re.compile(r"\w+")


@lru_cache(maxsize=1)
def morph_analyzer():
    import pymorphy3

    return pymorphy3.MorphAnalyzer()


@lru_cache(maxsize=None)
def lemma(word):
    return morph_analyzer().parse(word)[0].normal_form


ACCENTS = {"\u0301", "\u0300"}


def normalize(text):
    # NFD отделяет знак ударения от буквы: «и́» -> «и» + U+0301. Выбрасываем только ударения,
    # а NFC собирает остальное обратно -- иначе вместе с ними пропала бы кратка в «й»
    text = unicodedata.normalize("NFD", text.lower())
    text = "".join(ch for ch in text if ch not in ACCENTS)
    return unicodedata.normalize("NFC", text).replace("ё", "е")


def preprocess(text):
    return [lemma(w) for w in WORD_RE.findall(normalize(text))]


def lexical_features(
    rows,
    query_text,
    docs,
    preprocess,
    *,
    statistics_doc_ids=None,
    k1=1.2,
    b=0.75,
    split_title_weight=1.0,
    bm25f_title_weight=2.0,
    bm25f_body_weight=1.0,
):
    """Считает BM25 и BM25F для заданных пар запроса и документа."""
    columns = [
        "bm25_concat", "bm25_title_body", "bm25_title", "bm25_body", "bm25f",
        "title_coverage", "body_coverage", "query_len", "title_len", "body_len",
    ]
    if rows.empty:
        return pd.DataFrame(index=rows.index, columns=columns, dtype=float)

    query_ids_by_doc = rows.groupby("DocumentId", sort=False)["QueryId"].unique().to_dict()
    query_tokens = {qid: preprocess(query_text[qid]) for qid in rows["QueryId"].unique()}
    query_terms = {qid: tuple(dict.fromkeys(tokens)) for qid, tokens in query_tokens.items()}
    vocabulary = {term for terms in query_terms.values() for term in terms}
    stats_docs = set(docs) if statistics_doc_ids is None else set(statistics_doc_ids)
    missing_docs = (stats_docs | query_ids_by_doc.keys()) - docs.keys()
    if missing_docs:
        raise ValueError(f"В корпусе отсутствуют {len(missing_docs)} нужных документов")
    if not stats_docs:
        raise ValueError("Пустая выборка для расчёта статистик BM25")

    df_title, df_body, df_concat = Counter(), Counter(), Counter()
    sum_title_len = sum_body_len = 0
    doc_features = {}
    for doc_id in stats_docs | query_ids_by_doc.keys():
        _, title, body = docs[doc_id]
        title_tokens, body_tokens = preprocess(title), preprocess(body)
        title_counts = Counter(term for term in title_tokens if term in vocabulary)
        body_counts = Counter(term for term in body_tokens if term in vocabulary)
        title_len, body_len = len(title_tokens), len(body_tokens)

        if doc_id in stats_docs:
            sum_title_len += title_len
            sum_body_len += body_len
            df_title.update(title_counts.keys())
            df_body.update(body_counts.keys())
            df_concat.update(title_counts.keys() | body_counts.keys())
        if doc_id in query_ids_by_doc:
            needed = {term for qid in query_ids_by_doc[doc_id] for term in query_terms[qid]}
            doc_features[doc_id] = (
                {term: title_counts[term] for term in needed if term in title_counts},
                {term: body_counts[term] for term in needed if term in body_counts},
                title_len,
                body_len,
            )

    n_docs = len(stats_docs)
    avg_title = sum_title_len / n_docs or 1.0
    avg_body = sum_body_len / n_docs or 1.0
    avg_concat = (sum_title_len + sum_body_len) / n_docs or 1.0

    def idf(df):
        return {
            term: math.log1p((n_docs - df[term] + 0.5) / (df[term] + 0.5))
            for term in vocabulary
        }

    idf_title, idf_body, idf_concat = map(idf, (df_title, df_body, df_concat))

    def tf_weight(tf, normalization):
        return (k1 + 1) * tf / (k1 * normalization + tf)

    records = []
    for qid, doc_id in rows[["QueryId", "DocumentId"]].itertuples(index=False, name=None):
        title_counts, body_counts, title_len, body_len = doc_features[doc_id]
        norm_title = 1 - b + b * title_len / avg_title
        norm_body = 1 - b + b * body_len / avg_body
        norm_concat = 1 - b + b * (title_len + body_len) / avg_concat
        terms = query_terms[qid]
        title_score = body_score = concat_score = bm25f_score = 0.0
        title_matches = body_matches = 0
        for term in terms:
            title_tf, body_tf = title_counts.get(term, 0), body_counts.get(term, 0)
            if not (title_tf or body_tf):
                continue
            concat_score += idf_concat[term] * tf_weight(title_tf + body_tf, norm_concat)
            combined_tf = 0.0
            if title_tf:
                title_matches += 1
                title_score += idf_title[term] * tf_weight(title_tf, norm_title)
                combined_tf += bm25f_title_weight * title_tf / norm_title
            if body_tf:
                body_matches += 1
                body_score += idf_body[term] * tf_weight(body_tf, norm_body)
                combined_tf += bm25f_body_weight * body_tf / norm_body
            # BM25F складывает частоты полей до насыщения.
            bm25f_score += idf_concat[term] * tf_weight(combined_tf, 1)

        terms_count = len(terms) or 1
        records.append((
            concat_score, split_title_weight * title_score + body_score, title_score,
            body_score, bm25f_score, title_matches / terms_count, body_matches / terms_count,
            len(query_tokens[qid]), title_len, body_len,
        ))
    return pd.DataFrame(records, columns=columns, index=rows.index)


URL_WORD_RE = re.compile(r"[^\W_]+")
TRANSLITERATION = str.maketrans(dict(zip(
    "абвгдежзийклмнопрстуфхцчшщъыьэюя",
    ("a", "b", "v", "g", "d", "e", "zh", "z", "i", "y", "k", "l", "m", "n", "o",
     "p", "r", "s", "t", "u", "f", "kh", "ts", "ch", "sh", "shch", "", "y", "", "e", "yu", "ya"),
    strict=True,
)))


def query_ngrams(tokens, n):
    return {" ".join(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def text_match_features(text, query_idf, query_phrase, query_bigrams, query_trigrams):
    matched = query_idf.keys() & set(preprocess(text))
    idf_coverage = sum(query_idf[term] for term in sorted(matched)) / (sum(query_idf.values()) or 1)

    searchable_text = " " + " ".join(WORD_RE.findall(normalize(text))) + " "
    exact = int(bool(query_phrase) and f" {query_phrase} " in searchable_text)
    bigram_coverage = sum(f" {gram} " in searchable_text for gram in query_bigrams) / max(1, len(query_bigrams))
    trigram_coverage = sum(f" {gram} " in searchable_text for gram in query_trigrams) / max(1, len(query_trigrams))
    return idf_coverage, exact, bigram_coverage, trigram_coverage


def url_match_features(url, query):
    if not url:
        return 0, 0, 0.0, 0
    try:
        parsed = urlsplit(url if "://" in url or url.startswith("//") else "//" + url)
        depth = sum(bool(segment) for segment in parsed.path.split("/"))
    except ValueError:
        depth = 0

    query_tokens = URL_WORD_RE.findall(normalize(query).translate(TRANSLITERATION))
    url_tokens = URL_WORD_RE.findall(normalize(unquote(url)).translate(TRANSLITERATION))
    unique_terms = set(query_tokens)
    coverage = len(unique_terms.intersection(url_tokens)) / max(1, len(unique_terms))
    phrase = " ".join(query_tokens)
    exact = int(bool(phrase) and f" {phrase} " in (" " + " ".join(url_tokens) + " "))
    return len(url), depth, coverage, exact


def additional_ranking_features(frame, queries, docs):
    from sklearn.feature_extraction.text import TfidfVectorizer

    train_ids = frame.loc[frame["split"].eq("train"), "DocumentId"].unique()
    vectorizer = TfidfVectorizer(analyzer=preprocess, dtype=np.float32)
    vectorizer.fit(f"{docs[doc_id][1]}\n{docs[doc_id][2]}" for doc_id in train_ids)

    query_codes, query_ids = pd.factorize(frame["QueryId"])
    doc_codes, doc_ids = pd.factorize(frame["DocumentId"])
    query_vectors = vectorizer.transform(queries[qid] for qid in query_ids)[query_codes]
    idf_by_term = dict(zip(vectorizer.get_feature_names_out(), vectorizer.idf_, strict=True))
    unseen_idf = 1 + math.log1p(len(train_ids))

    query_features = {}
    for qid in query_ids:
        query = queries[qid]
        tokens = WORD_RE.findall(normalize(query))
        term_weights = {term: idf_by_term.get(term, unseen_idf) for term in sorted(set(preprocess(query)))}
        query_features[qid] = (term_weights, " ".join(tokens), query_ngrams(tokens, 2), query_ngrams(tokens, 3))

    columns = [
        "title_idf_coverage", "title_exact_match", "title_bigram_coverage", "title_trigram_coverage",
        "body_idf_coverage", "body_exact_match", "body_bigram_coverage", "body_trigram_coverage",
        "title_char_len", "body_char_len", "url_char_len", "url_depth", "url_translit_coverage",
        "url_translit_exact_match",
    ]
    records = []
    for qid, doc_id in frame[["QueryId", "DocumentId"]].itertuples(index=False, name=None):
        url, title, body = docs[doc_id]
        query_match = query_features[qid]
        records.append((
            *text_match_features(title, *query_match),
            *text_match_features(body, *query_match),
            len(title), len(body),
            *url_match_features(url, queries[qid]),
        ))

    features = pd.DataFrame(records, columns=columns, index=frame.index)
    # Векторы L2-нормированы, поэтому скалярное произведение равно косинусу.
    for field, field_index in (("title", 1), ("body", 2)):
        doc_vectors = vectorizer.transform(docs[doc_id][field_index] for doc_id in doc_ids)
        similarities = query_vectors.multiply(doc_vectors[doc_codes]).sum(axis=1)
        features[f"{field}_tfidf_cosine"] = np.asarray(similarities).ravel()
    return features


def bi_encoder_scores(
    rows, queries, doc_texts, model_spec, *, device, batch_size=32,
    max_length=256, document_chunk_size=4096, local_files_only=False, progress=True,
    cuda_fp16=False,
):
    import torch
    from sentence_transformers import SentenceTransformer
    from tqdm.auto import tqdm

    if rows.empty:
        return np.empty(0, dtype=np.float32)

    query_codes, query_ids = pd.factorize(rows["QueryId"])
    doc_codes, doc_ids = pd.factorize(rows["DocumentId"])
    row_order = np.argsort(doc_codes, kind="stable")
    doc_offsets = np.concatenate(([0], np.bincount(doc_codes).cumsum()))

    model = SentenceTransformer(
        model_spec["checkpoint"], revision=model_spec["revision"], device=device,
        trust_remote_code=False, local_files_only=local_files_only,
        model_kwargs={"torch_dtype": torch.float16} if cuda_fp16 and device == "cuda" else None,
    )
    model.max_seq_length = min(max_length, model.max_seq_length or max_length)
    query_prefix = model_spec["query_prefix"]
    document_prefix = model_spec["document_prefix"]
    encode_options = {
        "batch_size": batch_size, "normalize_embeddings": True,
        "convert_to_numpy": True, "show_progress_bar": False, "prompt": "",
    }
    try:
        query_vectors = model.encode(
            [query_prefix + queries[qid] for qid in query_ids], **encode_options
        )
        scores = np.empty(len(rows), dtype=np.float32)
        with tqdm(
            total=len(doc_ids), unit="док.", desc=model_spec["checkpoint"],
            disable=not progress,
        ) as progress_bar:
            for start in range(0, len(doc_ids), document_chunk_size):
                stop = min(start + document_chunk_size, len(doc_ids))
                doc_vectors = model.encode(
                    [document_prefix + doc_texts[doc_id] for doc_id in doc_ids[start:stop]],
                    **encode_options,
                )
                row_indices = row_order[doc_offsets[start]:doc_offsets[stop]]
                scores[row_indices] = np.einsum(
                    "ij,ij->i",
                    query_vectors[query_codes[row_indices]],
                    doc_vectors[doc_codes[row_indices] - start],
                )
                progress_bar.update(stop - start)
        return scores
    finally:
        del model
        clear_accelerator_cache(device)


def positive_int(value):
    result = int(value)
    if result < 1:
        raise argparse.ArgumentTypeError("ожидается положительное число")
    return result


def choose_device(requested):
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_objects(data_dir):
    columns = ["ObjectId", "QueryId", "DocumentId"]
    objects = pd.read_csv(data_dir / "objects.csv", usecols=columns, dtype={"DocumentId": str})
    if objects.empty or objects.isna().any().any() or not objects["ObjectId"].is_unique:
        raise ValueError("objects.csv должен содержать полные строки с уникальными ObjectId")
    return objects[columns]


def load_documents(data_dir, document_ids, *, preserve_body_tabs=False):
    needed = {doc_id.encode("utf-8"): doc_id for doc_id in document_ids}
    corpus_path = data_dir / "vkmarco-docs.tsv"
    docs = {}
    with corpus_path.open("rb") as stream:
        for raw_line in stream:
            doc_id = needed.pop(raw_line.split(b"\t", 1)[0], None)
            if doc_id is None:
                continue
            line = raw_line.rstrip(b"\r\n") if preserve_body_tabs else raw_line.rstrip(b"\n")
            fields = line.split(b"\t", 3 if preserve_body_tabs else 4)
            fields += [b""] * (4 - len(fields))
            url, title, body = fields[1:4]
            docs[doc_id] = (url.decode(), title.decode(), body.decode())
            if not needed:
                break
    if needed:
        examples = ", ".join(list(needed.values())[:5])
        raise ValueError(f"В корпусе не найдены {len(needed)} документов. Примеры: {examples}")
    return docs


def make_neural_texts(rows, docs, max_body_chars=BODY_CHAR_LIMIT):
    return {
        doc_id: f"{docs[doc_id][1]}\n{docs[doc_id][2][:max_body_chars]}"
        for doc_id in rows["DocumentId"].unique()
    }


def clear_accelerator_cache(device):
    import torch

    if device == "cuda":
        torch.cuda.empty_cache()
    elif device == "mps":
        torch.mps.empty_cache()


def score_cross_encoder(
    rows, queries, doc_texts, checkpoint, *, revision, device, batch_size, max_length,
    local_files_only, raw_logits, cuda_autocast=False, cuda_fp16=False,
):
    import torch
    from sentence_transformers import CrossEncoder

    pairs = [
        (queries[qid], doc_texts[doc_id])
        for qid, doc_id in rows[["QueryId", "DocumentId"]].itertuples(index=False, name=None)
    ]
    options = {"activation_fn": torch.nn.Identity()} if raw_logits else {}
    use_amp = cuda_autocast and device == "cuda"
    amp_dtype = torch.bfloat16 if use_amp and torch.cuda.get_device_capability()[0] >= 8 else torch.float16
    try:
        with torch.autocast(device_type="cuda", dtype=amp_dtype, enabled=use_amp):
            model = CrossEncoder(
                checkpoint,
                revision=revision,
                max_length=max_length,
                device=device,
                trust_remote_code=False,
                local_files_only=local_files_only,
                model_kwargs={"torch_dtype": torch.float16} if cuda_fp16 and device == "cuda" else None,
                **options,
            )
            try:
                scores = np.asarray(model.predict(
                    pairs, batch_size=batch_size, convert_to_numpy=True, show_progress_bar=True,
                ))
            finally:
                del model
    finally:
        clear_accelerator_cache(device)
    if scores.size != len(rows) or not np.isfinite(scores).all():
        raise ValueError(f"{checkpoint} вернул некорректные скоры")
    return scores.reshape(len(rows))


def cascade_scores(args, objects, queries, device):
    print("Читаем документы из objects.csv", flush=True)
    docs = load_documents(args.data_dir, objects["DocumentId"].unique(), preserve_body_tabs=True)

    print("E5 Small для всех кандидатов", flush=True)
    texts = make_neural_texts(objects, docs, max_body_chars=CASCADE_E5_BODY_CHARS)
    e5_scores = bi_encoder_scores(
        objects, queries, texts, BI_ENCODERS["e5-small"], device=device,
        batch_size=args.bi_batch_size or 24, max_length=CASCADE_E5_MAX_LENGTH,
        local_files_only=args.local_files_only,
    )
    del texts
    ranked = objects.assign(e5_score=e5_scores).sort_values(
        ["QueryId", "e5_score", "DocumentId"], ascending=[True, False, True],
    )
    initial_rank = (ranked.groupby("QueryId", sort=False).cumcount() + 1).reindex(objects.index)
    shortlist = objects.loc[initial_rank.le(CASCADE_TOP_K)].copy()

    print(f"BGE Reranker для {len(shortlist):,} пар из топ-{CASCADE_TOP_K}", flush=True)
    texts = make_neural_texts(shortlist, docs)
    del docs
    bge_scores = score_cross_encoder(
        shortlist, queries, texts, BGE_CHECKPOINT, revision=BGE_REVISION, device=device,
        batch_size=args.cross_batch_size or 2, max_length=args.cross_max_length or 1024,
        local_files_only=args.local_files_only, raw_logits=True, cuda_autocast=True,
    )
    shortlist["bge_score"] = np.asarray(bge_scores, dtype=np.float32)
    head_rank = shortlist.groupby("QueryId", sort=False)["bge_score"].rank(
        method="average", ascending=False,
    )
    # В notebook.ipynb вес BGE в RRF равен 1.0. Хвост сохраняет порядок E5.
    return (1.0 / (60 + head_rank)).reindex(objects.index).fillna(-initial_rank)


def load_labeled_pairs(data_dir, train_queries):
    qrels = read_qrels(data_dir / "vkmarco-doctrain-qrels.tsv")
    query_ids = np.random.default_rng(SEED).permutation(sorted(train_queries.keys() & qrels.keys()))
    train_end = int(len(query_ids) * 0.70)
    selection_end = int(len(query_ids) * 0.85)
    split_ids = {
        "train": query_ids[:train_end][:TRAIN_LIMIT],
        "selection": query_ids[train_end:selection_end][:SELECTION_LIMIT],
        "validation": query_ids[selection_end:][:VALIDATION_LIMIT],
    }
    if any(len(ids) == 0 for ids in split_ids.values()):
        raise ValueError("Нужны размеченные запросы в train, selection и validation")
    rows = [
        (qid, doc_id, label, split)
        for split, ids in split_ids.items()
        for qid in ids
        for doc_id, label in qrels[qid].items()
    ]
    return pd.DataFrame(rows, columns=["QueryId", "DocumentId", "Label", "split"])


def mean_ndcg_at_10(frame, score_column):
    ordered = frame.sort_values(["QueryId", score_column, "DocumentId"], ascending=[True, False, True])

    def dcg(labels):
        return sum((2 ** int(label) - 1) / math.log2(i + 2) for i, label in enumerate(labels[:10]))

    metrics = []
    for labels in ordered.groupby("QueryId", sort=False)["Label"].apply(list):
        ideal = dcg(sorted(labels, reverse=True))
        metrics.append(dcg(labels) / ideal if ideal else 0.0)
    return float(np.mean(metrics))


def hybrid_scores(rows, bi_column):
    columns = ["bm25f", bi_column]
    ranks = rows.groupby("QueryId", sort=False)[columns].rank(method="average", ascending=False)
    reciprocal = 1 / (60 + ranks)
    selection_mask = rows["split"].eq("selection")
    selection = rows.loc[selection_mask, ["QueryId", "DocumentId", "Label"]].copy()
    tuning_scores = {}
    for weight in (0.2, 0.35, 0.5, 0.65, 0.8):
        selection["hybrid"] = (
            (1 - weight) * reciprocal.loc[selection_mask, "bm25f"]
            + weight * reciprocal.loc[selection_mask, bi_column]
        )
        tuning_scores[weight] = mean_ndcg_at_10(selection, "hybrid")
    weight = max(tuning_scores, key=tuning_scores.get)
    print(f"RRF: BM25F + {bi_column}, вес биэнкодера {weight:.2f}", flush=True)
    return (1 - weight) * reciprocal["bm25f"] + weight * reciprocal[bi_column]


def fit_stacking_ranker(rows, feature_columns):
    from catboost import CatBoostRanker, Pool

    def make_pool(split):
        split_rows = rows.loc[rows["split"].eq(split)].sort_values(["QueryId", "DocumentId"])
        return Pool(split_rows[feature_columns], label=split_rows["Label"], group_id=split_rows["QueryId"])

    ranker = CatBoostRanker(
        loss_function="YetiRank",
        eval_metric="NDCG:top=10;type=Exp",
        iterations=500,
        depth=6,
        learning_rate=0.05,
        random_seed=SEED,
        allow_writing_files=False,
        verbose=100,
    )
    ranker.fit(make_pool("train"), eval_set=make_pool("selection"), early_stopping_rounds=40)
    return ranker


def load_pair_scores(pairs, path, score_column):
    keys = ["QueryId", "DocumentId"]
    print(f"Загружаем {score_column} из {path}", flush=True)
    source = pd.read_csv(
        path, usecols=[*keys, score_column],
        dtype={"QueryId": pairs["QueryId"].dtype, "DocumentId": str},
    ).set_index(keys, verify_integrity=True)
    scores = source[score_column].reindex(pd.MultiIndex.from_frame(pairs[keys]))
    values = scores.to_numpy(dtype=float, na_value=np.nan)
    missing = int(np.count_nonzero(~np.isfinite(values)))
    if missing:
        raise ValueError(f"{path}: нет конечного скора {score_column} для {missing} пар")
    return values


def stack_scores(args, objects, test_queries, device):
    train_queries = read_queries(args.data_dir / "vkmarco-doctrain-queries.tsv")
    if train_queries.keys() & test_queries.keys():
        raise ValueError("QueryId обучающих и тестовых запросов должны быть различны")
    queries = train_queries | test_queries
    labeled_rows = load_labeled_pairs(args.data_dir, train_queries)
    test_rows = objects[["QueryId", "DocumentId"]].assign(split="test")
    bi_column = next(column for column, name in PIPELINE_BI_ENCODERS.items() if name == args.bi_encoder)
    model_spec = BI_ENCODERS[args.bi_encoder]
    labeled_bi = load_pair_scores(labeled_rows, args.train_bi_scores, bi_column) if args.train_bi_scores else None
    labeled_bge = test_bge = None
    if not args.no_cross_encoder:
        if args.train_cross_scores:
            labeled_bge = load_pair_scores(labeled_rows, args.train_cross_scores, BGE_SCORE_COLUMN)
        if args.test_cross_scores:
            test_bge = load_pair_scores(test_rows, args.test_cross_scores, BGE_SCORE_COLUMN)
    rows = pd.concat([labeled_rows, test_rows], ignore_index=True)
    print(f"Читаем корпус для {len(rows):,} пар", flush=True)
    docs = load_documents(args.data_dir, rows["DocumentId"].unique(), preserve_body_tabs=True)

    print("BM25F и текстовые признаки", flush=True)
    train_docs = rows.loc[rows["split"].eq("train"), "DocumentId"].unique()
    lexical = lexical_features(rows, queries, docs, preprocess, statistics_doc_ids=train_docs)
    extra = additional_ranking_features(rows, queries, docs)
    rows = rows.join(lexical).join(extra)
    labeled_mask = rows["split"].ne("test")
    labeled = rows.loc[labeled_mask]
    test = rows.loc[~labeled_mask]

    print(f"Биэнкодер {model_spec['checkpoint']}", flush=True)
    bi_options = {
        "device": device,
        "batch_size": args.bi_batch_size or STACK_BI_BATCH_SIZE,
        "max_length": STACK_BI_MAX_LENGTH,
        "local_files_only": args.local_files_only,
        "cuda_fp16": True,
    }
    if labeled_bi is None:
        labeled_bi = bi_encoder_scores(
            labeled, train_queries, make_neural_texts(labeled, docs, STACK_BI_BODY_CHARS), model_spec, **bi_options,
        )
    test_bi = bi_encoder_scores(
        test, test_queries, make_neural_texts(test, docs, STACK_BI_BODY_CHARS), model_spec, **bi_options,
    )
    rows[bi_column] = np.concatenate((labeled_bi, test_bi))
    feature_columns = [*lexical.columns, bi_column]
    if args.include_rrf:
        rows["hybrid"] = hybrid_scores(rows, bi_column)
        feature_columns.append("hybrid")

    feature_columns.extend(extra.columns)
    if not args.no_cross_encoder:
        cross_options = {
            "revision": BGE_REVISION,
            "device": device,
            "batch_size": args.cross_batch_size or STACK_CROSS_BATCH_SIZE,
            "max_length": args.cross_max_length or STACK_CROSS_MAX_LENGTH,
            "local_files_only": args.local_files_only,
            "raw_logits": True,
            "cuda_fp16": True,
        }
        cross_blocks = (
            (labeled, train_queries, labeled_bge),
            (test, test_queries, test_bge),
        )
        cross_scores = []
        for pairs, pair_queries, scores in cross_blocks:
            if scores is None:
                print(f"Кросс-энкодер {BGE_CHECKPOINT}: {len(pairs):,} пар", flush=True)
                scores = score_cross_encoder(
                    pairs, pair_queries, make_neural_texts(pairs, docs), BGE_CHECKPOINT, **cross_options,
                )
            cross_scores.append(scores)
        rows[BGE_SCORE_COLUMN] = np.concatenate(cross_scores)
        feature_columns.append(BGE_SCORE_COLUMN)
    del docs
    print(f"CatBoost по {len(feature_columns)} признакам", flush=True)
    model = fit_stacking_ranker(rows, feature_columns)
    validation = rows.loc[rows["split"].eq("validation")].copy()
    validation["catboost_score"] = model.predict(validation[feature_columns])
    print(f"validation nDCG@10: {mean_ndcg_at_10(validation, 'catboost_score'):.4f}", flush=True)
    return model.predict(rows.loc[~labeled_mask, feature_columns])


def legacy_scores(args, objects, test_queries, device):
    docs = load_documents(args.data_dir, objects["DocumentId"].unique())
    doc_texts = make_neural_texts(objects, docs)
    del docs
    return score_cross_encoder(
        objects, test_queries, doc_texts, DITY_CHECKPOINT, revision=DITY_REVISION, device=device,
        batch_size=args.cross_batch_size or 8, max_length=args.cross_max_length or 256,
        local_files_only=args.local_files_only, raw_logits=False,
    )


def make_submission(objects, scores, *, ordinal=True):
    if len(scores) != len(objects) or not np.isfinite(scores).all():
        raise ValueError("Ожидался один конечный скор на каждую пару из objects.csv")
    if not ordinal:
        return objects.assign(Score=scores)[["ObjectId", "Score"]]
    ranked = objects.assign(model_score=scores).sort_values(
        ["QueryId", "model_score", "ObjectId"], ascending=[True, False, True],
    )
    groups = ranked.groupby("QueryId", sort=False)
    ranked["Score"] = groups["ObjectId"].transform("size") - groups.cumcount()
    return ranked[["ObjectId", "Score"]].sort_values("ObjectId")


def main():
    parser = argparse.ArgumentParser(description="Ранжирование кандидатов VK MARCO")
    parser.add_argument("data_dir", type=Path, help="каталог с TSV и objects.csv")
    parser.add_argument("--submission_file", type=Path, required=True, help="выходной CSV для Kaggle")
    parser.add_argument(
        "--model", choices=("stack", "cascade", "cross-encoder"), default="stack",
        help="stack — CatBoost с USER-bge-m3 и скором BGE из pipeline.ipynb (по умолчанию)",
    )
    parser.add_argument(
        "--bi-encoder", choices=tuple(BI_ENCODERS), default="user-bge-m3",
        help="биэнкодер для stack (по умолчанию user-bge-m3)",
    )
    parser.add_argument("--include-rrf", action="store_true", help="добавить признак RRF между BM25F и биэнкодером")
    parser.add_argument(
        "--no-cross-encoder", action="store_true",
        help="обучить CatBoost и построить сабмит без скора кросс-энкодера (только stack)",
    )
    parser.add_argument("--train-bi-scores", type=Path, help="CSV со скорами биэнкодера на размеченных парах для stack")
    parser.add_argument("--train-cross-scores", type=Path, help="CSV со скорами BGE на размеченных парах для stack")
    parser.add_argument("--test-cross-scores", type=Path, help="CSV со скорами BGE для objects.csv в stack")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--bi-batch-size", type=positive_int)
    parser.add_argument("--cross-batch-size", type=positive_int)
    parser.add_argument("--cross-max-length", type=positive_int)
    parser.add_argument("--local-files-only", action="store_true", help="использовать веса из локального кеша")
    args = parser.parse_args()
    if args.no_cross_encoder and args.model != "stack":
        parser.error("--no-cross-encoder применяется только к stack")

    start = perf_counter()
    device = choose_device(args.device)
    objects = load_objects(args.data_dir)
    test_queries = read_queries(args.data_dir / "vkmarco-doceval-queries.tsv")
    if not set(objects["QueryId"]).issubset(test_queries):
        raise ValueError("Для части строк objects.csv отсутствует текст запроса")
    print(f"Режим {args.model}, устройство {device}, пар в сабмите {len(objects):,}", flush=True)
    if args.model == "cascade":
        scores = cascade_scores(args, objects, test_queries, device)
    elif args.model == "stack":
        scores = stack_scores(args, objects, test_queries, device)
    else:
        scores = legacy_scores(args, objects, test_queries, device)

    submission = make_submission(objects, scores, ordinal=args.model == "cross-encoder")
    submission.to_csv(args.submission_file, index=False)
    print(f"Записан {args.submission_file}, прошло {perf_counter() - start:.1f} с")


if __name__ == "__main__":
    main()
