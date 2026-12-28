# -*- coding: utf-8 -*-
"""向量化：把原文层每轮对话算成 bge-m3 向量，存 data/vectors.npy。
纯本地，零云端。幂等：已算过的跳过（按 raw_turns.id 对账）。
"""
import os
import sqlite3

import numpy as np
from sentence_transformers import SentenceTransformer

from core.memory_store import DB

MODEL_NAME = "BAAI/bge-m3"
VEC = os.path.join(os.path.dirname(DB), "vectors.npy")
IDS = os.path.join(os.path.dirname(DB), "vector_ids.npy")

_model = None


def model():
    global _model
    if _model is None:
        _model = SentenceTransformer(MODEL_NAME)
    return _model


def embed_pending(batch=16):
    """给还没有向量的 raw_turns 补算。返回新算条数。"""
    c = sqlite3.connect(DB)
    rows = c.execute("SELECT id, content FROM raw_turns ORDER BY id").fetchall()
    c.close()
    done = set(np.load(IDS).tolist()) if os.path.exists(IDS) else set()
    todo = [(i, t[:800]) for i, t in rows if i not in done]
    if not todo:
        return 0
    m = model()
    total_new = 0
    # 分块算、分块存：中断后重跑只补没算完的
    for s in range(0, len(todo), 200):
        chunk = todo[s:s + 200]
        ids = [i for i, _ in chunk]
        texts = [t for _, t in chunk]
        vecs = m.encode(texts, batch_size=batch, normalize_embeddings=True)
        vecs = np.asarray(vecs, dtype=np.float32)
        if os.path.exists(VEC):
            old_v = np.load(VEC)
            old_i = np.load(IDS)
            vecs = np.vstack([old_v, vecs])
            ids = list(np.load(IDS)) + ids
        np.save(VEC, vecs)
        np.save(IDS, np.asarray(ids, dtype=np.int64))
        total_new += len(texts)
        print(f"已向量化的累计 {len(ids)} 条", flush=True)
    return total_new


if __name__ == "__main__":
    n = embed_pending()
    print("新向量化:", n, "条")
