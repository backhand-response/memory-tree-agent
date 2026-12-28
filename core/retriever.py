# -*- coding: utf-8 -*-
"""检索器：提问 → 向量召回 → 邻轮扩展 → 带相对时间的记忆块。
原则（决策日志#20）：每轮只多花0次模型调用，检索是纯本地数学。
防弄巧成拙：相似度不够就宁可不注入，绝不硬塞。
"""
import os
import sqlite3
import time

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from core.memory_store import DB

VEC = os.path.join(os.path.dirname(DB), "vectors.npy")
IDS = os.path.join(os.path.dirname(DB), "vector_ids.npy")

_model = None
_vecs = None
_ids = None
_meta = None

SIM_FLOOR = 0.68   # 低于此相似度视为不相关，丢弃
TOP_K = 4          # 最多注入条数
NEIGHBOR = 1       # 命中轮前后各带几轮上下文


def _load():
    global _model, _vecs, _ids, _meta
    if _meta is not None:
        return
    from sentence_transformers import SentenceTransformer
    _model = SentenceTransformer("BAAI/bge-m3")
    _vecs = np.load(VEC)
    _ids = np.load(IDS)
    c = sqlite3.connect(DB)
    _meta = {r[0]: (r[1], r[2], r[3])
             for r in c.execute("SELECT id, role, content, ts FROM raw_turns")}
    c.close()


def reload_index():
    global _meta
    _meta = None


def _rel_time(ts):
    days = (time.time() - ts) / 86400
    if days < 1:
        return "今天"
    if days < 2:
        return "昨天"
    if days < 30:
        return f"{int(days)}天前"
    return f"{int(days // 30)}个月前"


def _neighbor_rows(rid, n=NEIGHBOR):
    """命中轮前后各n轮(同一会话内), 让碎片回到对话语境里。"""
    c = sqlite3.connect(DB)
    rows = c.execute(
        "SELECT id, role, content, session_id FROM raw_turns "
        "WHERE id BETWEEN ? AND ? ORDER BY id", (rid - n, rid + n)).fetchall()
    c.close()
    sid = next((r[3] for r in rows if r[0] == rid), None)
    return [r for r in rows if r[3] == sid]


def retrieve(query, top_k=TOP_K, floor=SIM_FLOOR):
    """返回 (记忆块文本, 命中明细list)。无相关记忆时返回空文本。
    每条命中带前后各NEIGHBOR轮原文——孤立碎片会劫持注意力(用户反馈2026-11-30),
    对话片段才承载语境。"""
    _load()
    qv = _model.encode([query], normalize_embeddings=True)
    sims = _vecs @ qv[0]
    order = sims.argsort()[::-1]

    picked, detail = [], []
    for i in order:
        if sims[i] < floor or len(picked) >= top_k:
            break
        rid = int(_ids[i])
        role, content, ts = _meta[rid]
        picked.append((rid, role, content, ts, float(sims[i])))
        detail.append({"id": rid, "sim": round(float(sims[i]), 2),
                       "when": _rel_time(ts), "role": role,
                       "preview": content[:40]})
    if not picked:
        return "", []

    lines = ["【检索到的历史记忆片段·供参考，不相关就整段忽略】"]
    for idx, (rid, role, content, ts, sim) in enumerate(picked, 1):
        lines.append(f"── 片段{idx} [{_rel_time(ts)}·相似度{sim:.2f}] ──")
        for nid, nrole, ncontent, nsid in _neighbor_rows(rid):
            who = "他说" if nrole == "user" else "当时AI答"
            mark = " <<<命中" if nid == rid else ""
            text = ncontent.strip().replace(chr(10), " ")[:300]
            lines.append(f"  {who}: {text}{mark}")
    return chr(10).join(lines), detail
