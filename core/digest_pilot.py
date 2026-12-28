# -*- coding: utf-8 -*-
"""消化试点：聚类 -> 情感簇原文 -> 大模型消化 -> 前后对照。
用法: python -m core.digest_pilot [cluster_id]   # 不带参数=先列出所有簇
"""
import os, sqlite3, sys, json
import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from core.memory_store import DB
from core import gateway

DATA = os.path.join(os.path.dirname(DB))
VEC = os.path.join(DATA, "vectors.npy")
IDS = os.path.join(DATA, "vector_ids.npy")

def load():
    vecs = np.load(VEC)
    ids = np.load(IDS)
    c = sqlite3.connect(DB)
    meta = {r[0]: (r[1], r[2], r[3], r[4]) for r in c.execute("SELECT id, role, content, ts, session_id FROM raw_turns")}
    c.close()
    return vecs, ids, meta

def cluster(vecs, threshold=0.42):
    from sklearn.cluster import AgglomerativeClustering
    cl = AgglomerativeClustering(n_clusters=None, metric="cosine",
                                 linkage="average", distance_threshold=threshold)
    return cl.fit_predict(vecs)

def list_clusters(labels, ids, meta):
    from collections import Counter
    cnt = Counter(labels)
    rows = []
    for cid, n in cnt.most_common():
        member_ids = ids[labels == cid][:200]
        previews = []
        for rid in member_ids[:6]:
            role, content, ts, sid = meta[int(rid)]
            previews.append(content.strip().replace("\n", " ")[:25])
        rows.append((cid, n, previews))
    return rows

PROMPT = """你在为一个人整理他的个人经历档案。下面是他和AI顾问过去关于同一主题的一组对话碎片(按时间序)。
任务: 把这段经历【消化】成档案条目——不是摘要, 是提取。

提取三类内容:
1.【状态】客观事实及其时效(什么事、起止、现在是否仍成立)
2.【判定】他对这件事的结论/定性(用他自己的措辞倾向, 不粉饰)
3.【规律】这件事暴露出的他的行为模式或反复出现的东西(没有就不写)

铁律:
- 每条后面挂证据序号[轮N], 没证据支撑的判断不许写
- 挑1-2句他本人说过的最有代表性的话作为"金句", 原样引用并标注轮号
- 总输出控制在原文的1/20以内。场景、过程、来回拉扯全部丢弃, 只留承重的
- 拿不准的标【存疑】

对话碎片:
%s

输出格式:
## 状态
## 判定
## 规律
## 金句"""

def digest(cid, labels, ids, meta):
    member = sorted([int(r) for r in ids[labels == cid]])
    frags = []
    total_chars = 0
    for rid in member:
        role, content, ts, sid = meta[rid]
        who = "他" if role == "user" else "AI"
        text = content.strip()
        total_chars += len(text)
        frags.append("[轮%d] %s: %s" % (rid, who, text[:400]))
    raw = "\n\n".join(frags)
    prompt = PROMPT % raw
    out = gateway.chat([{"role": "user", "content": prompt}], temperature=0.3)
    return member, total_chars, raw, out

if __name__ == "__main__":
    vecs, ids, meta = load()
    labels = cluster(vecs)
    if len(sys.argv) < 2:
        print("簇列表(前12):")
        for cid, n, previews in list_clusters(labels, ids, meta)[:12]:
            print("\n簇%d | %d轮" % (cid, n))
            for p in previews: print("   -", p)
    else:
        cid = int(sys.argv[1])
        member, total, raw, out = digest(cid, labels, ids, meta)
        print("=" * 60)
        print("消化前: 簇%d, %d轮, 共%d字" % (cid, len(member), total))
        print("=" * 60)
        print(raw[:1500])
        print("……(省略, 共%d字)" % total)
        print()
        print("=" * 60)
        print("消化后: %d字 (压缩比 %.0f:1)" % (len(out), total / max(len(out), 1)))
        print("=" * 60)
        print(out)
