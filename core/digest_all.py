# -*- coding: utf-8 -*-
"""全量消化: 所有粗簇 -> 树状JSON -> 入图。已消化的跳过, 逐簇落盘可续跑。
用法: python -m core.digest_all
"""
import json
import os
import time

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from core import digester, graph_store
from core.digest_pilot import load

DONE_LOG = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                        "data", "digest_done.json")

# 已消化的: 粗簇10细簇1=emotion, 粗簇18细簇4=career
ALREADY = {("10", "1"), ("18", "4")}
MIN_TURNS = 10       # 低于此轮数的簇不消化(留原文碎片层)
FINE_MIN = 15        # 超簇细分后, 低于此轮数的子簇不消化
BIG = 100            # 超过此轮数的粗簇需细分


def fine_split(vecs, ids, mask):
    from sklearn.cluster import AgglomerativeClustering
    sv, si = vecs[mask], ids[mask]
    cl = AgglomerativeClustering(n_clusters=None, metric="cosine",
                                 linkage="average", distance_threshold=0.35)
    fine = cl.fit_predict(sv)
    groups = {}
    for fid in set(fine):
        groups[str(fid)] = sorted([int(r) for r in si[fine == fid]])
    return groups


def main():
    from sklearn.cluster import AgglomerativeClustering
    vecs, ids, meta = load()
    cl = AgglomerativeClustering(n_clusters=None, metric="cosine",
                                 linkage="average", distance_threshold=0.42)
    coarse = cl.fit_predict(vecs)

    done = set()
    if os.path.exists(DONE_LOG):
        done = set(map(tuple, json.load(open(DONE_LOG))))

    tasks = []  # (key, member_ids)
    for cid in sorted(set(coarse)):
        member = [int(r) for r in ids[coarse == cid]]
        if len(member) < MIN_TURNS:
            continue
        if len(member) <= BIG:
            key = "c%d" % cid
            if (str(cid), "*") not in ALREADY and (key, "*") not in done:
                tasks.append((key, member, cid, "*"))
        else:
            for fid, mem in fine_split(vecs, ids, coarse == cid).items():
                if len(mem) < FINE_MIN:
                    continue
                key = "c%d_s%s" % (cid, fid)
                if (str(cid), fid) in ALREADY or (key, fid) in done:
                    continue
                tasks.append((key, mem, cid, fid))

    print("待消化: %d簇" % len(tasks), flush=True)
    report = []
    for key, member, cid, fid in tasks:
        t0 = time.time()
        ok = False
        for attempt in range(3):
            try:
                root, n, total, outlen = digester.digest_cluster(key, member, meta)
                ok = True
                break
            except Exception as e:
                print("  %s 第%d次失败: %s" % (key, attempt + 1, type(e).__name__), flush=True)
                time.sleep(20)
        if ok:
            done.add((key, fid))
            json.dump(sorted(done), open(DONE_LOG, "w"))
            # 读回根和分支名用于汇报
            nodes = graph_store.all_nodes()
            root_c = next((x["content"] for x in nodes if x["node_id"] == key), "")
            branches = [x["title"] for x in nodes
                        if x["parent"] == key and x["type"] == "branch"]
            report.append({"key": key, "turns": len(member), "nodes": n,
                           "chars": total, "out": outlen,
                           "root": root_c, "branches": branches})
            print("  OK %s: %d轮->%d节点 (%.0fs)" % (key, len(member), n, time.time() - t0), flush=True)
        else:
            report.append({"key": key, "turns": len(member), "error": True})
            print("  FAIL %s: 三次失败, 跳过" % key, flush=True)

    path = os.path.join(os.path.dirname(DONE_LOG), "digest_report.json")
    json.dump(report, open(path, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    print("完成. 报告已存", path, flush=True)
    print(graph_store.stats(), flush=True)


if __name__ == "__main__":
    main()
