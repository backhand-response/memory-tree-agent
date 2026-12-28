# -*- coding: utf-8 -*-
"""消化器: 一簇原文 -> 大模型提取 -> 树状JSON -> 节点入图。
v2形态(用户已验收): 根/分支/要义/曲线/深潜/洞察(可证伪)/金句。
"""
import json
import os
import re

from core import gateway, graph_store

PROMPT_JSON = """你在为一个人整理他的个人经历档案。下面是他和AI顾问过去关于同一主题的对话碎片(按时间序)。
任务: 消化成一棵【树状档案】, 以严格JSON输出。

要求:
- root: 一句话说出这段经历的本质
- branches: 2-4个主分支, 每个分支:
  name: 分支名
  gist: 要义, 一句话结论(浅层入口)
  curve: 演变弧线: 起因→关键拐点→当前稳态。保留过程, 不许只写终态
  dives: 2-4个子节点(title+content), 可再展开的具体坐标(事件/模式/转折)
  insights: 0-2条洞察: 局外观察, 不是复述他原话; 每条带falsifier(可证伪条件)
- golden: 1-2句他本人最有代表性的原话

铁律:
- 每个branch/dive/insight/golden都带evidence: [轮号数组], 没证据不写
- 拿不准的洞察不许写, 宁缺毋滥
- 严格JSON, 不要markdown代码块标记, 不要任何额外文字

JSON结构:
{"root": "...", "branches": [{"name": "...", "gist": "...", "curve": "...",
 "dives": [{"title": "...", "content": "...", "evidence": [123]}],
 "insights": [{"content": "...", "falsifier": "...", "evidence": [123]}]}],
 "golden": [{"quote": "...", "evidence": [123]}]}

对话碎片:
%s"""


def digest_cluster(cluster_key, member_ids, meta):
    """消化一簇。cluster_key用于节点id前缀。返回(根节点id, 节点数)。"""
    frags = []
    total = 0
    for rid in member_ids:
        role, content, ts, sid = meta[rid]
        who = "他" if role == "user" else "AI"
        t = content.strip()
        total += len(t)
        frags.append("[轮%d] %s: %s" % (rid, who, t[:400]))
    raw = (chr(10) * 2).join(frags)
    tree = None
    for _try in range(2):  # 云端抖动会吐残缺JSON, 重试一次(实测事故)
        out = gateway.chat(
            [{"role": "user", "content": PROMPT_JSON % raw}],
            temperature=0.3, max_tokens=16000, timeout=300)
        m = re.search(r"\{.*\}", out.strip(), re.S)
        try:
            tree = json.loads(m.group(0))
            break
        except Exception:
            tree = None
    if tree is None:
        raise ValueError("digest JSON parse failed twice")

    n = 0
    graph_store.add_node(cluster_key, "root", tree["root"],
                         status="确立", branch=cluster_key)
    n += 1
    for i, br in enumerate(tree.get("branches", [])):
        bid = "%s/b%d" % (cluster_key, i + 1)
        ev = br.get("evidence", [])
        graph_store.add_node(bid, "branch", br["name"],
                             parent=cluster_key, title=br["name"],
                             evidence=ev, branch=cluster_key)
        n += 1
        for typ, key in (("gist", "gist"), ("curve", "curve")):
            if br.get(key):
                graph_store.add_node("%s/%s" % (bid, typ), typ, br[key],
                                     parent=bid, evidence=ev, branch=cluster_key)
                n += 1
        for j, dv in enumerate(br.get("dives", [])):
            did = "%s/d%d" % (bid, j + 1)
            graph_store.add_node(did, "dive", dv["content"],
                                 parent=bid, title=dv.get("title"),
                                 evidence=dv.get("evidence", []),
                                 branch=cluster_key)
            n += 1
        for j, ins in enumerate(br.get("insights", [])):
            iid = "%s/i%d" % (bid, j + 1)
            graph_store.add_node(iid, "insight", ins["content"],
                                 parent=bid, evidence=ins.get("evidence", []),
                                 status="假设", branch=cluster_key)
            n += 1
            if ins.get("falsifier"):
                graph_store.add_node("%s/f" % iid, "falsifier",
                                     ins["falsifier"], parent=iid,
                                     status="待验证", branch=cluster_key)
                n += 1
    for j, g in enumerate(tree.get("golden", [])):
        gid = "%s/g%d" % (cluster_key, j + 1)
        graph_store.add_node(gid, "golden", g["quote"],
                             parent=cluster_key,
                             evidence=g.get("evidence", []), branch=cluster_key)
        n += 1
    return cluster_key, n, total, len(out)
