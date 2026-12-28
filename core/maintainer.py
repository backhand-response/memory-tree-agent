# -*- coding: utf-8 -*-
"""维护工序(B路线): 新对话 -> 聚类 -> 挂/长/修。
水位线 data/maintain_state.json, 幂等可重跑。原文层永不删, 已修订节点不入检索。
"""
import json
import os
import re
import sqlite3
import time

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from core import digester, graph_store
from core.memory_store import DB

BASE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
STATE = os.path.join(BASE, "data", "maintain_state.json")
if os.environ.get("CAREER_DB"):
    STATE = DB + ".maintain.json"  # 沙盒库独立水位线(决策#46配套, 不与真库共用)
MIN_CLUSTER = 4
ATTACH_SIM = float(os.environ.get("CAREER_ATTACH_SIM", "0.52"))  # 测试可压低, 生产默认不变
MARKS_F = DB + ".topic_marks.jsonl"  # 话题切换标记(手动按钮/模型工具同一份, 决策#48)


def _load_marks():
    """读话题切换标记(append-only, 不清空——水位线保证旧标记不会重复生效)。"""
    if not os.path.exists(MARKS_F):
        return []
    out = []
    with open(MARKS_F, encoding="utf-8") as f:
        for ln in f:
            ln = ln.strip()
            if ln:
                try:
                    out.append(json.loads(ln))
                except Exception:
                    pass
    return out


def _split_by_marks(rows, marks):
    """标记是硬边界: 标记ts落在(上一轮ts, 本轮ts]之间, 则本轮起新段。
    返回 [(seg_rows, cut_by_mark)]: cut=True=此段是被标记硬切出来的, 受碎段并回保护。"""
    if not marks:
        return [(list(rows), False)]
    mts = sorted(m["ts"] for m in marks)
    segs, cur, prev_ts = [], [], None
    cut_next = False
    for r in rows:
        ts = r[3]
        if prev_ts is not None and any(prev_ts < m <= ts for m in mts):
            segs.append((cur, cut_next))
            cur = []
            cut_next = True
        cur.append(r)
        prev_ts = ts
    if cur:
        segs.append((cur, cut_next))
    return segs


def _state():
    if os.path.exists(STATE):
        return json.load(open(STATE))
    # 真库默认1300(跳过已消化语料); 沙盒库从0开始
    return {"last_turn_id": 0 if os.environ.get("CAREER_DB") else 1300}


def _save_state(s):
    json.dump(s, open(STATE, "w"))


def new_turns():
    s = _state()
    con = sqlite3.connect(DB)
    # 不再硬编码session=6(潜在生产bug: 会话递增后维护会静默停摆)——取最大session
    sid = con.execute("SELECT MAX(session_id) FROM raw_turns").fetchone()[0]
    if sid is None:
        con.close()
        return s, []
    rows = con.execute(
        "SELECT id, role, content, ts, session_id FROM raw_turns "
        "WHERE session_id=? AND id>? ORDER BY id", (sid, s["last_turn_id"])).fetchall()
    con.close()
    return s, rows


def _cluster(vecs, ids):
    if len(ids) < 2:
        return [list(ids)]
    from sklearn.cluster import AgglomerativeClustering
    lab = AgglomerativeClustering(n_clusters=None, metric="cosine",
                                  linkage="average",
                                  distance_threshold=0.42).fit_predict(vecs)
    groups = {}
    for i, l in zip(ids, lab):
        groups.setdefault(int(l), []).append(int(i))
    return [sorted(v) for v in groups.values()]


def _roots_and_vecs():
    from core import graph_retriever as gr
    gr._load()
    return [(n, gr._vecs[i]) for i, n in enumerate(gr._nodes) if n["type"] == "root"]


def _assign(cvec, roots):
    best, bs = None, -1.0
    for n, v in roots:
        s = float(np.dot(cvec, v))
        if s > bs:
            best, bs = n, s
    return best, bs


def _tree_surface_assign(cvec, topn=5):
    """挂接对树身不对名牌(决策#56): 一棵树的归属分=cluster质心与这棵树
    全部节点相似度的Top-N均值。根标题只是树上一个点, 不能代表整棵树——
    run2事故: 分手后遗物材料对f_1名牌0.47(掉线成野根l1), 对f_1树身0.80。
    返回 (根节点dict, 归属分); 无任何根时返回 (None, -1)。"""
    from core import graph_retriever as gr
    gr._load()
    nodes, vecs = gr._nodes, gr._vecs
    if not nodes:
        return None, -1.0
    id2idx = {n["node_id"]: i for i, n in enumerate(nodes)}

    def root_of(n):
        seen = set()
        while n and n.get("type") != "root":
            pid = n.get("parent")
            if not pid or pid in seen or pid not in id2idx:
                return None
            seen.add(pid)
            n = nodes[id2idx[pid]]
        return n["node_id"] if n else None

    per_root = {}
    for i, n in enumerate(nodes):
        r = root_of(n)
        if r:
            per_root.setdefault(r, []).append(i)
    sims = vecs @ cvec
    best_root, best_score = None, -1.0
    for r, idxs in per_root.items():
        top = np.sort(sims[idxs])[::-1][:topn]
        score = float(top.mean())
        if score > best_score:
            best_root, best_score = r, score
    root_node = nodes[id2idx[best_root]] if best_root else None
    return root_node, best_score


def _next_id(parent, prefix, nodes):
    mx = 0
    for n in nodes:
        if n["parent"] == parent:
            tail = n["node_id"].split("/")[-1]
            m = re.match(r"^" + re.escape(prefix) + r"(\d+)$", tail)
            if m:
                mx = max(mx, int(m.group(1)))
    return parent + "/" + prefix + str(mx + 1)


def _find_child(parent, type_, nodes):
    for n in nodes:
        if n["parent"] == parent and n["type"] == type_:
            return n
    return None


def _skeleton(root_id, nodes):
    kids = {}
    for n in nodes:
        kids.setdefault(n["parent"], []).append(n)
    root = next(n for n in nodes if n["node_id"] == root_id)
    branches = [n for n in kids.get(root_id, []) if n["type"] == "branch"]
    blines, clines, ilines = [], [], []
    for b in sorted(branches, key=lambda x: x["node_id"]):
        gist = _find_child(b["node_id"], "gist", nodes)
        blines.append("- %s %s: %s" % (b["node_id"].split("/")[-1],
                                       b.get("title") or "",
                                       (gist or {}).get("content", "")[:80]))
        for c in kids.get(b["node_id"], []):
            if c["type"] == "curve" and c["status"] != "已修订":
                clines.append("- %s: %s" % (c["node_id"], c["content"][:100]))
            if c["type"] == "insight" and c["status"] != "已修订":
                ilines.append("- %s 【%s】: %s" % (c["node_id"], c["status"],
                                                 c["content"][:100]))
    return (root["content"][:150], chr(10).join(blines) or "无",
            chr(10).join(clines) or "无", chr(10).join(ilines) or "无")


def _turns_text(member_ids, meta):
    lines = []
    for rid in member_ids:
        role, content, ts, sid = meta[rid]
        lines.append("[轮%d] %s: %s" % (rid, "他" if role == "user" else "AI",
                                        content[:400]))
    return chr(10).join(lines)

GROW_PROMPT = """你在维护一个人的记忆树。这棵树现状如下:

【树根】%s

【分支与要义】
%s

【已有曲线】
%s

【已有洞察(含坐标id)】
%s

以下是他最近的%d轮新对话(按时间序):
%s

任务: 判断新对话与这棵树的关系, 严格输出JSON(不要markdown围栏):
{
  "belongs": true或false,
  "attach": [{
    "branch": "已有分支号如b2, 或 new",
    "branch_title": "new时必填的分支名",
    "branch_gist": "new时必填的分支要义",
    "curve_update": "若该分支过程曲线有新进展写新版(起因/拐点/稳态), 否则空字符串",
    "dives": [{"title": "事件名", "evidence": [轮号]}],
    "insights": [{"content": "局外观察, 不是复述他的话", "falsifier": "什么证据能推翻它", "evidence": [轮号]}],
    "golden": ["他的原话金句"]
  }],
  "revise": [{
    "node_id": "被更新或推翻的旧洞察/曲线id",
    "new_content": "新版本内容",
    "new_falsifier": "新证伪条件(洞察必填, 曲线可空)",
    "reason": "新对话里什么证据导致了修订"
  }]
}
约束: 只提取不发明; 无关就belongs=false其余留空; attach/revise可为空数组;\ngolden只收能脱离上下文独立成立、有信息量、有他本人味道的原句;\n情绪短叹(如"好累")、随口应答(如"两种都有点吧")、流程性问答一律不收(决策#58);
拿不准的修订不要提; 轮号用[轮N]里的N。

【事实来源铁律】节点的事实只能来自"他"的轮次。标记为AI的轮次只是上下文,
严禁把AI说出的事件、状态、判断、时间线当作他的事实写进任何节点——
AI可能把旧记忆误述为当下(2026-12-04实测: AI把两个月前的悬置事件说成"又被悬着三天",
维护工序险些把这句幻觉固化为"确立"事实)。evidence数组只允许填"他"的轮号。
curve_update只准描述他自己说出或表现出的变化, 不准复述AI对他的总结。"""


def _supersede(old, new_content, new_falsifier, member_ids, nodes, applied, branch):
    """修: 旧节点标已修订(不入检索), 同级长继任节点, supersedes边记录传承。"""
    _set_status(old["node_id"], "已修订")
    prefix = {"curve": "curve", "insight": "i", "dive": "d"}.get(old["type"], "n")
    nid = _next_id(old["parent"], prefix, nodes)
    graph_store.add_node(nid, old["type"], new_content, parent=old["parent"],
                         title=old.get("title"), evidence=member_ids,
                         status=old["status"], branch=branch)
    graph_store.add_edge(nid, old["node_id"], "supersedes")
    nodes.append({"node_id": nid, "parent": old["parent"], "type": old["type"],
                  "content": new_content, "status": old["status"]})
    applied["revised"].append({"old": old["node_id"], "new": nid})
    applied["new_nodes"].append(nid)
    if old["type"] == "insight" and new_falsifier:
        graph_store.add_node(nid + "/f", "falsifier", new_falsifier,
                             parent=nid, evidence=member_ids,
                             status="待验证", branch=branch)
        applied["new_nodes"].append(nid + "/f")


def _set_status(node_id, status):
    con = sqlite3.connect(DB)
    con.execute("UPDATE nodes SET status=? WHERE node_id=?", (status, node_id))
    con.commit()
    con.close()


# 四问消化升级(决策#47): 在原有树维护之上, 额外提取模式/教训/猜想三种观察节点。
# 开关: 环境变量CAREER_FOUR_Q=0回退旧消化器。
FOUR_Q = os.environ.get("CAREER_FOUR_Q", "1") == "1"

_FOUR_Q_EXTRA = """
额外任务(四问消化, 在attach数组的每个对象里可加以下三个键):
  "patterns": [{"content": "他暴露的重复性行为/情绪模式(局外观察,不是复述)", "evidence": [轮号]}],
  "lessons": [{"content": "互动教训: AI的哪种回应方式他接受/敷衍/抗拒", "evidence": [轮号]}],
  "hypotheses": [{"content": "对他待验证的猜想", "falsifier": "什么证据能推翻它", "evidence": [轮号]}]
约束: 没有就省略该键; patterns/hypotheses的事实仍只能来自"他"的轮次;
lessons是关于互动的观察, evidence允许包含AI轮次。"""


def grow_tree(root_id, member_ids, meta, nodes):
    from core import gateway
    root_c, blines, clines, ilines = _skeleton(root_id, nodes)
    tmpl = GROW_PROMPT + (_FOUR_Q_EXTRA if FOUR_Q else "")
    prompt = tmpl % (root_c, blines, clines, ilines,
                     len(member_ids), _turns_text(member_ids, meta))
    if root_id not in ("a_root", "o_root"):
        # 决策#56跨投: 长事实的同时蒸馏他的立场挂态度层, 证据边指回本分支。
        # 否则树身挂接把一切吸进事实树, 态度层永远断粮(sample1实测26连f_1, attitude=9)
        prompt += (chr(10) + "另外: attach的每一项可带\"attitudes\":"
                   "[{\"content\": \"他的立场/原则/倾向(他自己表达的姿态, 他原话可支撑,"
                   "不是事件也不是观察)\", \"evidence\": [轮号]}]。"
                   "态度门槛(决策#58): 态度=稳定的、会反复出现的立场, 不是一句话;"
                   "一次性的情绪、随口应答、事实陈述都不是态度, 宁缺毋滥(每项最多1条)。"
                   "他没明确表达立场就不给这个字段或给空数组, 严禁硬凑。"
                   "它会以'候选'身份进态度层冷宫, 被独立证据再次印证才转正, 并拉证据边回本分支。")
    out = gateway.chat([{"role": "user", "content": prompt}],
                       temperature=0.3, max_tokens=16000, timeout=300)
    try:  # 留档: LLM原始决策全文, 便于事后审计(2026-12-04污染事故后加装)
        with open("data/maintain_log.jsonl", "a", encoding="utf-8") as f:
            f.write(json.dumps({"ts": time.time(), "root": root_id,
                                "turns": member_ids, "raw": out},
                               ensure_ascii=False) + "\n")
    except OSError:
        pass
    ops = None
    for _try in range(2):  # 云端抖动会吐残缺JSON, 重试一次(实测事故)
        if _try:
            out = gateway.chat([{"role": "user", "content": prompt}],
                               temperature=0.3, max_tokens=16000, timeout=300)
        m = re.search(r"\{.*\}", out, re.S)
        try:
            ops = json.loads(m.group(0))
            break
        except Exception:
            ops = None
    if ops is None:
        raise ValueError("grow_tree JSON parse failed twice, raw头尾: %s ... %s" % (
            (out or "")[:150], (out or "")[-150:]))
    if not ops.get("belongs"):
        return {"root": root_id, "belongs": False}
    applied = {"root": root_id, "belongs": True, "new_nodes": [], "revised": []}
    branch = root_id.split("/")[0]

    for att in ops.get("attach", []):
        bref = att.get("branch", "new")
        if bref == "new":
            bid = _next_id(root_id, "b", nodes)
            graph_store.add_node(bid, "branch", att.get("branch_gist", ""),
                                 parent=root_id, title=att.get("branch_title", ""),
                                 evidence=[], status="确立", branch=branch)
            nodes.append({"node_id": bid, "parent": root_id, "type": "branch",
                          "title": att.get("branch_title", ""),
                          "content": att.get("branch_gist", ""), "status": "确立"})
            applied["new_nodes"].append(bid)
        else:
            bid = "%s/%s" % (root_id, bref)
        cu = att.get("curve_update") or ""
        if cu:
            old = _find_child(bid, "curve", nodes)
            if old and old["status"] != "已修订":
                _supersede(old, cu, "", member_ids, nodes, applied, branch)
            else:
                cid = "%s/curve%d" % (bid, len([n for n in nodes
                                                if n["parent"] == bid and n["type"] == "curve"]) + 1)
                graph_store.add_node(cid, "curve", cu, parent=bid,
                                     evidence=member_ids, status="确立", branch=branch)
                nodes.append({"node_id": cid, "parent": bid, "type": "curve",
                              "content": cu, "status": "确立"})
                applied["new_nodes"].append(cid)
        for dv in att.get("dives", []):
            did = _next_id(bid, "d", nodes)
            graph_store.add_node(did, "dive", dv["title"], parent=bid,
                                 title=dv["title"], evidence=dv.get("evidence", []),
                                 status="确立", branch=branch)
            nodes.append({"node_id": did, "parent": bid, "type": "dive",
                          "title": dv["title"], "content": dv["title"], "status": "确立"})
            applied["new_nodes"].append(did)
        for ins in att.get("insights", []):
            # 决策#56治本: 消化挂进态度树时, 洞见就是他的立场——标attitude。
            # 此前全系统无一行代码生产attitude, 态度层断粮(9条全是建库一次性分类)
            ntype = "attitude" if root_id == "a_root" else "insight"
            # 决策#58: 态度走候选冷宫(两条产线统一门槛), 印证后才转正入检索
            istatus = "候选" if ntype == "attitude" else "假设"
            iid = _next_id(bid, "i", nodes)
            graph_store.add_node(iid, ntype, ins["content"], parent=bid,
                                 evidence=ins.get("evidence", []),
                                 status=istatus, branch=branch)
            nodes.append({"node_id": iid, "parent": bid, "type": ntype,
                          "content": ins["content"], "status": istatus})
            applied["new_nodes"].append(iid)
            if ins.get("falsifier"):
                fid = iid + "/f"
                graph_store.add_node(fid, "falsifier", ins["falsifier"],
                                     parent=iid, evidence=ins.get("evidence", []),
                                     status="待验证", branch=branch)
                applied["new_nodes"].append(fid)
        for g in att.get("golden", []):
            gid = _next_id(root_id, "g", nodes)
            graph_store.add_node(gid, "golden", g, parent=root_id,
                                 evidence=member_ids, status="确立", branch=branch)
            nodes.append({"node_id": gid, "parent": root_id, "type": "golden",
                          "content": g, "status": "确立"})
            applied["new_nodes"].append(gid)
        # 决策#56跨投落地: 事实簇里蒸馏出的他的立场 -> 挂a_root + 证据边回本分支
        if root_id != "a_root":
            for at_ in att.get("attitudes", []):
                aid = _next_id("a_root", "i", nodes)
                graph_store.add_node(aid, "attitude", at_["content"],
                                     parent="a_root",
                                     evidence=at_.get("evidence", []),
                                     status="候选", branch="a_root")  # 决策#58: 先进冷宫, 印证才转正
                graph_store.add_edge(aid, bid, "evidence")
                nodes.append({"node_id": aid, "parent": "a_root",
                              "type": "attitude", "content": at_["content"],
                              "status": "假设"})
                applied["new_nodes"].append(aid)
        # 四问消化(决策#47): 模式/教训/猜想三种观察节点, 落insight型, 检索天然可见
        for spec, key, pre, st in [
                (att.get("patterns", []), "patterns", "[模式] ", "确立"),
                (att.get("lessons", []), "lessons", "[教训] ", "确立"),
                (att.get("hypotheses", []), "hypotheses", "[猜想] ", "假设")]:
            for it in spec:
                content = it.get("content", "").strip()
                if not content:
                    continue
                if not content.startswith(pre):
                    content = pre + content
                iid = _next_id(bid, "i", nodes)
                graph_store.add_node(iid, "insight", content, parent=bid,
                                     evidence=it.get("evidence", []),
                                     status=st, branch=branch)
                nodes.append({"node_id": iid, "parent": bid, "type": "insight",
                              "content": content, "status": st})
                applied["new_nodes"].append(iid)
                if key == "hypotheses" and it.get("falsifier"):
                    fid = iid + "/f"
                    graph_store.add_node(fid, "falsifier", it["falsifier"],
                                         parent=iid,
                                         evidence=it.get("evidence", []),
                                         status="待验证", branch=branch)
                    applied["new_nodes"].append(fid)

    for rv in ops.get("revise", []):
        old = next((n for n in nodes if n["node_id"] == rv["node_id"]), None)
        if old and old["status"] != "已修订":
            _supersede(old, rv["new_content"], rv.get("new_falsifier", ""),
                       member_ids, nodes, applied, branch)
    return applied


def run():
    s, rows = new_turns()
    if len(rows) < MIN_CLUSTER:
        return {"ok": False, "reason": "新对话不足%d轮(现有%d)" % (MIN_CLUSTER, len(rows))}
    ids = [r[0] for r in rows]
    # 向量缓存是语料快照, 不含当下会话新轮——新轮现嵌(复用检索器已加载的模型)
    from core import graph_retriever as gr
    gr._load()
    meta = {r[0]: (r[1], r[2], r[3], r[4]) for r in rows}
    nv = gr._model.encode([r[2] for r in rows], normalize_embeddings=True)
    pos = {tid: i for i, tid in enumerate(ids)}

    # 话题标记(手动按钮/模型工具)是硬边界: 先按标记切段, 段内再语义聚类(决策#48)
    segs = _split_by_marks(rows, _load_marks())
    # 决策#58: 被话题标记硬切出来的段(cut=True)永不并回邻段——
    # 并回=刚切开的话题又焊上, 感情料会随求职质心挂错树(e2e实测f_0/b1事故)。
    # 未标记的碎段才并回邻段(防凑不够最小簇轮数被水位线跳过)
    merged = []
    for seg, cut in segs:
        if merged and len(seg) < MIN_CLUSTER and not cut:
            merged[-1][0].extend(seg)
        else:
            merged.append((list(seg), cut))
    if (len(merged) > 1 and len(merged[0][0]) < MIN_CLUSTER
            and not merged[0][1] and not merged[1][1]):
        merged[1] = (merged[0][0] + merged[1][0], merged[1][1])
        merged = merged[1:]
    clusters = []
    for seg, cut in merged:
        sids = [r[0] for r in seg]
        min_c = 2 if cut else MIN_CLUSTER  # 标记段2轮即可成簇, 保证独立挂树
        clusters.extend(c for c in _cluster(nv[[pos[i] for i in sids]], sids)
                        if len(c) >= min_c)
    n_segments = len(merged)
    if not clusters and len(ids) >= MIN_CLUSTER:
        clusters = [sorted(ids)]

    from core import graph_retriever as _gr
    _gr._load()  # 树身快照(决策#56): 归属判定用全树节点, 不用根标题
    nodes = graph_store.all_nodes()
    report = {"turns": len(ids), "clusters": len(clusters),
              "segments": n_segments, "actions": []}
    live_n = len([n for n in nodes if re.match(r"^l\d+$", n["node_id"])
                  and n["type"] == "root"])

    for member in clusters:
        cvec = nv[[ids.index(i) for i in member]].mean(axis=0)
        cvec = cvec / np.linalg.norm(cvec)
        root, sim = _tree_surface_assign(cvec)
        if root is not None and sim >= ATTACH_SIM:
            r = grow_tree(root["node_id"], member, meta, nodes)
            r["sim"] = round(sim, 2)
            report["actions"].append(r)
        else:
            live_n += 1
            key = "l%d" % live_n
            rid, ncount, total, outlen = digester.digest_cluster(key, member, meta)
            report["actions"].append({"new_tree": key, "nodes": ncount,
                                      "nearest": (root or {}).get("node_id"),
                                      "sim": round(sim, 2)})
        nodes = graph_store.all_nodes()
        _gr.reload_index()  # 新节点入树身, 下一簇归属判定可见

    s["last_turn_id"] = max(ids)
    # 态度维护闭环(决策#57): 态度数有变化才跑——跨树去重/矛盾检测/新态度推导策略
    rec = reconcile_abstractions(s)
    if rec:
        report["reconcile"] = rec
    _save_state(s)
    report["watermark"] = s["last_turn_id"]
    return report


CONFLICT_LOG = os.path.join(BASE, "data", "attitude_conflicts.jsonl")
DEDUP_SIM = 0.90       # 跨树态度去重阈值(与回填一致)
CONFLICT_BAND = (0.70, 0.90)  # 中高相似区间送LLM判矛盾(0.55实测3001对, 太宽)

_STRAT_PROMPT = """你在为一个人的记忆库写"AI应对策略层"。以下是【他的态度】——他自己的立场与偏好。

【他的态度】
%s

任务: 从每条态度推导出0~1条"AI应对策略"——未来对话涉及该场景时, AI应当怎么回应他。
铁律:
1. 态度是"他"的, 策略是给"你"(AI)的行为指令, 两者严禁混写。策略用"当他…时, 你…"句式。
2. 纯自我认知/价值观、对AI回应没有行为含义的态度, 输出空——不许硬凑。
3. 策略必须能从态度直接推出, 严禁发明他没有的倾向。
4. 每条策略用from标注来源态度序号。
输出JSON: {"strategies": [{"from": "态度序号", "content": "..."}]}
只输出JSON。"""

_CONFLICT_PROMPT = """以下是同一个人的若干对"态度", 判断每对的关系。
%s
verdict三选一: "矛盾"(两条态度在同类场景下给出相反指引) / "重复"(说的是同一件事) / "无关"(只是话题相近)。
输出JSON: {"pairs": [{"pair": [序号1, 序号2], "verdict": "...", "reason": "一句话"}]}
只输出JSON。"""


def _ensure_s_root(nodes):
    if not any(n["node_id"] == "s_root" for n in nodes):
        graph_store.add_node(
            "s_root", "root",
            "策略层: 由他的态度推导出的AI应对策略(行为指令, AI执行, 他可否决)",
            parent=None, status="确立", branch="s_root")
        nodes.append({"node_id": "s_root", "parent": None, "type": "root",
                      "content": "", "status": "确立"})


def reconcile_abstractions(s):
    """态度维护闭环(决策#57): 对话增长只加不改的问题在这里收口。
    三件事: ①跨树去重(≥0.90: 新者标已修订, supersedes边指向保留者)
            ②矛盾检测(0.55~0.90送LLM: 矛盾→双方存疑+审计队列; 重复→合并)
            ③新态度自动推导AI应对策略(挂s_root, 证据边指回态度)
    触发: 活跃态度数较上次对账有变化(新增或被推翻)才跑, 否则跳过省钱。"""
    from core import gateway
    from core import graph_retriever as gr
    nodes = graph_store.all_nodes()
    # 触发计数含候选(决策#58): 候选增长也要触发对账, 否则冷宫永远没人审
    att_all = [n for n in nodes
               if n["type"] == "attitude" and n["status"] not in ("已修订", "已推翻")]
    if len(att_all) == s.get("reconcile_att_count", -1):
        return None
    gr._load()
    rec = {"deduped": [], "conflicts": [], "new_strategies": 0, "promoted": []}

    # ⓪ 候选晋升(决策#58): 候选=一次性立场冷宫(不入检索)。
    # 与现役≥0.85重合 → 并入现役(标已修订); 两个候选互证≥0.85 → 早者转正(假设)
    atts = [n for n in att_all if n["status"] in ("假设", "确立")]
    cands = [n for n in att_all if n["status"] == "候选"]
    if cands:
        cvecs = gr._model.encode([c["content"][:500] for c in cands],
                                 normalize_embeddings=True)
        avecs0 = (gr._model.encode([a["content"][:500] for a in atts],
                                   normalize_embeddings=True) if atts else None)
        alive = [True] * len(cands)
        for ci, c in enumerate(cands):
            if not alive[ci]:
                continue
            if avecs0 is not None and len(atts):
                sims0 = avecs0 @ cvecs[ci]
                j = int(sims0.argmax())
                if float(sims0[j]) >= 0.85:
                    _set_status(c["node_id"], "已修订")
                    graph_store.add_edge(atts[j]["node_id"], c["node_id"],
                                         "supersedes")
                    rec["deduped"].append({"kept": atts[j]["node_id"],
                                           "dropped": c["node_id"],
                                           "sim": round(float(sims0[j]), 3)})
                    alive[ci] = False
                    continue
            for cj in range(ci):
                if not alive[cj]:
                    continue
                if float(cvecs[cj] @ cvecs[ci]) >= 0.85:
                    _set_status(cands[cj]["node_id"], "假设")  # 互证转正
                    _set_status(c["node_id"], "已修订")
                    graph_store.add_edge(cands[cj]["node_id"], c["node_id"],
                                         "supersedes")
                    rec["promoted"].append(cands[cj]["node_id"])
                    alive[ci] = False
                    break
        # 转正后重取现役
        att_all = [n for n in graph_store.all_nodes()
                   if n["type"] == "attitude"
                   and n["status"] not in ("已修订", "已推翻")]
        atts = [n for n in att_all if n["status"] in ("假设", "确立")]

    # ① 跨树去重(含同树漏网): 全量两两比对, GPU矩阵乘, 无云端成本
    vecs = gr._model.encode([a["content"][:500] for a in atts],
                            normalize_embeddings=True)
    sims = vecs @ vecs.T
    dropped = set()
    for i in range(len(atts)):
        if atts[i]["node_id"] in dropped:
            continue
        for j in range(i + 1, len(atts)):
            if atts[j]["node_id"] in dropped:
                continue
            if float(sims[i, j]) >= DEDUP_SIM:
                old, new = atts[i], atts[j]  # 保留编号更早的
                if old["node_id"] > new["node_id"]:
                    old, new = new, old
                _set_status(new["node_id"], "已修订")
                graph_store.add_edge(old["node_id"], new["node_id"], "supersedes")
                dropped.add(new["node_id"])
                rec["deduped"].append({"kept": old["node_id"],
                                       "dropped": new["node_id"],
                                       "sim": round(float(sims[i, j]), 3)})
    atts = [a for a in atts if a["node_id"] not in dropped]

    # ② 矛盾检测: 中高相似对送LLM, 每轮最多判30对, 只标记真正送判过的(防一次性烧光额度)
    seen_pairs = set(s.get("conflict_pairs", []))
    cand = []
    for i in range(len(atts)):
        for j in range(i + 1, len(atts)):
            v = float(sims[i, j])
            key = "|".join(sorted([atts[i]["node_id"], atts[j]["node_id"]]))
            if CONFLICT_BAND[0] <= v < CONFLICT_BAND[1] and key not in seen_pairs:
                cand.append((i, j, key))
    judged = cand[:30]
    for i, j, key in judged:
        seen_pairs.add(key)
    if judged:
        pairs_txt = "\n".join(
            "%d. [%s] %s\n%d. [%s] %s" % (
                k * 2 + 1, atts[i]["node_id"], atts[i]["content"],
                k * 2 + 2, atts[j]["node_id"], atts[j]["content"])
            for k, (i, j, _key) in enumerate(judged))
        out = gateway.chat(
            [{"role": "user", "content": _CONFLICT_PROMPT % pairs_txt}],
            temperature=0.1, max_tokens=8000, timeout=300)
        m = re.search(r"\{.*\}", out or "", re.S)
        if m:
            try:
                verdicts = json.loads(m.group(0)).get("pairs", [])
            except Exception:
                verdicts = []
            touched = set()  # 本轮已处理(合并/存疑)的节点, 不再参与其他对的判定——
            # 防i2事故: 同一节点在一对里被合并、另一对里被标存疑, 状态互相覆盖
            for v in verdicts:
                try:
                    p = v["pair"]
                    ci, cj, _key = judged[(p[0] - 1) // 2]
                    ai, aj = atts[ci], atts[cj]
                    pair_sim = float(sims[ci, cj])
                except Exception:
                    continue
                if ai["node_id"] in touched or aj["node_id"] in touched:
                    continue
                verdict = v.get("verdict")
                if verdict == "矛盾":
                    _set_status(ai["node_id"], "存疑")
                    _set_status(aj["node_id"], "存疑")
                    touched.update([ai["node_id"], aj["node_id"]])
                    rec["conflicts"].append(
                        {"a": ai["node_id"], "b": aj["node_id"],
                         "reason": v.get("reason", "")})
                    with open(CONFLICT_LOG, "a", encoding="utf-8") as f:
                        f.write(json.dumps({"a": ai["node_id"], "b": aj["node_id"],
                                            "reason": v.get("reason", ""),
                                            "ts": time.time()},
                                           ensure_ascii=False) + "\n")
                elif verdict == "重复":
                    # LLM判重复不自动执行(实测过度合并: i107吃i2事故)——
                    # 向量≥0.85才自动合并; 之下的进审计队列由他人工裁决
                    if pair_sim >= 0.85:
                        old, new = ((ai, aj) if ai["node_id"] < aj["node_id"]
                                    else (aj, ai))
                        _set_status(new["node_id"], "已修订")
                        graph_store.add_edge(old["node_id"], new["node_id"],
                                             "supersedes")
                        touched.update([ai["node_id"], aj["node_id"]])
                        rec["deduped"].append({"kept": old["node_id"],
                                               "dropped": new["node_id"],
                                               "sim": round(pair_sim, 3)})
                    else:
                        rec["conflicts"].append(
                            {"a": ai["node_id"], "b": aj["node_id"],
                             "reason": "疑似重复·待裁决(sim%.2f): %s"
                                       % (pair_sim, v.get("reason", ""))})
                        with open(CONFLICT_LOG, "a", encoding="utf-8") as f:
                            f.write(json.dumps(
                                {"a": ai["node_id"], "b": aj["node_id"],
                                 "type": "疑似重复·待裁决",
                                 "sim": round(pair_sim, 3),
                                 "reason": v.get("reason", ""),
                                 "ts": time.time()}, ensure_ascii=False) + "\n")
    s["conflict_pairs"] = sorted(seen_pairs)

    # ③ 新态度 → 推导策略(覆盖检查: 已有证据边指向它的策略则跳过)
    _ensure_s_root(nodes)
    con = sqlite3.connect(DB)
    covered = {r[0] for r in con.execute(
        "SELECT e.to_id FROM edges e JOIN nodes n ON e.from_id=n.node_id "
        "WHERE e.type='evidence' AND n.type='strategy'")}
    con.close()
    atts = [a for a in graph_store.all_nodes()
            if a["type"] == "attitude" and a["status"] in ("假设", "确立")]
    # strat_done: 已送判过的态度(含"判了但没产出"的)——稀疏原则, 不重复送判(实测二轮多长出46条)
    strat_done = set(s.get("strat_done", []))
    todo = [a for a in atts if a["node_id"] not in covered
            and a["node_id"] not in strat_done]
    existing_strats = [n["content"] for n in graph_store.all_nodes()
                       if n["type"] == "strategy"
                       and n["status"] not in ("已修订", "已推翻")]
    strat_vecs = (gr._model.encode(existing_strats, normalize_embeddings=True)
                  if existing_strats else None)
    nodes = graph_store.all_nodes()
    for bi in range(0, len(todo), 15):
        batch = todo[bi:bi + 15]
        alines = "\n".join("%d. [%s] %s" % (k + 1, a["node_id"], a["content"])
                           for k, a in enumerate(batch))
        out = gateway.chat(
            [{"role": "user", "content": _STRAT_PROMPT % alines}],
            temperature=0.2, max_tokens=16000, timeout=300)
        m = re.search(r"\{.*\}", out or "", re.S)
        if not m:
            continue
        try:
            items = json.loads(m.group(0)).get("strategies", [])
        except Exception:
            continue
        for st in items:
            content = (st.get("content") or "").strip()
            # from既可能是序号也可能是节点id(实测两种都出现), 都认
            f_ = str(st.get("from", "")).strip()
            src = None
            if f_.isdigit() and 0 < int(f_) <= len(batch):
                src = batch[int(f_) - 1]["node_id"]
            elif f_ in {a["node_id"] for a in atts}:
                src = f_
            if not src:
                continue
            if len(content) < 8:
                continue
            v = gr._model.encode([content], normalize_embeddings=True)[0]
            if strat_vecs is not None and len(strat_vecs):
                if float((strat_vecs @ v).max()) >= DEDUP_SIM:
                    continue
            nid = _next_id("s_root", "s", nodes)
            graph_store.add_node(nid, "strategy", content, parent="s_root",
                                 status="假设", branch="s_root")
            graph_store.add_edge(nid, src, "evidence")
            nodes.append({"node_id": nid, "parent": "s_root", "type": "strategy",
                          "content": content, "status": "假设"})
            strat_vecs = v[None, :] if strat_vecs is None else np.vstack([strat_vecs, v])
            rec["new_strategies"] += 1
    strat_done.update(a["node_id"] for a in todo)
    s["strat_done"] = sorted(strat_done)
    s["reconcile_att_count"] = len(att_all)
    gr.reload_index()
    return rec


if __name__ == "__main__":
    import io
    import sys
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    print(json.dumps(run(), ensure_ascii=False, indent=1))
