# -*- coding: utf-8 -*-
"""三层重排(决策#50): 事实树+态度金字塔+观察树。只在v2副本库运行。
事实层: 30野根按用户钦定主线(求职/感情/哲学等)归并。
态度层: insight里"他自己表达的立场/倾向"(原话支撑) -> type=attitude, 证据边指回原分支。
观察层: insight里"系统推论/模式/关系动力学" -> type=observation。
铁律: 不删任何节点, 只改type/parent+加edges, 全程可审计。
"""
import json
import os
import re
import sqlite3

from core import gateway
from core.memory_store import DB

GROUP_PROMPT = (
    "下面是从一个用户长期对话消化出的%d个话题根, 长歪了(很多是同一主线的不同片段)。\n"
    "用户本人钦定: 他只谈三类事实主线——求职、感情、哲学(允许你发现个别不属于三者的小型独立主题)。\n"
    "输出JSON: {\"topics\":[{\"name\":\"<=8字\", \"gist\":\"一句话\", \"member_ids\":[根id...]}]}\n"
    "规则: 每个根恰好属于一个主题; 主题总数一般3-5个; member_ids照抄原id; 只输出JSON。\n\n%s"
)

CLASSIFY_PROMPT = (
    "下面是从用户对话消化出的%d条抽象节点。按定义二分类:\n"
    "- attitude(态度层): 他自己表达的立场/倾向/姿态, 是'他的本体', 原话可直接支撑\n"
    "  例: '他拒绝用看不懂的黑盒工具''他认为人该允许一切发生'\n"
    "- observation(观察层): 系统对他的推论/模式/关系动力学判断, 是'读法'而非他的原话立场\n"
    "  例: '她的指责-哄补偿是条件反射而非恶意''他的SOP功能是降焦虑而非解决问题'\n"
    "拿不准判observation(推论可被他否决, 态度必须纯净)。\n"
    "输出JSON: {\"items\":[{\"id\":\"节点id\", \"layer\":\"attitude\"|\"observation\"}]} 只输出JSON。\n\n%s"
)


def _llm_json(msgs, key, tries=2):
    last = ""
    for _ in range(tries):
        text = gateway.chat(msgs, temperature=0.2, max_tokens=4000, timeout=120) or ""
        m = re.search(r"\{.*\}", text, re.S)
        last = text[:150]
        if m:
            try:
                d = json.loads(m.group(0))
                if d.get(key):
                    return d[key]
            except Exception:
                pass
    raise ValueError("LLM JSON两次失败: " + last)


def run():
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    nodes = [dict(r) for r in con.execute(
        "SELECT node_id, parent, type, title, content, evidence, status FROM nodes")]
    live = [n for n in nodes if n["status"] not in ("已推翻", "已修订")]
    roots = [n for n in live if n["type"] == "root"]
    if any(r["node_id"].startswith("f_") for r in roots):
        con.close()
        return {"ok": False, "reason": "已重排过(f_根存在), 拒绝重复执行"}

    # Pass1: 事实主线归并
    listing = chr(10).join("[%s] %s" % (r["node_id"], r["content"][:150]) for r in roots)
    topics = _llm_json([{"role": "user", "content": GROUP_PROMPT % (len(roots), listing)}], "topics")
    assigned = {}
    for t in topics:
        for mid in t["member_ids"]:
            assigned.setdefault(mid, []).append(t["name"])
    valid = {r["node_id"] for r in roots}
    if set(assigned) != valid or any(len(v) > 1 for v in assigned.values()):
        con.close()
        return {"ok": False, "reason": "事实归并校验失败"}

    # Pass2: insight分批二分类
    insights = [n for n in live if n["type"] == "insight"]
    verdicts = {}
    B = 25
    for i in range(0, len(insights), B):
        batch = insights[i:i + B]
        lst = chr(10).join("[%s] %s" % (n["node_id"], n["content"][:200]) for n in batch)
        items = _llm_json([{"role": "user", "content": CLASSIFY_PROMPT % (len(batch), lst)}], "items")
        for it in items:
            if it.get("id") in {n["node_id"] for n in batch} and it.get("layer") in ("attitude", "observation"):
                verdicts[it["id"]] = it["layer"]

    # 落库: 事实根f_ + 态度根a_root + 观察根o_root
    ts = "strftime('%s','now')"
    for i, t in enumerate(topics):
        con.execute(
            "INSERT INTO nodes(node_id, parent, type, title, content, status, branch, created)"
            " VALUES (?,?,?,?,?,?,?,%s)" % ts,
            ("f_%d" % i, None, "root", t["name"], "%s: %s" % (t["name"], t["gist"]), "确立", t["name"]))
        for mid in t["member_ids"]:
            con.execute("UPDATE nodes SET type='branch', parent=? WHERE node_id=?", ("f_%d" % i, mid))
    con.execute(
        "INSERT INTO nodes(node_id, parent, type, title, content, status, branch, created)"
        " VALUES (?,?,?,?,?,?,?,%s)" % ts,
        ("a_root", None, "root", "态度层",
         "态度层: 他自己表达的立场/倾向/姿态(本体, 原话支撑, 证据边指回事实)", "确立", "态度层"))
    con.execute(
        "INSERT INTO nodes(node_id, parent, type, title, content, status, branch, created)"
        " VALUES (?,?,?,?,?,?,?,%s)" % ts,
        ("o_root", None, "root", "观察层",
         "观察层: 系统基于事实+态度的推论(读法, 可被他否决)", "确立", "观察层"))

    moved = {"attitude": 0, "observation": 0}
    old_parent = {n["node_id"]: n["parent"] for n in insights}
    for nid, layer in verdicts.items():
        tgt_root = "a_root" if layer == "attitude" else "o_root"
        con.execute("UPDATE nodes SET type=?, parent=?, branch=? WHERE node_id=?",
                    (layer, tgt_root, "态度层" if layer == "attitude" else "观察层", nid))
        op = old_parent.get(nid)
        if op:  # 证据边: 态度/观察 -> 原分支(事实) 顺边两跳检索的种子
            con.execute("INSERT INTO edges(from_id, to_id, type, created)"
                        " VALUES (?,?,?,%s)" % ts, (nid, op, "evidence"))
        moved[layer] += 1
    con.commit()

    report = {"ok": True, "fact_topics": [{"name": t["name"], "members": len(t["member_ids"]),
                                           "gist": t["gist"]} for t in topics],
              "insight_classified": len(verdicts), "moved": moved,
              "unclassified": len(insights) - len(verdicts)}
    con.close()
    return report


if __name__ == "__main__":
    import io
    import sys
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    print("DB =", DB)
    print(json.dumps(run(), ensure_ascii=False, indent=1))
