# -*- coding: utf-8 -*-
"""根整理工序(决策#49): 30个野根 -> LLM归类真话题 -> 新根+旧根降格分支(不删可审计)。
同时给每个话题生成实体词典(存新根的entities字段, 供检索改写用)。
铁律: 先在副本库跑预览(CAREER_DB指副本), 用户批准后才对真库跑。
"""
import json
import os
import re
import sqlite3

from core import gateway
from core.memory_store import DB

PROMPT = (
    "下面是从一个用户的长期对话里消化出来的%d个'话题根', 但长歪了: 很多其实是同一话题的不同片段。\n"
    "你的任务: 把它们归并成少数几个真正的大话题(一般4-8个, 允许个别独立成题)。\n"
    "输出JSON: {\"topics\":[{\"name\":\"话题名(<=8字)\", \"gist\":\"一句话概括\",\n"
    "  \"member_ids\":[根id...], \"entities\":[\"该话题的实体/人名/黑话/惯用词, 5-12个\"]}]}\n"
    "规则: 每个根必须且只属于一个话题; member_ids照抄原id; 只输出JSON。\n\n"
    "%s"
)


def _llm_group(roots):
    listing = chr(10).join("[%s] %s" % (r["node_id"], r["content"][:150]) for r in roots)
    msgs = [{"role": "user", "content": PROMPT % (len(roots), listing)}]
    last = ""
    for _ in range(2):  # 云端偶发坏JSON, 重试一次
        text = gateway.chat(msgs, temperature=0.2, max_tokens=3000, timeout=120) or ""
        m = re.search(r"\{.*\}", text, re.S)
        last = text[:200]
        if m:
            try:
                d = json.loads(m.group(0))
                if d.get("topics"):
                    return d["topics"]
            except Exception:
                pass
    raise ValueError("根归类JSON两次解析失败: " + last)


def run(apply=True):
    con = sqlite3.connect(DB)
    con.row_factory = sqlite3.Row
    rows = con.execute(
        "SELECT node_id, type, content, parent, status FROM nodes").fetchall()
    nodes = [dict(r) for r in rows]
    roots = [n for n in nodes if n["type"] == "root"
             and n["status"] not in ("已推翻", "已修订")]
    if not roots:
        con.close()
        return {"ok": False, "reason": "没有可整理的根"}
    # 已是整理过的结构(存在t_根)则拒绝重复跑
    if any(r["node_id"].startswith("t_") for r in roots):
        con.close()
        return {"ok": False, "reason": "已整理过(存在t_根), 拒绝重复执行"}

    topics = _llm_group(roots)
    # 校验: 每个旧根恰好归一个话题
    assigned = {}
    for t in topics:
        for mid in t["member_ids"]:
            assigned.setdefault(mid, []).append(t["name"])
    valid_ids = {r["node_id"] for r in roots}
    missing = valid_ids - set(assigned)
    dup = {k: v for k, v in assigned.items() if len(v) > 1}
    unknown = set(assigned) - valid_ids
    if missing or dup or unknown:
        con.close()
        return {"ok": False, "reason": "归类校验失败",
                "missing": list(missing), "dup": dup, "unknown": list(unknown)}

    report = {"ok": True, "topics": [], "old_roots": len(roots)}
    if apply:
        for i, t in enumerate(topics):
            tid = "t_%d" % i
            con.execute(
                "INSERT INTO nodes(node_id, type, content, parent, title, status, created)"
                " VALUES (?,?,?,?,?,?,strftime('%s','now'))",
                (tid, "root",
                 "%s: %s" % (t["name"], t["gist"]),
                 None, t["name"], "确立"))
            # 实体词典存独立行, 检索改写时直接读(类型entity, 挂在话题根下)
            con.execute(
                "INSERT INTO nodes(node_id, type, content, parent, title, status, created)"
                " VALUES (?,?,?,?,?,?,strftime('%s','now'))",
                (tid + "_dict", "entity", "、".join(t["entities"][:12]),
                 tid, "实体词典", "确立"))
            for mid in t["member_ids"]:
                con.execute(
                    "UPDATE nodes SET type='branch', parent=? WHERE node_id=?",
                    (tid, mid))
            report["topics"].append({
                "name": t["name"], "gist": t["gist"],
                "members": len(t["member_ids"]),
                "entities": t["entities"][:12]})
        con.commit()
    else:
        for t in topics:
            report["topics"].append({
                "name": t["name"], "gist": t["gist"],
                "members": len(t["member_ids"]),
                "member_ids": t["member_ids"],
                "entities": t["entities"][:12]})
    con.close()
    return report


if __name__ == "__main__":
    import io
    import sys
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
    dry = "--apply" not in sys.argv
    print("DB =", DB, "| 模式:", "预览(不落库)" if dry else "正式应用")
    print(json.dumps(run(apply=not dry), ensure_ascii=False, indent=1))
