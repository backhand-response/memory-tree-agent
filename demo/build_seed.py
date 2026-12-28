# build_seed.py - 用真实管线在虚构对话上长出demo库(沙盒, 不碰任何真实数据)
import os, sys, io, json, time
os.environ["CAREER_DB"] = os.path.join("release", "demo", "seed.db")
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")
sys.path.insert(0, "release/demo")
from dialogs import SESSIONS
import sqlite3

DB = os.environ["CAREER_DB"]
for f in [DB, DB + ".maintain.json", DB + ".topic_marks.jsonl"]:
    if os.path.exists(f):
        os.remove(f)

from core import memory_store, maintainer
maintainer.CONFLICT_LOG = os.path.join("release", "demo", "conflicts.jsonl")

import datetime
def ts_of(s):
    return datetime.datetime.strptime(s, "%Y-%m-%d %H:%M").timestamp()

total = 0
for sid, sess in enumerate(SESSIONS, 1):
    t0 = ts_of(sess["date"])
    for i, (role, content) in enumerate(sess["turns"]):
        c = memory_store._conn()
        c.execute("INSERT INTO raw_turns(ts, role, content, session_id) VALUES(?,?,?,?)",
                  (t0 + i * 180, role, content, sid))
        c.commit(); c.close()
        total += 1
    # 插入一个会话立刻维护一次: maintainer只消化MAX(session_id), 逐会话喂=全量走完真实管线
    rep = maintainer.run()
    print(f"[会话{sid} {sess['topic']}] 已插入, 维护: {json.dumps(rep, ensure_ascii=False)[:180]}", flush=True)
print(f"共插入{total}轮")

# 终态统计
db = sqlite3.connect(DB)
print("\n=== demo库终态 ===")
for typ in ["root", "branch", "gist", "curve", "insight", "dive", "golden", "attitude", "strategy", "observation"]:
    n = db.execute("SELECT COUNT(*) FROM nodes WHERE type=?", (typ,)).fetchone()[0]
    if n: print(f"{typ}: {n}")
print("edges:", db.execute("SELECT COUNT(*) FROM edges").fetchone()[0])
db.close()
print("BUILD DONE")
