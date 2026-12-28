# -*- coding: utf-8 -*-
"""语料导入器：历史聊天记录批量灌入原文层。
输入：data/corpus/*.md（【我】/【AI】+ 时间戳 的转换格式）
输出：raw_turns 表，保留原始时间戳，每文件一个 session_id。
只做本地写入，不调用任何模型——隐私纪律：敏感语料不出本机。
"""
import glob
import io
import os
import re
import sqlite3
import time

from core.memory_store import DB, _conn

HEAD = re.compile(r"^## 【(我|AI)】(\d{4}-\d{2}-\d{2} \d{2}:\d{2})?\s*$")


def parse_md(path):
    """md -> [(role, ts, content)]"""
    text = io.open(path, encoding="utf-8").read()
    lines = text.split(chr(10))
    entries, role, ts, buf = [], None, None, []
    for ln in lines:
        m = HEAD.match(ln)
        if m:
            if role and buf:
                entries.append((role, ts, chr(10).join(buf).strip()))
            role = "user" if m.group(1) == "我" else "assistant"
            ts = None
            if m.group(2):
                ts = time.mktime(time.strptime(m.group(2), "%Y-%m-%d %H:%M"))
            buf = []
        elif role:
            buf.append(ln)
    if role and buf:
        entries.append((role, ts, chr(10).join(buf).strip()))
    return [(r, t, c) for r, t, c in entries if c]


def already_imported(path):
    """用文件名做幂等标记，重复导入不会产生重复数据。"""
    c = _conn()
    c.execute("""CREATE TABLE IF NOT EXISTS import_log(
        path TEXT PRIMARY KEY, imported_at REAL, turns INTEGER)""")
    row = c.execute("SELECT 1 FROM import_log WHERE path=?", (path,)).fetchone()
    c.close()
    return row is not None


def import_file(path):
    entries = parse_md(path)
    if not entries:
        return 0
    c = _conn()
    sid = c.execute("SELECT COALESCE(MAX(session_id),0)+1 FROM raw_turns").fetchone()[0]
    now = time.time()
    for role, ts, content in entries:
        c.execute(
            "INSERT INTO raw_turns(ts, role, content, session_id) VALUES(?,?,?,?)",
            (ts or now, role, content, sid))
    c.execute("INSERT INTO import_log VALUES(?,?,?)", (path, now, len(entries)))
    c.commit()
    c.close()
    return len(entries)


def import_all(pattern="data/corpus/*.md"):
    total = 0
    for path in sorted(glob.glob(pattern)):
        if already_imported(path):
            print("跳过(已导入):", path)
            continue
        n = import_file(path)
        total += n
        print("导入", path, "->", n, "条")
    return total


if __name__ == "__main__":
    n = import_all()
    print("共导入", n, "条")
