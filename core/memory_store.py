# -*- coding: utf-8 -*-
"""记忆存储·原文层（骨架版）。
铁律：原文层 append-only，永不删除，永不修改。
蒸馏层/话题树/槽位/画像后续模块再长，本文件先保原文层立起来。
"""
import os
import sqlite3
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# 双库铁律(决策#46): 真库memory.db只服务真实对话; 实验一律用沙盒库——
# 设环境变量CAREER_DB指向data/memory_lab.db即可, 服务器永不设此变量。
DB = os.environ.get("CAREER_DB", os.path.join(ROOT, "data", "memory.db"))

_SCHEMA = """
CREATE TABLE IF NOT EXISTS raw_turns (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    ts REAL NOT NULL,            -- epoch秒，时间感全靠它
    role TEXT NOT NULL,          -- user | assistant
    content TEXT NOT NULL,       -- 原文，一字不改
    session_id INTEGER NOT NULL  -- 会话边界（骨架期先全1，状态机上线后接管）
);
CREATE INDEX IF NOT EXISTS idx_raw_ts ON raw_turns(ts);
"""


def _conn():
    os.makedirs(os.path.dirname(DB), exist_ok=True)
    c = sqlite3.connect(DB)
    c.executescript(_SCHEMA)
    return c


def new_session():
    """开一个新会话id(当前最大+1)。语料导入和实时对话必须用不同会话,
    否则recent_turns会把几个月前的语料当成'当下'(2026-12-04事故: 新对话混进
    语料session 1, 最近20轮里14条是旧语料, 模型注意力涣散/答非所问)。"""
    c = _conn()
    sid = c.execute("SELECT COALESCE(MAX(session_id),0)+1 FROM raw_turns").fetchone()[0]
    c.close()
    return sid


def latest_session():
    """最近会话id(软关闭状态机上线前, 实时对话沿用此会话)。"""
    c = _conn()
    sid = c.execute("SELECT COALESCE(MAX(session_id),1) FROM raw_turns").fetchone()[0]
    c.close()
    return sid


def add_turn(role, content, session_id=1):
    c = _conn()
    cur = c.execute(
        "INSERT INTO raw_turns(ts, role, content, session_id) VALUES(?,?,?,?)",
        (time.time(), role, content, session_id),
    )
    c.commit()
    rid = cur.lastrowid
    c.close()
    return rid


def recent_turns(n=20, session_id=None):
    """最近n轮。给session_id时只取该会话——'当下'必须纯净,
    语料只能经检索注入, 绝不直接进近期上下文。"""
    c = _conn()
    if session_id is None:
        rows = c.execute(
            "SELECT role, content, ts FROM raw_turns ORDER BY id DESC LIMIT ?", (n,)
        ).fetchall()
    else:
        rows = c.execute(
            "SELECT role, content, ts FROM raw_turns WHERE session_id=? "
            "ORDER BY id DESC LIMIT ?", (session_id, n),
        ).fetchall()
    c.close()
    return [{"role": r, "content": t, "ts": ts} for r, t, ts in reversed(rows)]


def stats():
    c = _conn()
    total = c.execute("SELECT COUNT(*) FROM raw_turns").fetchone()[0]
    first = c.execute("SELECT MIN(ts) FROM raw_turns").fetchone()[0]
    c.close()
    return {"raw_turns": total, "first_ts": first}
