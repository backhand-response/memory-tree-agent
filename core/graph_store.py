# -*- coding: utf-8 -*-
"""蒸馏层·话题图(DAG)。
节点表: 树主干(root/branch/gist/curve/dive/insight/falsifier/golden), 每节点挂证据指针回原文层。
边表: 树外捷径边(跨分支引用/推演连接), 对话中验证后可新长——图越用越稠密。
铁律: 节点可修可推翻(蒸馏层允许犯错), 原文层永不动。
"""
import json
import os
import sqlite3
import time

from core.memory_store import DB

_SCHEMA = """
CREATE TABLE IF NOT EXISTS nodes (
    node_id   TEXT PRIMARY KEY,
    parent    TEXT,             -- 树主干父节点, root为null
    type      TEXT NOT NULL,    -- root|branch|gist|curve|dive|insight|falsifier|golden
    title     TEXT,             -- 分支/子节点名
    content   TEXT NOT NULL,
    evidence  TEXT,             -- json list, 原文层轮id
    status    TEXT NOT NULL,    -- 确立|假设|存疑|推演
    doubt     INTEGER DEFAULT 0,-- 存疑计数(决策#8), 3次隔离
    branch    TEXT,             -- 所属主分支node_id(冗余, 检索分组用)
    created   REAL NOT NULL
);
CREATE TABLE IF NOT EXISTS edges (
    from_id   TEXT NOT NULL,
    to_id     TEXT NOT NULL,
    type      TEXT NOT NULL,    -- shortcut|derived(推演连接)
    created   REAL NOT NULL,
    PRIMARY KEY (from_id, to_id, type)
);
CREATE INDEX IF NOT EXISTS idx_nodes_branch ON nodes(branch);
"""


def _conn():
    c = sqlite3.connect(DB)
    c.executescript(_SCHEMA)
    return c


def add_node(node_id, type_, content, parent=None, title=None,
             evidence=None, status="确立", branch=None):
    c = _conn()
    c.execute(
        "INSERT OR REPLACE INTO nodes(node_id,parent,type,title,content,"
        "evidence,status,branch,created) VALUES(?,?,?,?,?,?,?,?,?)",
        (node_id, parent, type_, title, content,
         json.dumps(evidence or [], ensure_ascii=False), status,
         branch or node_id, time.time()))
    c.commit()
    c.close()


def add_edge(from_id, to_id, type_="shortcut"):
    c = _conn()
    c.execute("INSERT OR IGNORE INTO edges VALUES(?,?,?,?)",
              (from_id, to_id, type_, time.time()))
    c.commit()
    c.close()


def all_nodes():
    c = _conn()
    rows = c.execute(
        "SELECT node_id,parent,type,title,content,evidence,status,branch,doubt "
        "FROM nodes").fetchall()
    c.close()
    return [{"node_id": r[0], "parent": r[1], "type": r[2], "title": r[3],
             "content": r[4], "evidence": json.loads(r[5] or "[]"),
             "status": r[6], "branch": r[7], "doubt": r[8]} for r in rows]


def edges_of(node_id):
    c = _conn()
    rows = c.execute(
        "SELECT from_id,to_id,type FROM edges WHERE from_id=? OR to_id=?",
        (node_id, node_id)).fetchall()
    c.close()
    return rows


def stats():
    c = _conn()
    n = c.execute("SELECT COUNT(*) FROM nodes").fetchone()[0]
    e = c.execute("SELECT COUNT(*) FROM edges").fetchone()[0]
    by = dict(c.execute("SELECT type, COUNT(*) FROM nodes GROUP BY type").fetchall())
    c.close()
    return {"nodes": n, "edges": e, "by_type": by}
