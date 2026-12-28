# -*- coding: utf-8 -*-
"""主模型工具手(决策#45): search_memory / mark_topic_shift / correct_memory。
铁律: 只读或追加; correct_memory作废不删除(status='已推翻', 留库可审计, 不入检索)。
"""
import json
import os
import sqlite3
import time

from core import graph_retriever as gr
from core import graph_store
from core.memory_store import DB

MARKS_F = DB + ".topic_marks.jsonl"  # 随库走(双库铁律: 实验库的标记不混进生产)
TOOL_GATE = 0.42  # 深查门槛: 低于此明牌"无相关记忆"(决策#45修复①: 防把垃圾返回当记录)


def search_memory(q, top_k=5):
    """深查蒸馏层: 命中带相似度分数; 全员低于门槛则明说无记忆——严禁模型假装记得。"""
    if gr._nodes is None:
        gr._load()
    if not gr._nodes:
        return "无相关记忆(记忆库还是空的)——他从未说过此事, 严禁声称记得"
    qv = gr._model.encode([q], normalize_embeddings=True)
    sims = gr._vecs @ qv[0]
    order = sims.argsort()[::-1][:top_k]
    hits = [(float(sims[i]), gr._nodes[int(i)]) for i in order if sims[i] >= TOOL_GATE]
    if not hits:
        return ("无相关记忆(最高相似度%.2f<%.2f)——他从未说过此事, 严禁声称记得"
                % (float(sims[order[0]]), TOOL_GATE))
    return chr(10).join("(%.2f) %s" % (s, n["content"][:200]) for s, n in hits)


def mark_topic_shift(reason=""):
    """打话题切换标记: 只追加标记文件, 供后台消化分段用。不动上下文, 不动记忆。"""
    os.makedirs(os.path.dirname(MARKS_F), exist_ok=True)
    with open(MARKS_F, "a", encoding="utf-8") as f:
        f.write(json.dumps({"ts": time.time(), "reason": reason[:120]},
                           ensure_ascii=False) + chr(10))
    return "已标记话题切换, 后台消化会据此分段"


def _supersede(node_id):
    c = sqlite3.connect(DB)
    c.execute("UPDATE nodes SET status='已推翻' WHERE node_id=?", (node_id,))
    c.commit()
    c.close()


def correct_memory(wrong, correction):
    """纠错: 幂等(修正已在库则跳过, 决策#45修复②) → 最相似节点作废 → 追加修正节点 → 重载索引。"""
    if correction and correction[:12]:
        for n in graph_store.all_nodes():
            if n["status"] != "已推翻" and correction[:12] in n["content"]:
                return "该修正已在记忆中, 无需重复纠正"
    if gr._nodes is None:
        gr._load()
    killed = None
    # 决策#58: 态度/策略也纳入可作废范围(它们是扁平叶子, 杀了不伤树)——
    # 此前只杀事实型, 他纠正一条态度时旧态度纹丝不动下次还召回(e2e实测P3)
    FACT_TYPES = ("gist", "curve", "insight", "dive", "golden", "attitude", "strategy")
    cands = [(i, n) for i, n in enumerate(gr._nodes or []) if n["type"] in FACT_TYPES]
    killed_type = None
    killed_parent = None
    if cands:
        qv = gr._model.encode([wrong or correction], normalize_embeddings=True)
        sims = gr._vecs @ qv[0]
        i, _n = max(cands, key=lambda p: float(sims[p[0]]))
        if float(sims[i]) >= TOOL_GATE:
            killed = gr._nodes[int(i)]["node_id"]
            killed_type = gr._nodes[int(i)]["type"]
            killed_parent = gr._nodes[int(i)]["parent"]
            _supersede(killed)
            # 级联: 被杀的是态度时, 从它推导的策略一并退役(失去依据)
            if killed_type == "attitude":
                import sqlite3 as _sq
                from core.memory_store import DB as _DB
                _con = _sq.connect(_DB)
                kids = [r[0] for r in _con.execute(
                    "SELECT from_id FROM edges WHERE type='evidence' AND to_id=?",
                    (killed,))]
                for kid in kids:
                    _con.execute(
                        "UPDATE nodes SET status='已修订' WHERE node_id=? "
                        "AND type='strategy' AND status NOT IN ('已修订','已推翻')",
                        (kid,))
                _con.commit()
                _con.close()
    nid = "fix_%d" % int(time.time() * 1000)
    graph_store.add_node(nid, "insight",
                         "[修正] %s(更正: %s)" % (correction[:150], (wrong or "")[:60]),
                         title="纠错", status="确立",
                         parent=killed_parent)  # 决策#58: 挂到被杀节点的父级, 不再游离
    gr.reload_index()
    return "已纠正: %s(旧节点%s已作废)" % (correction[:50], killed or "无匹配项")


DECIDE_PROMPT = (
    "你在回答前可先用工具, 根据对话判断这一轮:\n"
    '{"tool":"none"} 直接回答(默认, 大多数时候)\n'
    '{"tool":"search_memory","q":"检索词"} 旧记忆里可能有相关内容而注入的记忆不够时\n'
    '{"tool":"mark_topic_shift","reason":"一句话"} 他明显切换了话题(只打标记, 你照常回答)\n'
    '{"tool":"correct_memory","wrong":"记错的内容","correction":"正确内容"} 他纠正了记忆里的错误时\n'
    "无论选哪个工具(包括none), 都必须同时给出联想改写、语用分层和检索菜单:\n"
    '"recall":["把他的新消息改写成的书面检索语句, 1-2条"], "pole":"感受|反思|事件|任务",\n'
    '"layers":["事实|态度|观察|原话 中选1-2类, 或 任意"]\n'
    "pole定义: 感受=情绪状态倾倒; 反思=抽象问题/意义/判断/该不该; "
    "事件=叙述具体发生的事或进展; 任务=要工具/技术/文稿等具体产出。\n"
    "layers菜单=这题该翻哪类记忆: 事实=发生过的具体事; 态度=他自己的立场原则(问'该不该/怎么想/怎么面对'必选); "
    "观察=系统对他的推论(问'我有什么变化/我是不是总这样'必选); 原话=他的原句(倒情绪时有用); 任意=不挑。\n"
    "改写要领: 口语翻书面; 代称翻实体(她/那个谁->小雨, 那家公司->具体公司名, "
    "以对话和记忆里的实际所指为准, 猜不出就保留原词); 保留他真正在问的东西。\n"
    "例: '你说我要不要回她消息啊' -> '他在亲密关系中犹豫是否主动给小雨发消息'\n"
    "若本轮是全新话题、与任何历史无关, recall给空list。\n"
    "但注意: 抽象问题/元问题(如'我该怎么面对''我有什么变化''我是不是总这样')不是新话题——\n"
    "他这个人就是你最大的话题, 这类问题最该改写(指向他的模式/态度/历史轨迹), 严禁交白卷。\n"
    "最多连用3次工具。\n最近对话:\n%s\n本轮注入的记忆:\n%s\n他的新消息: %s\n"
    "已执行工具结果: %s\n只输出JSON。"
)

EVIDENCE_RULE = ("【铁律】反驳、质疑或引用他的过去时, 只许使用有记录的事实"
                 "(本轮注入的记忆/工具返回/对话原文), 严禁编造证据。")


def run_tool(dec):
    """执行一个工具决策, 返回结果文本。未知工具返回none语义。"""
    tl = dec.get("tool", "none")
    if tl == "search_memory":
        return search_memory(dec.get("q", ""))
    if tl == "mark_topic_shift":
        return mark_topic_shift(dec.get("reason", ""))
    if tl == "correct_memory":
        return correct_memory(dec.get("wrong", ""), dec.get("correction", ""))
    return None
