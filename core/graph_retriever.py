# -*- coding: utf-8 -*-
"""图检索: 问句 -> 节点坐标(主题×深度唯一映射)。
单锚点=单轨; 两个高分锚点落在不同主分支=跨域, 触发双轨+推演模式。
"""
import os

import numpy as np

os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from core import graph_store

SIM_FLOOR_NODE = 0.48   # 注入地板(0.45时"晚饭吃什么"擦边命中情感深潜, 2026-12-04)
TOP_NODES = 8
CROSS_FLOOR = 0.42      # 跨域回填池的预筛线(低于此分不进入任何考虑)
GATE = 0.58             # 相关性闸: 最高相似度低于此值=新话题, 禁止硬凑坐标(D1健身实测事故)
DOMAIN_TH = 0.40        # 树根聚类阈值: 30棵树自动分成语义大域(实测分出纯情绪域/行动域/自省域)
ANCHOR_MIN = 0.55       # 高分锚点的绝对下限
ANCHOR_BAND = 0.08      # 锚点带宽度: 与最高分差距在此范围内都算锚点
                        # (用户原始规格: 两个高分锚点落在不同大域=跨域;
                        #  曾按域总权重判定, 情绪域票仓稀释10.3%永远凑不够阈值, B1实测)

RERANK = os.environ.get("CAREER_RERANK", "1") == "1"   # 精排层(决策#51): 粗排候选过重排模型
RERANK_POOL = 30        # 进精排的候选数(向量粗排先缩圈)
EDGE_HOP = os.environ.get("CAREER_EDGE_HOP", "1") == "1"  # 顺边两跳: 命中事实的态度/观察进候选
RERANK_KEEP_MIN = 0.35  # 精排sigmoid分下限: 低于此即使向量分高也不注入

_reranker = None
_texts = []             # 与_vecs对齐的节点文本(精排复用同一形态)
_fact_to_abs = {}       # 顺边两跳: 事实node_id -> [态度/观察node_id](evidence边反向)

_model = None
_vecs = None
_nodes = None
_dom_of = {}      # node_idx -> 语义大域id(由树根向量聚类自动生成, 不写死)
_dom_roots = {}   # 域id -> [成员树根id]
_era = {}         # node_id -> 记忆时段标签
_era_end = {}     # node_id -> 证据最大时间戳(证据轮的时间范围), 防"旧状态当现在"(决策#36)

# D5同频(输入抽象层级): 按语言范畴模型(LCM, Semin & Fiedler 1991)的四级抽象谱
# 分四极锚点群, 输入向量对四极各算相似度得到坐标向量, argmax定层(决策#37修订v2)。
# 维度定义有文献依据, 不再是拍脑袋两极; 极数可扩, 每极=一组示例句, 用户可增删。
_POLES = {
    "感受": ["好累", "好烦", "心里堵得慌", "迷茫", "不知道怎么办", "感觉很焦虑",
             "最近状态不好", "心里有点乱", "情绪很低落", "感觉有点空虚"],
    "反思": ["我该不该离职", "人生的意义是什么", "我是个什么样的人",
             "谈恋爱和找工作是不是很像", "未来的方向在哪里", "我这样选择对不对",
             "为什么我总是焦虑", "安全感到底是什么", "我的性格是不是有缺陷",
             "怎样才算成长"],
    "事件": ["他今天没回我消息", "老板又改需求了", "昨天面试完了",
             "上周我们又吵架了", "今天项目评审被怼了", "我妈又打电话催了",
             "同事抢了我的功劳", "房东说要涨租", "面试官问了三道难题",
             "今天加班到十点"],
    "任务": ["LangGraph里checkpointer和store怎么分工", "这段代码为什么报错",
             "帮我看看这个SQL怎么写", "明天面试自我介绍怎么说",
             "这个接口返回404怎么排查", "Redis的zset底层是什么结构",
             "这个方案的技术选型合理吗", "帮我写一段项目描述",
             "Python的GIL是什么", "这份简历的项目经历怎么改"],
}
_pole_v = {}      # 极名 -> 锚点均值向量


def _era_label(ev, ts_map):
    """证据轮时间范围 -> 'MM-DD' 或 'MM-DD~MM-DD'。无证据=None。"""
    if not ev:
        return None
    ts = [ts_map[i] for i in ev if i in ts_map and ts_map[i]]
    if not ts:
        return None
    import datetime
    f = lambda t: datetime.datetime.fromtimestamp(t).strftime("%m-%d")
    a, b = f(min(ts)), f(max(ts))
    return a if a == b else "%s~%s" % (a, b)


def _load():
    global _model, _vecs, _nodes, _era
    from sentence_transformers import SentenceTransformer
    if _model is None:
        _model = SentenceTransformer("BAAI/bge-m3")
    all_n = graph_store.all_nodes()
    by_id = {n["node_id"]: n for n in all_n}

    def _root_of(n):
        """沿parent链走到根(决策#56): 菜单按家谱认层, 不认类型标签。"""
        seen = set()
        while n and n.get("type") != "root":
            pid = n.get("parent")
            if not pid or pid in seen or pid not in by_id:
                return None
            seen.add(pid)
            n = by_id[pid]
        return n["node_id"] if n else None

    global _node_root, _fact_roots
    _node_root = {n["node_id"]: _root_of(n) for n in all_n}
    _fact_roots = ({n["node_id"] for n in all_n if n["type"] == "root"}
                   - {"a_root", "o_root", "s_root"})  # s_root=策略层(决策#57), 不算事实树
    nodes = [n for n in all_n
             if n["type"] in ("root", "branch", "gist", "curve", "insight", "dive", "golden",
                              "attitude", "observation")  # 三层结构(决策#50): 态度/观察层参与全局检索
             and n["status"] not in ("已修订", "已推翻", "候选")  # 候选=冷宫(决策#58), 印证前不检索
             and n["node_id"] != "s_root"]  # 策略层不走全局检索, 走retrieve_strategies专属通道
    # 已修订/已推翻节点不入检索(历史留库可审计, 决策#34/B路线, #45纠错作废)
    import sqlite3 as _sq
    from core.memory_store import DB as _DB
    _con = _sq.connect(_DB)
    try:
        ts_map = {r[0]: r[1] for r in _con.execute("SELECT id, ts FROM raw_turns")}
    finally:
        _con.close()
    _era = {n["node_id"]: _era_label(n.get("evidence"), ts_map) for n in all_n}
    global _era_end
    _era_end = {}  # node_id -> 证据最大时间戳(决策#58: 旧事件撞新话题时明牌)
    for n in all_n:
        ev_ts = [ts_map[i] for i in (n.get("evidence") or []) if i in ts_map]
        if ev_ts:
            _era_end[n["node_id"]] = max(ev_ts)
    global _pole_v
    _pole_v = {k: _model.encode(v, normalize_embeddings=True).mean(axis=0)
               for k, v in _POLES.items()}
    texts = []
    for n in nodes:
        if n["type"] == "dive":
            # 深潜节点: 向量=父分支要义+标题(抽象锚定), 字面事件词不参与配对——
            # 否则"漂亮饭"会把向量拽向"饭","晚饭吃什么"都能命中(2026-12-04用户实测事故)
            p = by_id.get(n["parent"]) or {}
            base = ((p.get("title") or "") + " " + (p.get("content") or ""))
            texts.append((base + " || 事件: " + (n["title"] or ""))[:500])
        elif n["type"] == "golden":
            # 金句节点: 向量=树根本质+原话(半抽象锚定)——纯字面时"猫咪"比喻壳会被
            # 养猫问题拖走(C2实测事故); 原话仍占一半, 用原话找金句依然能中(2026-12-04)
            p = by_id.get(n["parent"]) or {}
            base = ((p.get("title") or "") + " " + (p.get("content") or ""))
            texts.append((base + " || 金句: " + n["content"])[:500])
        else:
            texts.append(((n["title"] or "") + " " + n["content"])[:500])
    if texts:
        _vecs = _model.encode(texts, normalize_embeddings=True)
    else:
        _vecs = np.zeros((0, 1024))
    _nodes = nodes
    global _texts, _fact_to_abs
    _texts = texts
    # 证据边反向索引(顺边两跳): edges是 态度/观察 -> 事实, 检索要能 事实 -> 态度/观察
    try:
        _fact_to_abs = {}
        _c2 = _sq.connect(_DB)
        try:
            for f, t in _c2.execute(
                    "SELECT from_id, to_id FROM edges WHERE type='evidence'"):
                _fact_to_abs.setdefault(t, []).append(f)
        finally:
            _c2.close()
    except Exception:
        _fact_to_abs = {}
    _cluster_domains()


def _get_reranker():
    """精排模型(bge-reranker): 交叉对照'问题vs候选', 判相关性而非相似性(决策#51)。
    加载失败(模型未下载等)返回None, 整条精排层静默跳过, 退回纯向量。"""
    global _reranker
    if _reranker is None:
        try:
            from sentence_transformers import CrossEncoder
            _reranker = CrossEncoder("BAAI/bge-reranker-v2-m3")
        except Exception:
            _reranker = False  # 不再反复尝试
    return _reranker or None


def _cluster_domains():
    """语义大域: 对树根向量聚类(不写死taxonomy, 新树入库自动归域)。
    起因: 按树根判跨域时, 情绪大超簇9棵树票数天然分散, 永远凑不够阈值,
    B1实测情绪侧0.61~0.63高分却零注入(2026-12-04)。
    """
    global _dom_of, _dom_roots
    _dom_of, _dom_roots = {}, {}
    if not _nodes:
        return
    from sklearn.cluster import AgglomerativeClustering
    root_idx = [i for i, n in enumerate(_nodes) if n["type"] == "root"]
    pos = {n["node_id"]: i for i, n in enumerate(_nodes)}
    if len(root_idx) >= 2:
        lab = AgglomerativeClustering(n_clusters=None, metric="cosine",
                                      linkage="average",
                                      distance_threshold=DOMAIN_TH).fit_predict(
                                          _vecs[root_idx])
    else:
        lab = np.zeros(len(root_idx), dtype=int)
    dom_of_root = {}
    for i, d in zip(root_idx, lab):
        dom_of_root[_nodes[i]["node_id"]] = int(d)
        _dom_roots.setdefault(int(d), []).append(_nodes[i]["node_id"])
    for i, n in enumerate(_nodes):
        root = n["branch"].split("/")[0]
        _dom_of[i] = dom_of_root.get(root, -1)


def reload_index():
    global _nodes, _strat_nodes
    _nodes = None
    _strat_nodes = None


# ── 策略层(决策#57): 由他的态度推导的AI行为指令, 专属通道注入, 不进全局检索 ──
_strat_nodes = None   # type=strategy 的节点缓存
_strat_vecs = None
STRAT_FLOOR = 0.45    # 策略单条召回地板(行为准则宜宽不宜漏)
STRAT_GATE = 0.55     # 策略块相关性闸(实测: 正题最低0.586, 无关对照0.490)
STRAT_TOP = 5


def _load_strategies():
    global _strat_nodes, _strat_vecs
    if _strat_nodes is not None:
        return
    if _nodes is None:
        _load()
    sn = [n for n in graph_store.all_nodes()
          if n["type"] == "strategy" and n["status"] not in ("已修订", "已推翻")]
    _strat_nodes = sn
    if sn:
        _strat_vecs = _model.encode([n["content"][:500] for n in sn],
                                    normalize_embeddings=True)
    else:
        _strat_vecs = np.zeros((0, 1024))


def retrieve_strategies(query, extra_queries=None, floor=STRAT_FLOOR, top_k=STRAT_TOP):
    """策略层专属检索(决策#57): 返回(注入块文本, 命中策略list)。
    策略=给AI的行为指令(由他的态度推导), 与他的态度分家: 显式标注'这是对你的指令'。
    决策#51移植: extra_queries(裁判改写的书面检索词)与原句max-merge——
    口语问句查书面策略语域差漏召回(实测'哄她的话'漏亲密表达策略, 52%→77%)。
    相关性闸: 合并top<STRAT_GATE时整块不注入(无关话题不吃策略)。"""
    _load_strategies()
    if not _strat_nodes:
        return "", []
    qs = [query] + [q for q in (extra_queries or []) if q and q.strip()][:3]
    qvs = _model.encode(qs, normalize_embeddings=True)
    sims = np.max(_strat_vecs @ qvs.T, axis=1) if len(qs) > 1 else _strat_vecs @ qvs[0]
    if float(sims.max()) < STRAT_GATE:
        return "", []
    order = sims.argsort()[::-1][:top_k]
    hits = [(int(i), float(sims[i])) for i in order if sims[i] >= floor]
    if not hits:
        return "", []
    # 依据边: 策略 -> 态度(evidence), 让模型知道每条策略出自他的哪条态度
    src = {}
    import sqlite3 as _sq
    from core.memory_store import DB as _DB
    _con = _sq.connect(_DB)
    try:
        for fid, tid in _con.execute(
                "SELECT from_id, to_id FROM edges WHERE type='evidence'"):
            if fid.startswith("s_root/"):
                src.setdefault(fid, tid)
    finally:
        _con.close()
    lines = ["【你的应对策略·以下是对你(AI)的行为指令, 从他的态度推导而来, 你应当执行;"
             "区别于上面'他的态度'——态度是他的立场(帮你理解他), 策略是你的行动准则。"
             "他有权否决任何一条, 被否决的不会再出现。】"]
    coords = []
    for i, s in hits:
        n = _strat_nodes[i]
        basis = src.get(n["node_id"], "")
        basis_s = " (依据他的态度%s)" % basis if basis else ""
        st = {"假设": "【假设】", "存疑": "【存疑】"}.get(n["status"], "")
        lines.append("- [%s·相似度%.2f]%s %s%s" % (
            n["node_id"], s, st, n["content"], basis_s))
        coords.append({"node_id": n["node_id"], "type": "strategy",
                       "sim": round(s, 2), "preview": n["content"][:40]})
    return chr(10).join(lines), coords


def _embed_text(n):
    """节点注入时的文本形态(带深度坐标标记)。"""
    return n["content"]


_D5_LINES = {  # 无记忆命中时的独立D5姿态行(同频指令不依赖记忆, 决策#41)
    "感受": "他此刻在感受层说话——同频是第一指令: 回答必须短、落在感受层, "
            "不列清单、不加小标题、不总结陈词, 用一两个问句轻轻递出, 像人说话。",
    "反思": "他在抽象层追问(意义/判断/模式): 回应也抽象——呈现2~3个互相竞争的解读, "
            "用'可能/也许'口吻, 不给行动清单, 结尾把判断权还给他。",
    "事件": "他在讲具体发生的事: 先接住事实再回应, 别上升成抽象大道理。",
    "任务": "他在要工具/技术/文稿: 直接给干货, 别谈感受别谈模式。",
}

_ROUTER_PROMPT = ('判断这句话属于哪一类, 只输出一个词(感受|反思|事件|任务)。'
                  '感受=情绪状态倾倒; 反思=抽象问题/意义/判断/该不该; '
                  '事件=叙述具体发生的事或进展; 任务=要工具/技术/文稿等具体产出。句子: %s')


def _route_pole(query):
    """D5路由(决策#40): 主判官=LLM(分类"他说这话在干什么"是语用判断, 向量原理上够不着,
    实测45%封顶); 兜底=向量argmax, 只配当软提示不得压制回答。
    返回 (档位, 来源'llm'|'vec', 四极相似度dict)"""
    sims = {}
    if _pole_v:
        qv = _model.encode([query], normalize_embeddings=True)[0]
        sims = {k: float(qv @ v) for k, v in _pole_v.items()}
    try:
        from core import gateway
        out = gateway.chat([{"role": "user", "content": _ROUTER_PROMPT % query}],
                           temperature=0, max_tokens=1024, timeout=15)
        out = out.strip().replace("。", "")
        if out in _POLES:
            return out, "llm", sims
    except Exception:
        pass
    return (max(sims, key=sims.get) if sims else "事件"), "vec", sims


def _posture(top_sim, hits, weights, cross, query="", pole_override=None):
    """形状签名 -> 回应姿态(连续坐标驱动, 替代题型路由)。
    D2集中度=第一名权重: 集中=记忆有定论, 分散=呈现多解读(镜像记忆的不确定性);
    D4共鸣深度=命中节点深度加权平均: 模式层谈模式, 事件层引原话给方案。(决策#33)
    D5同频=输入抽象层级(决策#37): 按LCM四级抽象谱, 输入向量对"感受/反思/事件/任务"
    四极锚点群各算余弦相似度得坐标向量, argmax定层——维度定义有文献依据(LCM),
    非拍脑袋两极, 极数可扩。感受层压掉事件引用与定论档: 他说"好累"时记忆只是线索。
    """
    # D5(决策#40): LLM主判官路由, 向量只做兜底
    # 决策#51: DECIDE调用已顺带判好pole时直接用, 省一次云端往返(2.4s/轮)
    pole, pole_sims, pole_src = "事件", {}, "none"
    if pole_override in _POLES:
        pole, pole_src = pole_override, "llm"
    elif query:
        pole, pole_src, pole_sims = _route_pole(query)
    depth_map = {"root": 0, "branch": 1, "gist": 2, "curve": 2,
                 "insight": 2, "dive": 3, "golden": 3}
    d4 = sum(depth_map.get(n["type"], 2) * w for (n, s), w in zip(hits, weights))
    d2 = max(weights)
    parts = ["【回应姿态·由记忆形状自动计算, 严格执行, 不要用默认风格覆盖】"
             "记忆沉淀度%.2f。" % top_sim]
    if pole == "感受" and pole_src == "llm":
        parts.append("他此刻在感受层说话(LCM判定:感受/反思/事件/任务=%.2f/%.2f/%.2f/%.2f)"
                     "——同频是第一指令: 你的回答必须短、落在感受与模式层, "
                     "把记忆抽象成模式再说, 严禁点名旧事件细节/公司名/日期, "
                     "不列清单、不加小标题、不总结陈词; 可以拿记忆里的模式猜他现在怎么了, "
                     "用一两个问句轻轻递出, 像人说话。" % tuple(
                         pole_sims.get(k, 0.0) for k in ("感受", "反思", "事件", "任务")))
        if cross:
            parts.append("材料横跨多个领域, 但只抽象成感受层的话, 别摊开。")
        return "".join(parts)
    if pole == "反思" and pole_src == "llm":
        parts.append("他在抽象层追问(意义/判断/模式层面): 回应也抽象——谈模式与机制, "
                     "呈现2~3个互相竞争的解读, 各自引坐标支撑, 用'可能/也许'口吻, "
                     "不堆事件细节, 不给行动清单, 结尾把判断权还给他。")
        if cross:
            parts.append("这是跨域问题: 各域材料都要用上。")
        return "".join(parts)
    if pole_src == "vec":
        parts.append("(D5兜底: 云端判官暂不可用, 向量粗判为'%s'层, 此判定准确率有限仅作参考"
                     "——若他明确要产出或问具体事, 以满足为准, 严禁用此判定压制具体回答。)" % pole)
    elif pole == "任务":
        parts.append("他在要工具/技术/文稿: 直接给干货, 别谈感受别谈模式。")
    else:
        parts.append("他在讲具体发生的事: 先接住事实再回应, 别上升成抽象大道理。")
    if d4 <= 2.0:
        parts.append("共鸣在模式层(树根/要义/洞察): 谈模式与机制, 不要堆事件细节。")
    elif d4 >= 2.4:
        parts.append("共鸣在事件层(深潜/金句): 多引他的原话和具体事件, 少谈抽象模式。")
    else:
        parts.append("共鸣横跨模式层与事件层: 两者结合着谈。")
    if d2 >= 0.30:  # 阈值0.30: 均匀分布约10-12%, 30%=单一锚点占3倍注意(A5实测34%被0.35卡掉)
        parts.append("命中集中: 他的记忆对此有定论, 你可以给明确判断和方案。")
    else:
        parts.append("命中分散: 他的记忆对此没有定案——呈现2~3个互相竞争的解读, "
                     "各自引用坐标材料支撑, 说明各自在什么情况下成立, "
                     "用'可能/也许'口吻不用'就是/本质是', 不给行动清单, "
                     "结尾把判断权还给他(提一个能区分这些解读的反问)。")
    if cross:
        parts.append("这是跨域问题: 各域材料都要用上。")
    return "".join(parts)


_LAYER_GROUPS = {"事实": ("root", "branch", "gist", "curve", "dive"),
                 "态度": ("attitude",), "观察": ("observation",),
                 "原话": ("golden",)}


def _node_in_layer(n, layer):
    """裁判菜单的层判定(决策#56): 态度/观察按家谱(挂在a_root/o_root树下都算),
    不再只认attitude/observation标签——消化长在a_root下的31条insight曾因此隐形。
    事实=事实树子树或事实型节点; 原话=golden。"""
    r = _node_root.get(n["node_id"])
    if layer == "态度":
        return r == "a_root" or n["type"] == "attitude"
    if layer == "观察":
        return r == "o_root" or n["type"] == "observation"
    if layer == "事实":
        return r in _fact_roots or n["type"] in _LAYER_GROUPS["事实"]
    if layer == "原话":
        return n["type"] == "golden"
    return False


def retrieve_nodes(query, floor=SIM_FLOOR_NODE, top_k=TOP_NODES,
                   extra_queries=None, pole=None, layers=None):
    """返回 (注入块文本, 命中坐标list, 是否跨域)。
    顺序: 相关性闸 -> 跨域判定(原始分, 先判定后删减) -> 注入集(过地板) -> 跨域回填。
    extra_queries(决策#51): 主模型改写出的书面检索词, 与原句做max-merge——
    口语原句查口语金句, 书面改写查书面节点, 哪个强算哪个, 语域差不再漏召回。
    """
    if _nodes is None:
        _load()
    if not _nodes:
        return "", [], False
    qs = [query] + [q for q in (extra_queries or []) if q and q.strip()][:3]
    qvs = _model.encode(qs, normalize_embeddings=True)
    sims = np.max(_vecs @ qvs.T, axis=1) if len(qs) > 1 else _vecs @ qvs[0]
    order = sims.argsort()[::-1]

    # 修法3·相关性闸: 最高分都不够就明牌"没货", 不硬凑(D1健身曾注入7条0.5垃圾)
    top_sim = float(sims[order[0]])
    if top_sim < GATE:
        # 无记忆也要给D5同频姿态(决策#41): 同频是对输入的回应方式, 不依赖记忆
        if pole in _POLES:
            pole_src = "llm"
        else:
            pole, pole_src, _ = _route_pole(query)
        if pole_src == "llm":
            d5 = chr(10) + _D5_LINES[pole]
        else:
            d5 = (chr(10) + "(D5兜底: 云端判官暂不可用, 向量粗判为'%s'层, 仅作参考"
                  "——若他明确要产出或问具体事, 以满足为准。)" % pole)
        return ("【无强相关记忆坐标】此问在他的记忆图谱中没有足够沉淀"
                "(最高相似度%.2f<%.2f)。你对他的相关记忆是零。按全新话题对待: "
                "严禁声称记得他的任何偏好、经历或原话, 严禁引用坐标编号, "
                "不要强行联想旧记忆。需要他的信息就直接问他。"
                % (top_sim, GATE)) + d5, [], False

    import math

    # 修法1·跨域判定(锚点带制, 回归用户原始规格): 与最高分差距≤0.08的高分锚点,
    # 看它们落在几个语义大域。不按域总权重投票——票仓稀释会让多树的域永远输(B1实测:
    # 情绪域0.63的高分节点被16个求职节点的人均票数淹没, 总权重只有10.3%)
    anchor_th = max(ANCHOR_MIN, top_sim - ANCHOR_BAND)
    anchor_doms = []
    for i in order:
        if sims[i] < anchor_th:
            break
        d = _dom_of.get(int(i), -1)
        if d >= 0 and d not in anchor_doms:
            anchor_doms.append(d)
    cross = len(anchor_doms) >= 2
    cross_doms = anchor_doms

    # 回填池: 预筛线以上的节点(跨域弱轨从这里补代表)
    pre = [(int(i), float(sims[i])) for i in order if sims[i] >= CROSS_FLOOR][:48]

    # 顺边两跳(决策#51): 粗排命中的事实的态度/观察也进候选——
    # "该不该用看不懂的工具"直接命中态度少, 但命中黑盒抗拒的事实时, 它的态度顺边上来
    rr_scores = {}  # node_id -> 精排sigmoid分(有精排时才有)
    if EDGE_HOP and _fact_to_abs:
        idx_all = {n["node_id"]: i for i, n in enumerate(_nodes)}
        seen = {i for i, _ in pre}
        for i, s in list(pre)[:15]:
            for aid in _fact_to_abs.get(_nodes[i]["node_id"], []):
                ai = idx_all.get(aid)
                if ai is not None and ai not in seen:
                    pre.append((ai, float(sims[ai])))
                    seen.add(ai)

    # 精排(决策#51): 重排模型逐对精读候选, 按"答不答得上这个问题"重排——
    # 口语金句不再靠字面风格霸榜, 书面态度不再因语域差沉底
    rr = _get_reranker() if RERANK else None
    pool = pre[:RERANK_POOL] if len(pre) > RERANK_POOL else pre
    if rr and len(pool) > top_k:
        try:
            import math as _m
            pairs = [[query, _texts[i][:400]] for i, _ in pool]
            logits = rr.predict(pairs)
            order2 = sorted(range(len(pool)), key=lambda k: -logits[k])
            pool = [pool[k] for k in order2]
            rr_scores = {_nodes[pool[k][0]]["node_id"]:
                         1.0 / (1.0 + _m.exp(-float(logits[k])))
                         for k in range(len(pool))}
        except Exception:
            rr_scores = {}

    # 注入集: 有精排按精排序+及格线, 无精排按向量过地板(原行为)
    hits = []
    if rr_scores:
        # 裁判菜单(决策#53+#56): 主模型点单"这题要哪类记忆", 菜单类保底2席——
        # 判断在模型(它看得见问题), 执行在代码(只按菜单装盘);
        # 层归属按家谱(子树)判定, 不再只认类型标签
        if layers:
            reserved = 0
            for i, s in pool:
                if reserved >= 2:
                    break
                n = _nodes[i]
                if (any(_node_in_layer(n, l) for l in layers)
                        and rr_scores.get(n["node_id"], 0) >= RERANK_KEEP_MIN):
                    hits.append((n, float(s)))
                    reserved += 1
        for i, s in pool:
            if len(hits) >= top_k:
                break
            nid = _nodes[i]["node_id"]
            if rr_scores.get(nid, 0) < RERANK_KEEP_MIN:
                continue
            if any(h[0]["node_id"] == nid for h in hits):
                continue
            hits.append((_nodes[i], float(s)))
    else:
        for i in order:
            if sims[i] < floor or len(hits) >= top_k:
                break
            hits.append((_nodes[int(i)], float(sims[i])))

    # 跨域回填: 每个跨域大域至少2个代表(允许低于地板但不低于预筛线)——
    # 否则高分域挤满top_k名额, 弱域零注入(B1情绪侧0.63被8个求职节点挤掉的实测事故)
    if cross:
        idx_of = {n["node_id"]: i for i, n in enumerate(_nodes)}
        for d in cross_doms:
            have = sum(1 for n, s in hits
                       if _dom_of.get(idx_of[n["node_id"]], -1) == d)
            for i, s in pre:
                if have >= 2:
                    break
                n = _nodes[i]
                if (_dom_of.get(i, -1) == d
                        and all(n["node_id"] != h[0]["node_id"] for h in hits)):
                    hits.append((n, s))
                    have += 1

    # 软分布: 坐标=权重混合(连续值), 不是离散的"选中某个节点"
    if rr_scores:
        raw_w = [rr_scores.get(n["node_id"], 0.01) for n, s in hits]  # 精排分直接当权重
    else:
        raw_w = [math.exp((s - floor) / 0.05) for n, s in hits]
    tot = sum(raw_w)
    weights = [w / tot for w in raw_w]

    idx_of = {n["node_id"]: i for i, n in enumerate(_nodes)}
    by_branch = {}
    branch_w = {}
    for (n, s), w in zip(hits, weights):
        root = n["branch"].split("/")[0]
        by_branch.setdefault(root, []).append((n, s, w))
        branch_w[root] = branch_w.get(root, 0) + w
    hit_dom_w = {}
    for (n, s), w in zip(hits, weights):
        d = _dom_of.get(idx_of[n["node_id"]], -1)
        hit_dom_w[d] = hit_dom_w.get(d, 0) + w

    lines = [_posture(top_sim, hits, weights, cross, query, pole_override=pole),
             "【图谱坐标·命中%d个语义域·%d棵树】域权重:%s;" % (
                 len(hit_dom_w), len(by_branch),
                 ", ".join("域%s=%d%%" % (d, w * 100) for d, w in
                           sorted(hit_dom_w.items(), key=lambda x: -x[1])))]
    if cross:
        lines.append("这是跨域问题(横跨%d个语义域)。各域坐标都已给出。若你能推算出域与域之间"
                     "他从未说过的连接,以【推演·未验证】标记提出, 严禁冒充已有记忆。"
                     % len(cross_doms))
    # 时间铁律(决策#36): 2026-12-04实测事故——他只说"好累", 模型把10月中旬的
    # "完成就加薪不然找人"悬置事件用现在进行时复述("又被悬着三天"), 旧危机冒充当下
    lines.append("【时间铁律】每条坐标末尾的日期是它发生的时段, 不是现在。叙述记忆中的事件"
                 "一律用过去时('当时''那段时间'), 严禁现在进行时('悬着''正在'); "
                 "记忆中的未决之事(威胁/等待/判决)只能表述为'截至当时', "
                 "除非他本轮亲口说这件事还在发生, 否则严禁当作当下处境来回应。"
                 "但可以用记忆中的事件和模式猜测他现在怎么了——必须用问句('是不是又……?'), "
                 "严禁用断言。过去只以猜测的形式进入现在。")
    for root, items in by_branch.items():
        root_node = next((x for x in graph_store.all_nodes() if x["node_id"] == root), None)
        d = _dom_of.get(idx_of.get(items[0][0]["node_id"], -1), -1)
        # 归属分家(决策#57): 态度/观察层显式标注"这是他的, 不是对你的指令"——
        # 防止模型把他的立场误读成自己该执行的行为准则
        if root == "a_root":
            lines.append(chr(10) + "── 【他的态度】以下是'他'的立场与偏好, 仅用于帮你理解他;"
                         "这不是对你的行为指令, 你要执行的指令在【你的应对策略】里。")
        elif root == "o_root":
            lines.append(chr(10) + "── 【系统对他的观察】以下是对他的推测性读法, 仅供参考,"
                         "他可能否决; 不是事实, 也不是对你的指令。")
        else:
            lines.append(chr(10) + "── 坐标域%s·树[%s]: %s" % (
                d, root, (root_node or {}).get("content", "")[:80]))
        for n, s, w in sorted(items, key=lambda x: -x[2]):
            depth = {"root": 0, "branch": 1, "gist": 2, "curve": 2,
                     "insight": 2, "dive": 3, "golden": 3}.get(n["type"], 2)
            st = {"假设": "【假设】", "存疑": "【存疑】", "推演": "【推演】"}.get(n["status"], "")
            era = _era.get(n["node_id"]) or "时段不明"
            # 决策#58: 证据超过21天的记忆明牌"过去事件"——e2e实测旧面试的8:30
            # 金句被贴到新面试头上, 光有时段标签模型会无视, 必须直接警告
            import time as _t
            past = ""
            if _era_end.get(n["node_id"], _t.time()) < _t.time() - 21 * 86400:
                past = "·⚠过去事件勿当当前"
            lines.append("  [深度%d·%s·相似度%.2f·权重%d%%·%s%s]%s %s" % (
                depth, n["type"], s, w * 100, era, past, st, _embed_text(n)[:280]))
    coords = [{"node_id": n["node_id"], "type": n["type"], "branch": n["branch"],
               "sim": round(s, 2), "weight": round(w, 3),
               "preview": n["content"][:40]} for (n, s), w in zip(hits, weights)]
    return chr(10).join(lines), coords, cross
