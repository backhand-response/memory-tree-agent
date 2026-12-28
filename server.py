# -*- coding: utf-8 -*-
"""职业规划经理 Agent 骨架服务。
启动: python server.py  →  浏览器打开 http://127.0.0.1:8800
"""
import json
import os
import threading
import time as _time

from fastapi import FastAPI
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel

from core import agent_tools, gateway, graph_retriever, graph_store, memory_store, retriever

ROOT = os.path.dirname(os.path.abspath(__file__))
app = FastAPI(title="career_agent skeleton")

LAST_CONTEXT = {"messages": [], "injected": [], "ts": 0.0}  # 最近一次发给模型的完整上下文(透明化)
# 实时会话id：沿用最近的会话继续聊(软关闭状态机上线前, 不机械开新会话)。
# 关键只是与语料隔离——语料session(1-5)永远不进recent_turns。
LIVE_SID = memory_store.latest_session()


class ChatIn(BaseModel):
    message: str


_maintain_lock = threading.Lock()
AUTO_MAINTAIN_TURNS = 8  # 攒够8条新原文自动点火维护(决策#41)


def _maybe_auto_maintain():
    """维护自动触发: 每轮对话结束后检查水位线, 攒够AUTO_MAINTAIN_TURNS条新原文
    就后台点火维护工序。不打断对话(后台线程), 失败静默记日志, 并发互斥。"""
    if not _maintain_lock.acquire(blocking=False):
        return

    def _bg():
        try:
            from core import maintainer
            _s, rows = maintainer.new_turns()
            if len(rows) < AUTO_MAINTAIN_TURNS:
                return
            report = maintainer.run()
            graph_retriever.reload_index()
            entry = {"ts": _time.time(), "auto": True, "report": report}
        except Exception as e:
            entry = {"ts": _time.time(), "auto": True, "error": str(e)}
        finally:
            _maintain_lock.release()
        try:
            with open(os.path.join(ROOT, "data", "maintain_log.jsonl"), "a", encoding="utf-8") as f:
                f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass

    threading.Thread(target=_bg, daemon=True).start()


@app.get("/")
def index():
    return FileResponse(os.path.join(ROOT, "web", "index.html"))


@app.get("/api/stats")
def api_stats():
    s = memory_store.stats()
    s["engine"] = gateway.load_config().get("engine")
    return s


@app.get("/api/context")
def api_context():
    """最近一次实际发给模型的完整上下文(三层: system/记忆注入/历史轮), 供前端面板展示。"""
    return LAST_CONTEXT


@app.get("/api/graph")
def api_graph():
    """话题树全图: 节点(含类型/状态/证据)+边+统计, 供前端可视化。"""
    s = graph_store.stats()
    return {"nodes": graph_store.all_nodes(), "stats": s}


@app.post("/api/mark_topic")
def api_mark_topic():
    """手动切话题按钮: 与模型工具写同一份标记文件, 后台消化把它当硬边界切段(决策#48)。"""
    msg = agent_tools.mark_topic_shift("手动按钮切话题")
    return {"ok": True, "msg": msg}


@app.post("/api/maintain")
def api_maintain():
    """维护工序(B路线): 把当下会话里还没消化的新对话聚类, 挂/长/修进话题图。
    跑完重载检索索引让新节点立刻生效。幂等: 水位线记录已维护到哪儿。"""
    from core import maintainer
    report = maintainer.run()
    graph_retriever.reload_index()
    return report


@app.post("/chat")
def chat(inp: ChatIn):
    user_msg = inp.message.strip()
    memory_store.add_turn("user", user_msg, session_id=LIVE_SID)  # 原文层：用户的话先落库

    history = memory_store.recent_turns(20, session_id=LIVE_SID)  # 只取当下会话, 语料不经此路

    # ---- 工具决策+联想改写阶段(决策#45工具, 决策#51改写先行) ----
    # 每轮必产出recall改写: 口语->书面检索语句。改写后的语句参与RAG, 语域差不再漏召回
    tools_log, tool_results, recall_qs = [], [], []
    pole = None  # DECIDE顺带判好的语用层(决策#51): 传给检索, 省一次云端路由往返
    layers = None  # 裁判菜单(决策#53): 这题要哪类记忆
    VALID_LAYERS = ("事实", "态度", "观察", "原话")
    try:
        tail = chr(10).join("%s: %s" % (t["role"], t["content"][:80])
                            for t in history[-6:]) or "(会话开头)"
        for _round in range(3):
            raw = gateway.chat(
                [{"role": "user", "content": agent_tools.DECIDE_PROMPT % (
                    tail, "(检索在本阶段之后执行)", user_msg,
                    " | ".join(tool_results) if tool_results else "无")}],
                temperature=0, max_tokens=2048, timeout=30)
            dec = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
            tl = dec.get("tool", "none")
            if not recall_qs and isinstance(dec.get("recall"), list):
                recall_qs = [str(q) for q in dec["recall"] if str(q).strip()][:2]
            if pole is None and dec.get("pole") in ("感受", "反思", "事件", "任务"):
                pole = dec["pole"]
            if layers is None and isinstance(dec.get("layers"), list):
                picked = [l for l in dec["layers"] if l in VALID_LAYERS]
                layers = picked or None  # "任意"=None, 不挑
            # 白卷重考(决策#53): 反思层问题recall为空=摆烂, 强制重考一次——
            # 抽象问题最摸不着实体最需要改写, 空recall让它裸查必然翻出语域最近的牢骚金句
            if not recall_qs and pole == "反思" and _round == 0:
                raw = gateway.chat(
                    [{"role": "user", "content": agent_tools.DECIDE_PROMPT % (
                        tail, "(检索在本阶段之后执行)", user_msg,
                        "无") + chr(10) + "警告: 你上一轮recall交了白卷。这是抽象问题,"
                        "必须给出至少一条指向他的模式/态度/历史轨迹的改写, 只输出JSON。"}],
                    temperature=0, max_tokens=2048, timeout=30)
                dec2 = json.loads(raw[raw.index("{"): raw.rindex("}") + 1])
                if isinstance(dec2.get("recall"), list):
                    recall_qs = [str(q) for q in dec2["recall"] if str(q).strip()][:2]
                if layers is None and isinstance(dec2.get("layers"), list):
                    picked = [l for l in dec2["layers"] if l in VALID_LAYERS]
                    layers = picked or None
                if dec2.get("tool") and dec2["tool"] != "none":
                    tl = dec2["tool"]
                    tools_log.append({"tool": tl, "reason": "重考补充"})
            tools_log.append({"tool": tl, "reason": dec.get("reason", "")})
            if tl == "none":
                break
            result = agent_tools.run_tool(dec)
            if result is None:
                break
            tool_results.append(result)
            if tl == "mark_topic_shift":
                break  # 标记不影响回答内容, 不再追问
    except Exception:
        if not tools_log:
            tools_log = [{"tool": "none", "reason": "决策失败, 降级直接回答"}]

    # RAG：先砸图(蒸馏层坐标), 图没命中再砸碎片(原文层)——本地向量+精排
    mem_block, injected, cross = graph_retriever.retrieve_nodes(
        user_msg, extra_queries=recall_qs, pole=pole, layers=layers)
    if not mem_block:
        try:
            mem_block, injected = retriever.retrieve(user_msg)
        except Exception:
            mem_block, injected = "", []  # 语料碎片层故障不拖垮对话(实测KeyError事故)
    else:
        for c in injected:
            c["when"] = c["branch"]   # 前端卡片复用when字段显示坐标域

    sys_prompt = gateway.load_config().get("system_prompt", "")
    if mem_block:
        sys_prompt = sys_prompt + chr(10) * 2 + mem_block
    # 策略层注入(决策#57): 与他的态度分家——策略是给AI的行为指令, 专属通道, 不进全局检索
    try:
        strat_block, strat_hits = graph_retriever.retrieve_strategies(
            user_msg, extra_queries=recall_qs)
        if strat_block:
            sys_prompt = sys_prompt + chr(10) * 2 + strat_block
            for c in strat_hits:
                c["when"] = "策略层"
            injected = list(injected) + strat_hits
    except Exception:
        pass  # 策略层故障不拖垮对话
    sys_prompt += chr(10) * 2 + agent_tools.EVIDENCE_RULE  # #45: 反驳只许引用有记录的事实
    if tool_results:
        sys_prompt += chr(10) * 2 + "【本轮工具结果】" + " | ".join(tool_results)

    messages = [{"role": "system", "content": sys_prompt}] + [
        {"role": t["role"], "content": t["content"]} for t in history
    ]
    LAST_CONTEXT.update({"messages": messages, "injected": injected,
                         "tools": tools_log,
                         "ts": __import__("time").time()})

    def gen():
        # 先把"本次注入+工具决策"发给前端（透明化：它想了什么、动了什么手，你看得见）
        yield "data: " + json.dumps({"injected": injected, "tools": tools_log},
                                    ensure_ascii=False) + chr(10)*2
        full = []
        try:
            for piece in gateway.chat_stream(messages):
                full.append(piece)
                yield "data: " + json.dumps({"delta": piece}, ensure_ascii=False) + chr(10)*2
        except Exception as e:
            yield "data: " + json.dumps({"error": str(e)}, ensure_ascii=False) + chr(10)*2
            return
        text = "".join(full)
        if not text.strip():  # 云端偶发空流(e2e实测): 非流式补一次, 别给用户空气泡
            try:
                text = gateway.chat(messages, temperature=0.7, max_tokens=2048, timeout=90)
                if text.strip():
                    yield "data: " + json.dumps({"delta": text}, ensure_ascii=False) + chr(10)*2
            except Exception:
                pass
        memory_store.add_turn("assistant", text, session_id=LIVE_SID)  # 原文层：回答落库
        _maybe_auto_maintain()  # 水位够8条自动点火维护(后台, 不打断)
        yield "data: " + json.dumps({"done": True}, ensure_ascii=False) + chr(10)*2

    return StreamingResponse(gen(), media_type="text/event-stream")


if __name__ == "__main__":
    import uvicorn
    cfg = gateway.load_config()["app"]
    # 预热：启动时就把向量模型加载好，避免第一次对话卡在模型加载上
    print("[startup] 预加载向量模型 ...", flush=True)
    retriever._load()
    print("[startup] 向量模型就绪", flush=True)
    uvicorn.run(app, host=cfg["host"], port=cfg["port"], log_level="warning")
