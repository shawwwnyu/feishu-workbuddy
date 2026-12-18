"""Dual-mode router: explicit slash commands + automatic intent recognition."""

from __future__ import annotations

import logging
import os
import re
from dataclasses import dataclass
from typing import Callable

import requests

from agents.registry import AgentRegistry, AgentSpec

logger = logging.getLogger("feishu-workbuddy.router")

HELP_COMMANDS = {"/agents", "/help", "/list"}
_CMD_RE = re.compile(r"^(/[^\s@]+)(?:\s+(.*))?$", re.DOTALL)
_STICKY_FOLLOWUP_RE = re.compile(
    r"^(?:"
    r"(?:好的?|好啊|行|可以|确认|确定|是的?|对的?|没问题|同意|通过|执行|继续|开吧|加吧|取消|算了|不用了?|确认发送|确认通知|确认发|发吧|发送吧|就这么发|照这个发|按这个发|可以发了?|同意发送|再查看(?:一下|下)?|再查(?:一下|下)?|再看(?:看|一下|下)?|刷新(?:一下|下)?|重新查(?:看|一下|下)?|再试(?:一下|一次)?|重来)"
    r"|(?:第?[1-9一二三四五六七八九十]个?)"
    r"|(?:选\s*[1-9a-zA-Z_-]+)"
    r"|(?:[a-zA-Z][a-zA-Z0-9._-]{1,31}(?:@[a-zA-Z0-9.-]+)?)"
    r")[\s!！。.,，~～]*$"
)
_NOTIFY_FOLLOWUP_RE = re.compile(
    r"^(?:请|帮我|麻烦|顺便|直接|去)?\s*"
    r"(?:私聊)?(?:通知|告知|告诉|转告|转发|发个消息|发消息|发卡片|提醒|发给|同步给)"
    r"(?:一下|下|给)?\s*[^\n]{0,40}$"
)
_AGENT_FOLLOWUP_RES: dict[str, re.Pattern[str]] = {
    "cluster": re.compile(
        r"^(?:"
        r"(?:还是没上去|为什么|怎么回事|啥原因|什么原因|诊断一下|看下原因|查一下原因)"
        r"|(?:把?(?:它|它们|这[些个]|前[一二两三四五六七八九十\d]+个|上面[的这]?|那[些个])?\s*(?:关掉|关闭|停掉|停止|杀掉|置顶|顶上去|留着|保留))"
        r"|(?:(?:在)?哪台机(?:器|子)?|哪个节点|哪些机器|哪些节点|看下明细|展开看看|明细)"
        r"|(?:(?:帮我)?(?:腾|清)(?:出|一下)?\s*(?:整机|\d+\s*台|\d+\s*卡))"
        r")"
    ),
    "docs": re.compile(
        r"^(?:"
        r"(?:写进去|写进|帮我写|归档|放第?[1-9一二三四五六七八九十]个|放到|放进)"
        r"|(?:改一下?标题|改标题|重命名|补一列|加一列|汇总一下|继续整理|更新一下)"
        r")"
    ),
    "inbox": re.compile(
        r"^(?:"
        r"(?:约(?:今天|明天|后天|下周|周[一二三四五六日天]))"
        r"|(?:(?:帮我)?(?:记一下|记下来|(?:建个|加个|记成|加到)\s*(?:日程|会议|待办)))"
        r")"
    ),
    "sandbox": re.compile(
        r"^(?:"
        r"(?:看下明细|展开看看|明细|详细看看|谁占[了用]|哪个分区|哪些分区|内存最高|cpu最高|告急|利用率|真实利用率|闲置率|谁在空跑|空跑)"
        r"|(?:(?:查|看)(?:一下|下)?\s*[a-zA-Z0-9_-]{2,32})"
        r")"
    ),
}


def _extract_last_non_default_agent(
    recent_history: list[dict] | None,
    registry: AgentRegistry,
) -> tuple[AgentSpec | None, dict | None]:
    if not recent_history:
        return None, None
    last_turn = recent_history[-1]
    if not isinstance(last_turn, dict):
        return None, None
    last_id = str(last_turn.get("agent_id") or "").strip()
    if not last_id:
        return None, None
    agent = registry.get(last_id)
    if agent is None or agent.is_default:
        return None, None
    return agent, last_turn


def _is_agent_sticky_followup(agent_id: str, text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped or len(stripped) > 48:
        return False
    if _NOTIFY_FOLLOWUP_RE.match(stripped):
        return True
    pat = _AGENT_FOLLOWUP_RES.get(agent_id)
    return bool(pat and pat.match(stripped))


def _is_short_followup(text: str) -> bool:
    stripped = (text or "").strip()
    if not stripped or len(stripped) > 36:
        return False
    return bool(_STICKY_FOLLOWUP_RE.match(stripped))


@dataclass(frozen=True)
class RouteResult:
    agent: AgentSpec | None
    prompt: str
    reason: str
    builtin_reply: str | None = None


_ACCESS_LABEL = {
    "owner": "仅超管",
    "admin": "群管理员及以上",
    "member": "群成员可用",
}


def format_agents_help(registry: AgentRegistry) -> str:
    lines = [
        "**WorkBuddy 功能与权限速查（支持斜杠指令或自然语言自动识别）**",
        "",
        "---",
        "### 一、普通群成员可用（已初始化群内 `@机器人` 即可）",
        "- **集群只读查看**（`/cluster` `/gpu` `/wait`，**仅查询、不可修改**）：",
        "  - 查看 GPU/CPU 配额余量、本周白名单任务与闲时任务用卡情况",
        "  - 查看运行中 / 排队中 / 置顶任务、低利用率统计、闲置开发机、排队未调度原因（GPU/CPU/碎卡）",
        "  - 示例：`看一下集群 GPU 使用情况`、`查一下 xxx 排队的任务`、`为什么任务没排上，是不是碎卡`",
        "- **沙盒资源监控**（`/sandbox` `/dbox`，**仅只读查询**）：",
        "  - 查看 DeepSandbox（dbox）各分区/工作台的配额分配率、真实 CPU/内存利用率、用户级闲置率与单沙盒利用率",
        "  - 示例：`看一下沙盒分区情况`、`看下沙盒真实利用率`、`查一下 security 谁在空跑`",
        "- **知识库文档协作**（`/doc` `/docs` `/wiki`）：在当前群绑定的知识库目录下阅读、新建、修改、整理页面（删除/覆盖等高危操作需二次确认）",
        "- **发起集群审批申请**（推送给超管及本群管理员审批，通过后自动执行；**不支持代提集群任务**）：",
        "  - 权限申请：`我是 zhangsan，申请 llmagent_gpu 操作员权限`、`申请 deepresearch 存储只读权限，用户名 zhangsan`",
        "  - 置顶/关闭申请：`申请置顶任务 <任务名或链接>`、`申请关闭任务 <任务名>`",
        "- **通用问答与附件读取**（`/ask` `/general`）：日常问答，支持直接发图片或拖入 PDF / Word / Excel / PPT / 代码文件",
        "- **基础与个人命令**：`/whoami`（查身份/角色）、`/status`（查运行状态）、`/clear`（清空短期上下文）、`/memory`（管理个人长期记忆）、`/skills`（查看技能模板）",
        "",
        "---",
        "### 二、管理员额外可用（含普通成员全部功能）",
        "- **集群申请审批（实时核验本人 H 集群管理员权限）**：",
        "  - 可在私聊审批卡片上点击「同意/拒绝」处理群成员提交的 **操作员权限、GPFS 存储权限、任务置顶、关闭任务** 申请",
        "  - 审批时自动核验点击者在 H 集群是否具备对应项目/配额组 `manager` 或存储 `owner/ADMIN` 权限，越权自动拦截；通过后自动执行并抄送超管留痕",
        "- **群配置与共享记忆**：",
        "  - `/config show`：查看本群启用的助手、知识库目录与管理员",
        "  - `/config agents general,docs,cluster,sandbox`：设置本群允许使用的助手",
        "  - `/config wiki <节点token或链接|clear>`：绑定/清除本群知识库根目录",
        "  - `/memory add --chat <内容>`：维护群共享长期记忆",
        "  - `/confirm <ID>` / `/cancel <ID>`：确认或取消高危文档操作",
        "",
        "---",
        "### 三、超级管理员独占（含以上全部功能）",
        "- **集群全量运维**（`/kill` `/top` `/pin` `/operator` `/storage` `/rjob` `/rlaunch`）：",
        "  - 提交/监听任务、按任务名/前缀/机器停止与批量 Kill（带按钮二次确认）、置顶排队任务（优先推荐释放闲时任务 + 10 分钟未排上自动诊断）",
        "  - 设置/修改本周白名单（支持卡数额度与不限卡数）、开通/移除操作员权限、开通 GPFS 存储只读/读写权限、一键审批同事申请、发送通知卡片",
        "- **个人消息、日历与待办**（`/inbox` `/msg` `/cal` `/calendar` `/todo` `/task`）：整理近期未读消息、查询/创建日程与待办",
        "- **个人云文档、妙记与电子表格**（`/doc`）：读取飞书云文档、会议妙记与电子表格",
        "- **群初始化与授权**：`/config init`（初始化/恢复群聊）、`/admin get|add|delete @成员`（管理群管理员）",
    ]
    return "\n".join(lines)


def _keyword_route(text: str, registry: AgentRegistry) -> tuple[AgentSpec | None, int]:
    lowered = text.lower()
    scored: list[tuple[int, AgentSpec]] = []
    for agent in registry.all():
        if agent.is_default or not agent.keywords:
            continue
        score = sum(1 for kw in agent.keywords if kw in lowered)
        if score > 0:
            scored.append((score, agent))
    if not scored:
        return None, 0
    scored.sort(key=lambda pair: pair[0], reverse=True)
    if len(scored) >= 2 and scored[0][0] == scored[1][0]:
        return None, scored[0][0]
    return scored[0][1], scored[0][0]


def classify_with_llm(
    text: str,
    registry: AgentRegistry,
    recent_history: list[dict] | None = None,
) -> str | None:
    """Fast HTTP intent classifier using InternAI chat completions when keywords are ambiguous."""
    if os.environ.get("ENABLE_LLM_ROUTER", "true").lower() not in ("1", "true", "yes"):
        return None
    api_key = os.environ.get("INTERN_AI_API_KEY")
    if not api_key:
        return None

    base_url = os.environ.get(
        "ROUTER_API_BASE", "https://api.example.com/v1"
    ).rstrip("/")
    model = os.environ.get(
        "ROUTER_MODEL", os.environ.get("SAGE_MODEL", "Sage-S2.1-Flash")
    )
    reasoning_effort = "none" if "deepseek" in model.lower() else "low"

    choices = "\n".join(
        f"- {agent.id}: {agent.name} - {agent.description}" for agent in registry.all()
    )
    valid_ids = {agent.id for agent in registry.all()}
    user_payload = text
    if recent_history:
        last_turn = recent_history[-1]
        if isinstance(last_turn, dict):
            prev_agent = str(last_turn.get("agent_id") or "").strip()
            prev_user = str(last_turn.get("user_message") or "").strip()[:120]
            prev_reply = str(last_turn.get("assistant_reply") or "").strip()[:240]
            if prev_agent and (prev_user or prev_reply):
                user_payload = (
                    f"[上一轮对话上下文]\n"
                    f"- 上一轮助手：{prev_agent}\n"
                    f"- 用户上一句：{prev_user}\n"
                    f"- 助手上一条回复：{prev_reply}\n\n"
                    f"[当前用户新消息]\n{text}\n\n"
                    f"如果当前消息是在追问、确认、继续操作上一轮结果，或要求把上一轮结果通知/转告/发给某位同事，请继续选择 `{prev_agent}`；"
                    f"如果是全新话题，请按新话题选择最合适的 agent id。"
                )
    fallback_model = os.environ.get("DEEPSEEK_MODEL", "deepseek-v4.1-flash-1017-3rd")
    models_to_try = [model] + ([fallback_model] if fallback_model and fallback_model != model else [])
    for idx, cur_model in enumerate(models_to_try):
        cur_effort = "none" if "deepseek" in cur_model.lower() else "low"
        try:
            resp = requests.post(
                f"{base_url}/chat/completions",
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json={
                    "model": cur_model,
                    "messages": [
                        {
                            "role": "system",
                            "content": (
                                "你是 WorkBuddy 路由器。根据用户消息（及上一轮上下文）选择最合适的一个 agent id，"
                                "只输出该 agent id，不要输出任何解释或其他字符。\n可选 agent：\n"
                                f"{choices}"
                            ),
                        },
                        {"role": "user", "content": user_payload},
                    ],
                    "temperature": 0,
                    "max_tokens": 64,
                    "reasoning_effort": cur_effort,
                },
                timeout=10,
            )
            if resp.status_code in (429, 502, 503, 504) and idx + 1 < len(models_to_try):
                logger.warning("LLM router model=%s returned HTTP %s; falling back to %s", cur_model, resp.status_code, models_to_try[idx + 1])
                continue
            resp.raise_for_status()
            content = (
                resp.json()
                .get("choices", [{}])[0]
                .get("message", {})
                .get("content", "")
                .strip()
                .lower()
            )
            for token in re.findall(r"[a-z0-9_-]+", content):
                if token in valid_ids:
                    return token
            return None
        except Exception:
            if idx + 1 < len(models_to_try):
                continue
            logger.debug("LLM router fallback failed; using default agent", exc_info=True)
    return None


def _call_llm_classifier(
    llm_classifier: Callable[..., str | None],
    text: str,
    registry: AgentRegistry,
    recent_history: list[dict] | None,
) -> str | None:
    if recent_history is not None:
        try:
            return llm_classifier(text, registry, recent_history=recent_history)
        except TypeError:
            pass
    return llm_classifier(text, registry)


def route_message(
    text: str,
    registry: AgentRegistry,
    *,
    recent_history: list[dict] | None = None,
    llm_classifier: Callable[..., str | None] | None = classify_with_llm,
) -> RouteResult:
    stripped = text.strip()
    cmd_match = _CMD_RE.match(stripped)
    if cmd_match:
        cmd = cmd_match.group(1).lower()
        rest = (cmd_match.group(2) or "").strip()
        if cmd in HELP_COMMANDS:
            return RouteResult(
                agent=None,
                prompt="",
                reason=f"builtin:{cmd}",
                builtin_reply=format_agents_help(registry),
            )
        matched = registry.match_command(cmd)
        if matched is not None:
            if not rest:
                return RouteResult(
                    agent=None,
                    prompt="",
                    reason=f"command_empty:{cmd}",
                    builtin_reply=(
                        f"请在 `{cmd}` 后输入具体需求，例如：`{cmd} 帮我整理今天的重点`。\n\n"
                        f"{matched.name}：{matched.description}"
                    ),
                )
            return RouteResult(agent=matched, prompt=rest, reason=f"command:{cmd}")

    kw_agent, score = _keyword_route(stripped, registry)
    if kw_agent is not None:
        return RouteResult(
            agent=kw_agent,
            prompt=stripped,
            reason=f"keyword:{kw_agent.id}(score={score})",
        )

    last_agent, _ = _extract_last_non_default_agent(recent_history, registry)
    if last_agent is not None and (
        _is_short_followup(stripped)
        or _is_agent_sticky_followup(last_agent.id, stripped)
    ):
        return RouteResult(
            agent=last_agent,
            prompt=stripped,
            reason=f"sticky:{last_agent.id}",
        )

    if llm_classifier is not None:
        predicted_id = _call_llm_classifier(
            llm_classifier, stripped, registry, recent_history
        )
        if predicted_id:
            predicted = registry.get(predicted_id)
            if predicted is not None:
                return RouteResult(
                    agent=predicted,
                    prompt=stripped,
                    reason=f"llm:{predicted.id}",
                )

    default = registry.default_agent
    return RouteResult(agent=default, prompt=stripped, reason=f"default:{default.id}")
