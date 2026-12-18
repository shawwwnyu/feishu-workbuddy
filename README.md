# Feishu WorkBuddy

> [!NOTE]
> 当前文档类型：Project README

## 项目简介

这个服务通过飞书长连接接收消息，默认直接调用模型 API + Function Calling 执行任务（秒级响应，无需冷启动 Codex CLI；也支持在 `agents/*.yaml` 中按需为编程类 Agent 配置 `runner: codex`），再回复飞书。长连接模式不需要公网回调地址、ngrok 或独立的 HTTP 事件服务。

## 开发与启动

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env
# 编辑 .env，填入飞书 App ID、App Secret 和 Codex 项目目录
./bin/long-connection --model deepseek
```

启动脚本默认会将共享存储 `.venv` 中的运行时依赖自动同步到本机高速盘缓存（默认 `/root/.cache/feishu-workbuddy-venv`，不可写时回退 `/tmp/feishu-workbuddy-venv`；若同步失败则自动回退项目 `.venv`，也可设 `WORKBUDDY_DISABLE_LOCAL_VENV=1` 强制走共享盘），配合按需轻量加载 `lark-oapi`，冷启动建连耗时约 1 秒。启动时可通过 `-m` / `--model` 指定模型档位（按优先级顺序）：

- `deepseek`（默认，第一选择）：使用 `~/.codex/deepseek.config.toml` + `deepseek-v4.1-flash-1017-3rd`
- `sage`（第二选择）：使用 `~/.codex/sage.config.toml` + `Sage-S2.1-Flash`
- `gpt`（第三选择）：使用 Codex 默认 OpenAI 配置 + `gpt-6-astra`
- `glm`：使用 `glm-5.3-flash-3rd-saier`

示例：

```bash
./bin/long-connection --model deepseek   # 前台运行（默认）
./bin/long-connection --model sage       # 前台切换为 Sage
./bin/watchdog.sh start --model sage     # 推荐：后台自愈守护启动（崩溃自动退避重启）
./bin/watchdog.sh status                 # 查看 watchdog 与 bridge 运行状态
./bin/watchdog.sh restart --model sage   # 平滑重启
./bin/watchdog.sh stop                   # 停止服务
```

服务日志默认写入 `bridge.log`，使用按大小自动轮转（默认单文件 `20MB` 保留 `5` 份，可通过 `BRIDGE_LOG_MAX_MB` / `BRIDGE_LOG_BACKUP_COUNT` 调整）；Watchdog 自身输出单独写入 `data/watchdog.log`。飞书内发送 `/status` 可随时查看 PID、运行时长、模型、监听任务数与守护进程状态。

### 飞书配置

在企业自建应用的事件订阅中：

1. 选择使用长连接接收事件。
2. 添加事件 `im.message.receive_v1`。
3. 发布应用，并把机器人加入目标群聊或与机器人单聊。

不需要填写 `/feishu/events` 公网地址。服务忽略机器人自己发出的消息。长连接按消息 ID 和事件 ID 在 SQLite 去重，重启后继续生效。用户重新发送同一段文字是新消息，不属于重投。

助手收到请求时默认添加 `THINKING`（思考）表情，可通过 `THINKING_EMOJI` 覆盖。短任务直接回复结果，助手调用超过约 2 秒后显示进度卡，完成时优先原地更新。此前尝试过的步骤不代表执行成功。应用需要在权限中开启“发送、删除消息表情回复”（`im:message.reactions:write_only`）。支持直接发送图片（`image`）、图文混排（`post`）以及拖入本地文件（`file`，支持文本/代码/日志/CSV/JSON/Markdown、PDF、Word `.docx`、Excel `.xlsx`、PPT `.pptx`）；单独发图或文件时会自动暂存到当前会话并在你的下一条指令中自动附带读取。

## 架构设计

同一会话内同一用户的普通消息按接收顺序执行，先解析附件再处理下一条指令。`/status` 等快捷命令可独立响应。结果回复遇到连接异常或超时时，只重试一次回执，不重新执行助手。看到“结果回传异常”或“结果待核对”时，请先检查目标系统，不要重复提交。

### 机器人任务

`/help` 或 `/start` 打开欢迎卡，按当前权限提供任务入口和 GPU 查询。GPU 面板支持原地刷新；同一轮轮询中，同一会话的同类集群通知每 4 项合并一张。已处理或过期的审批按钮会在当前进程中更新，重启前的旧卡片仍以后台审批记录为准。

从群聊发起的 `/tasks`、`/task-status`、`/resend`、`/feedback`、`/stop` 通过机器人私聊回复，发送失败也不会把个人结果贴到群里。任务中心按原会话展示，每页 3 项。普通群聊问答仍在群内展示；长回复保留开头，可点击「私聊查看全文」翻页。

普通任务运行中和排队合计上限为 32 条。满额时新请求会收到繁忙提示，不自动排队；查询和停止使用独立通道。工具执行时进度卡显示编号、步骤和耗时，可点「查看详情」「请求停止」。任务号形如 `WB-012345abcdef`，不是集群任务名。

| 指令 | 行为 |
| --- | --- |
| `/tasks` | 当前会话中自己的最近 10 个任务 |
| `/task-status 编号` | 查看状态、耗时和当前步骤 |
| `/queue` | 查看机器人运行中和排队数量 |
| `/stop 编号` | 取消排队，或在下一轮模型请求、下一次工具调用前停止；不强杀当前调用，不撤销已生效的操作 |
| `/resend 编号` | 24 小时内重新发送本会话自己的助手回复正文，不重新执行，不复制操作按钮 |
| `/feedback 编号 内容` | 保存或更新一条本地反馈，最多 1000 字 |
| `/watchlist` | 查看当前会话共享的集群监听 |
| `/unwatch rjob 任务名` | 管理员取消本会话监听，也支持 `rlaunch`；不停止集群任务 |

`/clear` 同时删除当前会话自己的补发副本。补发窗口从助手返回起算，过期后立即不可补发，服务启动及运行期间每分钟清理过期副本。短期上下文与反馈不属于补发副本。

### 多 Agent（WorkBuddy）模式

项目已按 `agents/*.yaml` 拆分为多个专项 Agent，支持 **斜杠指令指定** + **自然语言自动识别**（关键词优先 + 模糊意图时走轻量 LLM 路由）：

| Agent | 配置文件 | 指令 | 能力说明 |
| --- | --- | --- | --- |
| 集群任务助手 | `agents/cluster.yaml` | `/cluster`、`/operator`、`/grant`、`/storage`、`/kill`、`/top`、`/pin`、`/wait`、`/job`、`/rjob`、`/rlaunch`、`/gpu` | 调用 `tools/cluster_jobs.py`（Kylin 加速查询）管理 H 集群 `ailab-llmagent` GPU 配额、闲时/白名单盘点、按节点/闲时定向 Kill（一键确认与提前通知按钮）、置顶加速通知、开发机停机、操作员与 GPFS 存储权限管理（支持群内只读查询与自助申请 → 超管私聊审批闭环） |
| 沙盒监控助手 | `agents/sandbox.yaml` | `/sandbox`、`/ds`、`/deepsandbox` | 调用 `tools/deepsandbox.py` 查询 DeepSandbox 沙盒配额、实例状态与 Prometheus 真实 CPU/内存利用率及用户级闲置率 |
| 文档沉淀助手 | `agents/docs.yaml` | `/doc`、`/docs`、`/wiki`、`/minutes`、`/meeting`、`/sheet`、`/sheets` | 调用 `tools/feishu_wiki.py`、`feishu_docs.py`、`feishu_minutes.py`、`feishu_sheets.py` 管理飞书知识库（支持 `lark-cli` DocxXML 富文本渲染与写操作防幻觉校验）、读取云文档/妙记整理会议纪要、读写电子表格 |
| 消息日程待办助手 | `agents/inbox.yaml` | `/inbox`、`/msg`、`/cal`、`/calendar`、`/todo`、`/task` | 调用 `tools/feishu_inbox.py` 与 `tools/feishu_calendar_task.py`（`lark-cli`）检索近期飞书消息、查询/创建飞书日历日程与待办任务 |
| 通用工作助手 | `agents/general.yaml` | `/general`、`/ask` | 默认兜底助手，处理日常问答与任务协助 |

发送 `/agents` 或 `/help` 可直接在飞书查看当前全部可用 Agent。后续新增 Agent 只需在 `agents/` 目录下新增一个 `.yaml` 文件，无需改动主流程代码。

### 权限隔离（多群 / 多角色）

服务内置了基于飞书 `open_id` + `chat_id` 的分层权限与作用域隔离（SQLite 持久化在 `data/workbuddy.db`）：

1. **配置超级管理员**：先向机器人发送 `/whoami` 获取你的 `open_id`，填入 `.env` 中的 `FEISHU_OWNER_OPEN_IDS` 后重启服务（未配置时默认拒绝除 `/whoami`、`/help` 外的所有请求）。
2. **角色分级**：
   - **超级管理员（`owner`）**：来自 `FEISHU_OWNER_OPEN_IDS`，全局生效且不可通过聊天命令删除；私聊和所有群均可使用全部 5 个助手与 8 个技能，独占 `/config init`（群初始化/离群恢复）、`/admin get|add|delete`（群管理员任免）、`inbox`（个人 OAuth 消息/日程/待办）、`cluster` 的高危写操作与审批（Kill/置顶/停开发机/授权），以及 `docs` 中依赖超管个人 OAuth 的云文档/妙记/电子表格能力。
   - **群管理员（`admin`）**：由超管通过 `/admin add @成员` 授予，严格按 `chat_id` 隔离；相比普通成员新增 `/config show|agents|wiki` 群配置、高危文档操作确认/取消，以及群共享记忆（`scope=chat`）增删权。
   - **普通群成员（`member`）**：在已初始化群或 `FEISHU_ALLOWED_CHAT_IDS` 群中可使用 `general` 助手（独立隔离只读沙箱）、`docs` 助手（**仅限当前群绑定子树下的知识库 Wiki 读写**，不含超管个人云文档/妙记/电子表格）、`sandbox` 沙盒查询、`cluster` 只读查询与群内自助发起操作员/GPFS 存储权限申请（自动转交超管私聊卡片审批）。
3. **群级知识库范围与高危确认**：
   - 群管理员可通过 `/config wiki <节点token或链接>` 将当前群的 `docs` 助手锁定在指定知识库子树下（工具层 `tools/feishu_wiki.py` 会强制校验父链，防止越权读写/删除其他目录）。
   - 命中删除、清空、覆盖等高危关键词时，机器人会发送确认卡片（支持按钮回调及 `/confirm <ID>`、`/cancel <ID>`），仅当前群管理员或超管确认后才执行，5 分钟后自动过期。
4. **离群熔断**：收到飞书 `230002`（机器人离群）或 `232009`（群已解散）错误时，自动清理该群配置并写入 `chat_tombstones`；重新拉群需由超管执行 `/config init` 恢复。
5. **私聊策略**：超管在私聊中可使用全部助手；非超管私聊默认被拦截（如需允许非超管在私聊使用 `general`，可在 `.env` 设置 `FEISHU_ALLOW_P2P_GENERAL=true`）。

#### 三类角色能力矩阵（助手 / 工具 / 记忆 / 审批）

| 能力维度 | 超级管理员（`owner`） | 群管理员（`admin`） | 普通群成员（`member`） |
| --- | --- | --- | --- |
| **生效范围** | 全局（私聊 + 所有群） | 仅限被授权的群内 | 仅限已初始化群（私聊默认关闭） |
| **通用助手（`general`）** | ✅ 完整可用 | ✅ 完整可用 | ✅ 完整可用（隔离只读沙箱） |
| **文档沉淀（`docs`）** | ✅ 完整可用（知识库 Wiki + 云文档 `doc_read` + 妙记 `minutes_*` + 电子表格 `sheet_*`） | ✅ **仅知识库 Wiki**（`wiki_*`，受本群 `wiki_root` 范围限制） | ✅ **仅知识库 Wiki**（`wiki_*`，受本群 `wiki_root` 范围限制，高危删除/覆盖需管理员确认） |
| **沙盒监控（`sandbox`）** | ✅ 完整可用（配额与 Prometheus 利用率） | ✅ 完整可用（只读查询） | ✅ 完整可用（只读查询） |
| **消息日程待办（`inbox`）** | ✅ 完整可用（飞书消息、日历、待办） | ❌ 不可用 | ❌ 不可用 |
| **集群任务（`cluster`）** | ✅ 完整可用（配额、任务提交/监听/Kill/置顶/停机、操作员与存储权限管理、审批卡片） | ⚠️ 只读查询 + 群内自助申请（转超管审批） | ⚠️ 只读查询 + 群内自助申请（转超管审批） |
| **长期记忆（`memory`）** | 个人记忆 + 群共享记忆（读写删） | 个人记忆（读写删）+ 本群共享记忆（读写删） | 个人记忆（读写删）+ 本群共享记忆（只读） |
| **高危文档操作审批** | ✅ 可确认/取消 | ✅ 可确认/取消（本群） | ❌ 不可操作 |

#### 内置技能（Skills）权限一览

| 技能 ID | 技能名称 | 适用助手 | 超级管理员 | 群管理员 | 普通群成员 |
| --- | --- | --- | :---: | :---: | :---: |
| `clarify-question` | 结构化澄清与路径确认 | 所有助手 | ✅ | ✅ | ✅ |
| `progress-status` | 结构化进度汇报 | 所有助手 | ✅ | ✅ | ✅ |
| `comparison-report` | 方案与产品横向对比报告 | `general`, `docs` | ✅ | ✅ | ✅（仅 `general`） |
| `engineering-doc` | 工程文档与操作手册编写 | `general`, `docs` | ✅ | ✅ | ✅（仅 `general`） |
| `lark-message-format` | 飞书消息与通知起草 | `general`, `inbox`, `docs` | ✅ | ✅ | ✅（仅 `general`） |
| `lark-doc-writing` | 飞书知识库文档编写与迭代 | `docs` | ✅ | ✅ | ✅（受本群 `wiki_root` 限制） |
| `meeting-to-wiki` | 会议纪要沉淀知识库 | `docs` | ✅ | ✅（不含妙记/云文档直读） | ✅（不含妙记/云文档直读） |
| `daily-inbox-briefing` | 每日待办与消息简报 | `inbox` | ✅ | ❌ | ❌ |

#### 权限与群管理命令速查

| 命令 | 所需角色 | 说明 |
| --- | --- | --- |
| `/whoami` | 所有人 | 查看自己的 `open_id`、当前 `chat_id` 与有效角色 |
| `/help` / `/agents` / `/skills` | 已授权用户 | 查看帮助、可用助手与技能列表 |
| `/status` | 已授权用户 | 查看服务 PID、运行时长、模型、监听任务数与守护状态 |
| `/clear` / `/reset` | 已授权用户 | 清空当前会话的短期上下文 |
| `/memory` / `/memory add <内容>` / `/memory delete <ID>` | 已授权用户 | 查看或增删个人长期记忆（`--chat` 或删除群记忆需群管理员及以上） |
| `/config init` | 超级管理员 | 在当前群聊初始化配置，或解除离群 tombstone 重新启用 |
| `/config show` | 群管理员及以上 | 查看当前群启用的助手、知识库根目录绑定与群管理员列表 |
| `/config agents general,docs` | 群管理员及以上 | 设置当前群允许使用的助手列表（即时生效） |
| `/config wiki <节点链接或token>` | 群管理员及以上 | 绑定当前群 `docs` 助手的知识库根目录；`/config wiki clear` 清除绑定 |
| `/admin get` | 超级管理员 | 查看当前群管理员列表 |
| `/admin add @成员...` | 超级管理员 | 新增当前群管理员（也支持直接传 `ou_xxx`） |
| `/admin delete @成员...` | 超级管理员 | 删除当前群管理员（环境变量超管不可删除） |
| `/confirm <ID>` / `/cancel <ID>` | 群管理员及以上 | 确认或取消高危文档操作（卡片按钮之外的文本方式） |

### 记忆模块与技能（Skills）

服务内置三层记忆与技能体系（数据持久化在 `data/workbuddy.db`，技能存放在 `skills/*.md`）：

1. **短期会话上下文**：按 `(chat_id, sender_open_id)` 保存最近 6 轮对话（默认 2 小时有效，可通过 `MEMORY_HISTORY_TURNS` / `MEMORY_HISTORY_TTL_SECONDS` 调整），支持连续追问；发送 `/clear` 或 `/reset` 可随时清空当前上下文。
2. **长期偏好记忆（Memory）**：
   - 所有助手均内置 `memory_save`、`memory_list`、`memory_delete` 工具；你在对话中表达长期偏好或过滤规则（如“后续重保群、交流群不用整理给我”），模型会自动落库并在后续所有助手调用中自动注入。
   - 权限隔离：个人记忆（`scope=user`）仅本人可见可改；群共享记忆（`scope=chat`）群内可读、仅群管理员或超管可增删。
   - 手动管理：`/memory`（查看）、`/memory add [--chat] <内容>`、`/memory delete <编号>`。
3. **技能模板（Skills）**：
   - 在 `skills/` 目录下支持单文件（`skills/*.md`）和目录型（`skills/<id>/SKILL.md`）Markdown + YAML frontmatter 定义可复用 SOP（已内置 `daily-inbox-briefing`、`meeting-to-wiki`、`lark-doc-writing`、`lark-message-format`、`clarify-question`、`progress-status`、`comparison-report`、`engineering-doc`）。
   - 命中关键词自动加载，也可通过 `/skills` 查看、`/skill <ID> <需求>` 显式调用。

### 飞书知识库与消息权限清单

`docs` Agent 默认读取 `.env` 中的 `FEISHU_WIKI_SPACE_ID` / `FEISHU_WIKI_ROOT_TOKEN`（群聊中可通过 `/config wiki <知识库节点链接>` 单独绑定该群专属知识库根目录）。开启知识库读写需要完成三步：

1. **飞书开放平台应用身份权限**：开启以下权限并发布版本：
   - 知识库与文档：`wiki:wiki`、`docx:document`、`drive:drive`
   - 消息整理（用户身份 OAuth）：`offline_access`、`im:chat:readonly`、`im:message:readonly`、`im:message.group_msg:get_as_user`、`im:message.p2p_msg:get_as_user`、`search:message`
   - 基础回复与表情：`im:message:send_as_bot`、`im:message.reactions:write_only`
2. **飞书知识库成员授权**：进入目标知识库 → **知识库设置 → 成员设置 → 添加成员**，把机器人应用添加为**管理员**或**可编辑**成员（需覆盖目标父目录及子节点）。
3. **群内绑定（可选）**：在群聊里发送 `/config wiki <知识库首页或目录链接>`，将当前群的文档协作锁定在该子树下。

> 若同时需要使用**妙记读取、云文档读取、电子表格及富文本 DocxXML 渲染**，请在本机安装官方 `lark-cli` 并执行一次 `lark-cli auth login` 完成用户态授权。

### 飞书用户 OAuth 授权（让 `inbox` 访问你本人的所有群聊与消息搜索）

1. 在飞书开放平台应用后台 → **安全设置 → 重定向 URL** 添加：`http://127.0.0.1:18080/callback`
2. 在 **权限管理 → 用户身份权限** 开通 `offline_access`、`im:chat:readonly`、`im:message:readonly`、`im:message.group_msg:get_as_user`、`im:message.p2p_msg:get_as_user`、`search:message` 并发布版本。
3. 运行一次授权命令（会自动保存 `refresh_token` 到 `.feishu_user_token.json` 并自动续期）：

```bash
.venv/bin/python tools/feishu_auth.py login
```

如果是在远程服务器上运行且浏览器无法自动回调本地端口，也可以直接把浏览器跳转后的完整地址粘回来完成换取：

```bash
.venv/bin/python tools/feishu_auth.py url
.venv/bin/python tools/feishu_auth.py exchange --url 'http://127.0.0.1:18080/callback?code=...&state=...'
.venv/bin/python tools/feishu_auth.py status
```

### 登录 Codex

在运行服务的同一台机器执行：

```bash
codex login
codex exec -C /path/to/project "回复：Codex 已连接"
```

首次登录需要按提示完成浏览器授权。`CODEX_PROFILE` 和 `CODEX_MODEL` 可选，分别用于指定 Codex profile（对应 `~/.codex/<name>.config.toml`）和执行模型；`CODEX_TIMEOUT_SECONDS` 和 `MAX_WORKERS` 分别控制单个任务超时和并发数。服务使用 Codex 临时会话，避免复用历史会话带来的额外启动开销。`MAX_CARD_TEXT` 控制卡片正文长度，`LOG_LEVEL` 控制日志级别。

使用 Sage provider 时，服务会从 `SAGE_API_KEY` 环境变量读取密钥。

### Sage-S2.1-Flash

在 `~/.codex/config.toml` 追加：

```toml
model = "Sage-S2.1-Flash"
model_provider = "sage"

[model_providers.sage]
name = "Sage"
base_url = "https://api.example.com/v1"
env_key = "SAGE_API_KEY"
wire_api = "responses"

[features]
view_image = false
```

然后在启动服务前设置：

```bash
export SAGE_API_KEY='你的 Token'
```

测试：

```bash
codex exec -m Sage-S2.1-Flash "回复：Sage 已连接"
```

## 代码结构

| 路径 | 说明 |
| --- | --- |
| [long_connection.py](./long_connection.py) | 飞书长连接消息接收、卡片渲染、会话排队与回执 |
| [llm_runner.py](./llm_runner.py) | 模型 API / Function Calling 调度、多轮工具编排与写操作防幻觉校验 |
| [permissions.py](./permissions.py) | 多群/多角色权限表、消息去重、审批状态与监听订阅持久化 |
| [agents/](./agents/) | 多 Agent 配置（`cluster.yaml`、`sandbox.yaml`、`docs.yaml`、`inbox.yaml`、`general.yaml`）与路由 |
| [tools/feishu_wiki.py](./tools/feishu_wiki.py) | 飞书知识库读写、子树越权隔离与 `lark-cli` DocxXML 渲染 |
| [tools/cluster_jobs.py](./tools/cluster_jobs.py) | H 集群 GPU/存储/开发机管理、白名单闲时盘点与异步监听 |
| [tools/deepsandbox.py](./tools/deepsandbox.py) | DeepSandbox 沙盒配额与 Prometheus CPU/内存利用率查询 |
| [bin/watchdog.sh](./bin/watchdog.sh) | 进程守护、平滑重启与连续崩溃告警 |

## 部署拓扑

只支持飞书长连接，每个数据库只运行一个实例。升级前备份数据库，确认旧进程退出后再启动新版。首次启动自动增补表，不删除原有记录。旧版只存在内存中的监听和附件不能迁移。新版按群恢复集群任务监听，附件仍只在内存中暂存。

守护脚本默认最多等待 120 秒让已接收的消息和卡片处理结束。可在启动脚本前导出 `BRIDGE_STOP_TIMEOUT_SECONDS` 覆盖，停止时保持取值一致。重启后，普通文本任务按原会话顺序恢复并重新检查权限；附件、引用、确认、清空以及依赖中断的排队任务标为 `paused`，需核对后重新发起。已开始但结果不明的操作标为 `unknown`，不自动重放。按消息编号查 `message_receipts`，按审批编号查 `confirmation_runs`。`returned` 仅表示助手已返回，不代表外部变更成功。连续 5 次短时崩溃时，告警需要配置 `WATCHDOG_NOTIFY_SCRIPT` 环境变量指向的通知脚本和 Node；发送失败请检查 `data/watchdog.log`。

发布前在项目根目录运行 [bin/check-release](./bin/check-release)。它检查工作树中尚未纳入 Git 的运行文件、脚本语法，并从已跟踪的工作树文件构建临时副本，用占位配置进行入口导入和单元测试。不启动线上连接，不代替飞书测试群验收。

## 文档链接

- [机器人技能说明](./skills/README.md)
