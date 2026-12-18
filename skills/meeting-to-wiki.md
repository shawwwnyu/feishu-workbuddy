---
id: meeting-to-wiki
name: 会议纪要沉淀知识库
description: 将零散讨论或会议记录结构化整理并写入飞书知识库。
agents:
  - docs
triggers:
  - 会议纪要
  - 会议记录
  - 纪要沉淀
  - 沉淀到知识库
  - 智能纪要
  - /docx/
  - 云文档
  - 妙记
  - /minutes/
  - 会议录音
  - 转写
---
执行「会议纪要沉淀知识库」高标准流程：

0. **先按链接类型精准读取原文（严禁空转重试）**：
   - 收到 `/docx/` 或 `/docs/` 链接（例如飞书「智能纪要」云文档）时，**直接调用 `doc_read`** 读取全文（若需要进一步核实原话，可再对其中关联的 `/minutes/` 链接调用 `minutes_read`）。
   - 收到飞书妙记链接（`/minutes/...`）或 `minute_token` 时，**直接调用 `minutes_read`** 读取标题、AI 总结、待办、章节与逐字稿全文；若未给链接，可先调用 `minutes_search` 定位（最多尝试 2 次，搜不到即停止并告知用户）。
   - 基于真实发言与原文提炼整理，禁止凭空编造。
   - 若用户只要求“根据链接写会议记录 / 总结会议内容”而未明确要求写入知识库，先直接输出结构化纪要并在末尾询问是否需要写入知识库「会议纪要」目录；若用户明确要求写入/整理到文档/沉淀到知识库，继续执行下方入库流程。

1. **先查目录并锁定归属父节点（禁止随手放根目录）**：
   - 先调用 `wiki_list(recursive=true)` 查看现有知识库目录结构。
   - 如果已有 `会议纪要`（或明确对应的项目/例会目录）作为父节点，直接以该节点为 `parent_node_token` 创建。
   - 如果用户未指定目录且知识库里还没有 `会议纪要` 父目录（或存在多个候选目录拿不准），**先停止创建并用 2–3 个编号选项询问用户**（例如：`1. 新建「会议纪要」父目录并将本篇归入其下（推荐）` / `2. 放入已有某目录` / `3. 暂放根目录`），等用户确认后再写入。

2. **内容提炼纪律（绝不机械复述原话）**：
   - 把零散速记重组为管理层和执行人一眼能扫懂的结构：**会议结论 → 里程碑时间表 → 分负责人/管线进展表 → 待跟进行动项 → 风险与待确认事项**。
   - 严禁把每个 `@负责人` 机械拆成一排碎三级标题配单行文本；多人的进展/数据/计划一律用**表格**横向对齐展示。
   - 保留所有真实数字、模型名、管线名与时间点，不编造未提及细节；关键字段（如 DDL、负责人、扩容方案）未说明时显式标 `待确认`。
   - 正文开头**不要重复**页面 `title`。

3. **使用飞书原生 DocxXML 输出高可读版式**：
   直接将以下结构的 DocxXML 传入 `wiki_create(content=...)` / `wiki_update(content=...)`（注意：文本中的 `&` 写 `&amp;`，`<` 写 `&lt;`，红底风险高亮块统一用 `emoji="❗"` 不用 `⚠️`）：

   ```xml
   <callout emoji="📌" background-color="light-blue" border-color="blue"><p><b>会议核心结论</b></p><p>用 2–3 句概括本次会议的核心目标、关键时间节点与整体进展。</p></callout>
   <h2>关键里程碑</h2>
   <table><colgroup><col width="140"/><col width="140"/><col width="340"/><col width="200"/></colgroup><thead><tr><th background-color="light-gray"><p><b>节点</b></p></th><th background-color="light-gray"><p><b>时间</b></p></th><th background-color="light-gray"><p><b>目标与基线</b></p></th><th background-color="light-gray"><p><b>备注</b></p></th></tr></thead><tbody><tr><td><p>...</p></td><td><p>...</p></td><td><p>...</p></td><td><p>...</p></td></tr></tbody></table>
   <h2>分负责人进展与计划</h2>
   <table><colgroup><col width="120"/><col width="160"/><col width="280"/><col width="260"/></colgroup><thead><tr><th background-color="light-gray"><p><b>负责人</b></p></th><th background-color="light-gray"><p><b>模块 / 管线</b></p></th><th background-color="light-gray"><p><b>当前进展与数据</b></p></th><th background-color="light-gray"><p><b>下一步动作</b></p></th></tr></thead><tbody><tr><td><p>...</p></td><td><p>...</p></td><td><p>...</p></td><td><p>...</p></td></tr></tbody></table>
   <h2>待跟进行动项</h2>
   <checkbox done="false"><b>[负责人]</b> 具体行动项（时间节点 / 待确认）</checkbox>
   <h2>风险与待确认事项</h2>
   <callout emoji="❗" background-color="light-red" border-color="red"><p><b>风险与阻塞</b></p><ul><li><b>风险项</b>：影响说明与待确认动作</li></ul></callout>
   ```

4. **交付反馈**：
   - 完成后返回：**归属目录路径 + 页面标题 + 核心摘要 + 可点击的飞书知识库链接**。
   - 若观察到根目录下还有其他散落的旧会议纪要，文末顺手提示是否需要一并移动归档。
