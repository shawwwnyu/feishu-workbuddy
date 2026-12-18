# WorkBuddy Skills

本目录存放 WorkBuddy 的可复用技能（SOP），由 [`skills_loader.py`](../skills_loader.py) 在启动时加载。

## 组织方式

同时支持两种结构：

- **单文件技能**：`skills/<id>.md`（适合轻量 SOP）
- **目录型技能**：`skills/<id>/SKILL.md`（适合中大型技能，后续可按需扩展 `references/`、`assets/`、`scripts/`）

每个技能文件顶部使用 YAML frontmatter 声明元数据：

```yaml
---
id: skill-id
name: 技能名称
description: 一句话说明用途
agents:        # 留空 [] 表示所有助手均可触发
  - docs
triggers:      # 命中关键词自动加载；也可通过 /skill <id> <需求> 显式调用
  - 关键词1
---
```

## 当前技能清单

| ID | 名称 | 适用助手 | 触发场景 / 用途 |
| --- | --- | --- | --- |
| `daily-inbox-briefing` | 每日待办与消息简报 | `inbox` | 按偏好过滤噪音群聊，提炼紧急待办与行动项 |
| `meeting-to-wiki` | 会议纪要沉淀知识库 | `docs` | 将会议/零散讨论结构化写入飞书知识库 |
| `lark-doc-writing` | 飞书知识库文档编写与迭代 | `docs` | 持续维护/迭代飞书文档，先读后改、结构与表格规范 |
| `lark-message-format` | 飞书消息与通知起草 | `general`, `inbox`, `docs` | 起草符合飞书卡片阅读体验的通知、进展同步与行动提醒 |
| `clarify-question` | 结构化澄清与路径确认 | 全部助手 | 单维度、互斥编号选项 + 推荐理由的高效澄清协议 |
| `progress-status` | 结构化进度汇报 | 全部助手 | 统一进度条 + `Completed / In progress / Next / Risks` 汇报格式 |
| `comparison-report` | 方案与产品横向对比报告 | `general`, `docs` | 技术选型、方案对比与竞品分析，事实与推荐分离 |
| `engineering-doc` | 工程文档与操作手册编写 | `general`, `docs` | Spec / RCA 复盘 / Runbook 变更手册 / 开发指南 |
