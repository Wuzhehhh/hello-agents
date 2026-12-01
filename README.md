# Hello-Agents

一个从零手写的轻量级 AI Agent 框架，用于学习和实践 LLM 应用开发。

项目基于《Hello-Agents》教材，按章节逐步实现了一个具备**生产级能力**的 Agent 框架，覆盖从最基础的「大模型调用」到「多智能体协作」「可观测性」的完整链路。

## ✨ 核心能力

| 模块 | 能力 |
|------|------|
| **ReAct 推理** | 让模型「思考 → 调用工具 → 观察结果 → 继续思考」，直到给出最终答案 |
| **工具系统** | 可插拔的工具基类，内置计算器、天气查询、知识库检索、Agent 工具（把另一个 Agent 当工具用） |
| **RAG 检索增强** | 基于 sentence-transformers 的向量检索，实现本地知识库问答 |
| **多智能体** | 简单多智能体 + 编排器（Orchestrator）两种协作模式 |
| **评测系统** | 测试用例（EvalCase）+ 评测器（Evaluator）+ LLM 作为裁判（LLM Judge） |
| **可观测性** | 结构化日志、trace_id 全链路追踪、指标统计（成功率 / 延迟 / P95 / LLM 与工具调用次数） |
| **工程健壮性** | 超时控制、失败重试、多服务商自动检测（DeepSeek / OpenAI / ModelScope / 智谱 / Ollama） |

## 📁 项目结构

```
hello-agents/
├── hello_agents/              # 框架核心
│   ├── core/                  # LLM 客户端、消息、配置、Agent 基类
│   ├── agents/                # simple / react / multi_agent 三种 Agent
│   ├── tools/                 # 工具系统（base + builtin）
│   ├── evaluation/            # 评测用例、评测器、LLM 裁判
│   └── observability/         # 日志、trace_id、指标统计
├── examples/                  # 14 个可运行示例，对应各章节
├── requirements.txt
└── .env.example               # 环境变量模板
```

## 🚀 快速开始

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 配置 API Key

```bash
# 复制模板并填入你的真实 Key
cp .env.example .env
```

`.env` 内容示例：

```bash
DEEPSEEK_API_KEY=sk-你的key
LLM_BASE_URL=https://api.deepseek.com
LLM_MODEL_ID=deepseek-chat
```

> 框架会自动检测服务商，也支持 OpenAI、ModelScope、智谱、Ollama 等 OpenAI 兼容接口。

### 3. 运行示例

```bash
# 最基础的 Agent
python examples/quick_start.py

# ReAct 推理 + 工具调用
python examples/test_react.py

# RAG 知识库问答
python examples/test_rag_toy.py

# 多智能体协作
python examples/test_multi_agent.py

# 评测系统
python examples/test_eval.py

# 可观测性（日志 + trace_id + 指标）
python examples/test_observability2.py
```

## 🧠 核心设计

**ReAct 循环**：Agent 收到任务后进入「思考 → 行动 → 观察」循环，模型决定是否调用工具、调用哪个工具、传什么参数，工具执行后把结果喂回模型，直到模型认为可以给出最终答案。

**trace_id 追踪**：每次请求通过 `contextvars` 生成唯一 trace_id，贯穿所有日志，方便在海量日志中定位单次请求的完整调用链。

**LLM 作为裁判**：评测时用更强的模型对回答质量打分，实现自动化、可扩展的评测闭环。

## 📖 学习路线

本项目对应《Hello-Agents》教材章节：

1. LLM 基础调用 → 2. 消息与对话 → 3. Agent 基类 → 4. 工具系统 → 5. ReAct → 6. RAG → 7. 多智能体 → 8. 评测 → 9. 可观测性 → ...

## ⚠️ 安全提示

`.env` 文件包含真实 API Key，已被 `.gitignore` 排除，**切勿提交到仓库**。如果你曾误提交过 Key，请立即到服务商后台重置。

## 🗓️ 学习记录

- [x] 2026-12-01 完成 Git / GitHub 首次提交练习
