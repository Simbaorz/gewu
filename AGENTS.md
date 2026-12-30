# Gewu 内核仓库规范

本仓库为业务中立的 Agent Runtime Monorepo，使用 Python `uv workspace` 管理。

## 工作区结构

- `packages/gewu-core/`：配置、日志、数据库、Redis、HTTP 等通用基础设施，不包含 Agent 执行规则与业务方逻辑。
- `packages/agent-runtime/`：业务中立的 Agent Runtime、工具与 ToolSet、Workspace、Skill、Scene、上下文压缩、热更新回调与单轮耗时采集。
- 不为 `packages/*` 内部单独增设 `AGENTS.md`。

## 工程边界

- 单向依赖：业务方（Subscriber）可依赖 Gewu，Gewu 绝不可依赖任何业务方代码、模型或术语。
- Runtime Core 不处理入站 HTTP，不负责调用方身份认证与业务权限判定。
- Runtime 归属统一通过 `subscriber_id + principal_id + principal_type` 表达。
- Runtime Workspace 仅表达逻辑路径、挂载与能力，不建模业务组织树或层级关系。
- 执行配置热更新与策略扩展通过显式 Hook / Policy 对象注入，禁止隐式全局可变状态泄漏到业务方。

## 工作原则与编码约束

- 先想后改、简洁优先、精准改动、结果可验证、不留废弃兼容逻辑。
- Python 最低版本 3.12；Pydantic 模型统一使用 V2 写法（`model_validate`、`model_dump`、`ConfigDict`、`field_validator`、`model_validator`）。
- 禁止修改自动生成产物、真实配置文件或无关锁文件；仅在依赖元信息变化时更新 `uv.lock`。
- `docs/` 目录已纳入 `.gitignore`（仅用于本地参考资料），严禁将过程性文档（QA 日志、审计草稿、临时截图等）提交到 Git。

## 验证命令

引入新行为或修复缺陷时优先补充测试，修改后执行：

```bash
uv run black packages tests --check
uv run ruff check packages tests
uv run mypy
uv run pytest
uv lock --check
uv build --all-packages
```
