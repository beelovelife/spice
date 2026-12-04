# Spice

[官网](https://spiceagent.vercel.app/) · [GitHub](https://github.com/beelovelife/spice)

> 一个使用 Python 构建的本地通用 Agent 与可扩展 Agent Harness，提供 CLI / TUI 两种交互形态，支持多 LLM provider、受控工具与沙箱、可恢复会话、上下文压缩、技能（skills）、MCP 与本地扩展（extensions）。

Spice 强调架构边界清晰、运行链路可追踪、会话可恢复、工具受控。整体心态是「核心稳、能力放边缘」：默认尽量从 CLI 命令、skill、扩展、配置项接入新能力，避免把 agent loop 写成万能大文件。

---

## ✨ 主要特性

- **多 provider 支持**：内置 OpenAI、DeepSeek、Anthropic、Gemini 等模型，包括 Claude Haiku 4.5、Sonnet 4.6 与 Opus 4.8，统一通过模型注册表与 `~/.spice/settings.json` 管理。
- **双前端体验**：`spice` / `spice chat` 走基于 `prompt_toolkit` 的交互式 CLI，`spice tui` 进入 Textual 全屏 TUI；二者复用同一套 agent、session 服务和 command registry。
- **流式 agent loop**：明确的 `prompt → turn_start → assistant stream → tool calls → tool results → turn_end → agent_end` 事件流，UI、会话持久化、trace 都挂在事件上。
- **受控工具体系**：内置 `file`、`bash`、`web`、`skill`、`memory`、`subagent` 等工具集合，统一 schema / 执行 / 错误结构，支持 read-only 模式与确认门。
- **会话持久化与树状历史**：默认使用可读的 JSONL 文件，也可切换 SQLite；支持 `resume`、`rewind`、`prune`、`workspaces` 等管理命令。
- **受控执行环境**：默认在本机 workspace 策略下执行，也可使用 Docker sandbox 隔离命令运行。
- **上下文压缩**：手动 `/compact` 与自动 compaction，配合可序列化上下文与摘要原因。
- **Skills 与 Extensions**：`~/.spice/skills/` 沉淀工作流，`~/.spice/extensions/*.py` 提供可信本地扩展，能注册工具、slash command 与 hook。
- **MCP 客户端**：通过 stdio 或 Streamable HTTP 连接 MCP Server，将发现的工具接入统一 Tool、确认、trace 与超时链路。
- **长任务与子代理**：内置 long task 状态机和 `spawn_subagents` 工具，可在主 agent 中分发子任务。
- **诊断友好**：`spice doctor` 汇总运行环境、模型、存储、工具、skills、extensions 与 MCP 状态；`spice tools` 展示当前工具能力和确认要求。

---

## 🚀 快速开始

### 1. 环境要求

- Python `>= 3.11`
- [`uv`](https://docs.astral.sh/uv/) 管理安装、依赖与虚拟环境
- Git（从 GitHub 安装或参与开发时需要）
- macOS / Linux（Windows 未做覆盖测试）

```bash
uv --version
python3 --version
```

尚未安装 uv 时：

```bash
curl -LsSf https://astral.sh/uv/install.sh | sh
```

### 2. 安装 Spice

推荐安装为隔离的全局工具，之后可以在任意工作目录直接运行 `spice`：

```bash
uv tool install git+https://github.com/beelovelife/spice.git
spice --version
```

需要查看或修改源码时：

```bash
git clone https://github.com/beelovelife/spice.git
cd spice
uv sync
source .venv/bin/activate
spice --version
```

若希望在任意目录运行正在修改的本地源码，可在项目目录安装 editable 全局工具：

```bash
uv tool install --editable .
```

此后修改 Python 源码会在下次启动 `spice` 时生效。全局工具环境与项目 `.venv` 独立：
`uv sync` / `uv run` 更新项目环境，新增或调整依赖后还需在项目目录执行
`uv tool install --force --editable .`，同步全局工具依赖。
若使用浏览器工具，则安装或同步时使用 `uv tool install --force --editable '.[browser]'`，保留浏览器可选依赖。

#### 更新 Spice

通过 `uv tool` 安装后，使用以下命令升级到最新版本：

```bash
uv tool upgrade spice
```

如果升级后仍未拉取到最新代码，可以绕过 uv 本地缓存，强制从 GitHub 重新安装：

```bash
uv tool install --force git+https://github.com/beelovelife/spice.git
```

### 3. 配置 API Key

首次使用可先配置 OpenAI 或 DeepSeek。Spice 优先读取环境变量，未命中时读取 `~/.spice/secrets.json`：

```bash
export OPENAI_API_KEY="sk-..."
# 或
export DEEPSEEK_API_KEY="sk-..."
```

也可以创建私有密钥文件：

```json
{
  "OPENAI_API_KEY": "sk-...",
  "DEEPSEEK_API_KEY": "sk-..."
}
```

模型 profile 保存时会保留 `${VAR}` 引用，并移除旧的内联明文。需要继续使用旧密钥时，可将值放入环境变量或 `secrets.json`，并在 profile 中指定 `api_key_env`。

支持的密钥如下：

| Provider  | 环境变量                                  |
|-----------|-------------------------------------------|
| openai    | `OPENAI_API_KEY`                          |
| deepseek  | `DEEPSEEK_API_KEY`                        |
| anthropic | `ANTHROPIC_API_KEY`                       |
| gemini    | `GEMINI_API_KEY` 或 `GOOGLE_API_KEY`      |
| tavily    | `TAVILY_API_KEY`                          |

### 4. 选择模型

进入交互式 CLI 后运行 `/models`，或通过命令设置默认模型：

```bash
spice models
spice config set default-model gpt-5.1
```

也可以在 `~/.spice/settings.json` 中定义 profile。API key 不应写入该文件：

```json
{
  "defaultModel": "deepseek-v4-pro",
  "models": {
    "deepseek-v4-pro": {
      "provider": "deepseek",
      "model": "deepseek-v4-pro",
      "baseUrl": "https://api.deepseek.com",
      "protocol": "openai-responses",
      "temperature": 0.2
    }
  }
}
```

同一 Provider 下可以集中配置端点、协议和凭据引用。

```json
{
  "defaultModel": "gateway/compact-model",
  "providers": {
    "gateway": {
      "baseUrl": "https://llm.example.test/v1",
      "protocol": "openai-responses",
      "apiKey": "${GATEWAY_API_KEY}",
      "models": ["compact-model", {"id": "vision-model", "supportsVision": true}],
      "modelOverrides": {
        "compact-model": {"outputTokens": 4096}
      }
    }
  }
}
```

模型依次应用 Provider 默认值、模型声明、`modelOverrides` 和旧顶层 `models` profile 中显式写出的字段。
`apiKey` 可引用环境变量，也可以直接用 `api_key_env` 指定变量名。密钥放在环境变量或 `secrets.json`。
`spice models` 查看注册结果，`spice doctor --verbose` 查看配置诊断。

Flash 的当前 API 模型名为 `deepseek-flash`，对应 DeepSeek V4.1 Flash；可在 `/models` 中选择 `deepseek/deepseek-flash`。旧 `deepseek-v4-flash` 选择仍可解析到新版。内置 Flash 费用按官方峰时费率估算，非峰时实际费用更低，详见 [DeepSeek 模型与价格](https://api-docs.deepseek.com/quick_start/pricing/)。

### 5. 运行

```bash
spice                           # 交互式 CLI
spice tui                       # Textual 全屏 TUI
spice tui --legacy              # 临时回退到旧 prompt_toolkit TUI
spice run "你好，介绍一下自己" # 单次 prompt
```

从未激活的源码环境运行时，在上述命令前加 `uv run`：

```bash
uv run spice
uv run spice tui
uv run spice run "你好，介绍一下自己"
```

---

## 🧭 命令一览

### 顶层命令

| 命令                                | 说明                                                |
|-------------------------------------|-----------------------------------------------------|
| `spice`                             | 进入交互式 CLI（默认入口）                          |
| `spice chat`                        | 显式进入交互式 CLI                                  |
| `spice tui`                         | 进入全屏 TUI                                        |
| `spice tui --legacy`                | 临时使用旧 prompt_toolkit TUI                       |
| `spice chat --trace`                | 交互式 CLI，并记录本次启动的多轮 trace              |
| `spice tui --trace`                 | 全屏 TUI，并记录本次启动的多轮 trace                |
| `spice run "<prompt>"`              | 单次执行 prompt，stdout 保持脚本化                  |
| `spice run "<prompt>" --trace`      | 单次执行并写入结构化 runtime trace                  |
| `spice trace inspect <path.json>`    | 查看 trace 的步骤、工具结果、usage 和事件           |
| `spice resume <session-id>`         | 按 id 恢复一个会话                                  |
| `spice models`                      | 列出 provider/model 与当前配置、API key 状态        |
| `spice doctor [--json] [--verbose]` | 本地检查配置、模型、存储、工具与扩展，不请求模型    |
| `spice tools [--json]`              | 列出内置工具、状态、风险等级和确认要求              |
| `spice tools show <name>`           | 查看单个工具的完整状态和参数 JSON Schema            |
| `spice logs [--tail N] [--path]`    | 查看 Spice 运行日志路径与最近日志                   |
| `spice --version` / `-v`            | 显示版本                                            |
| `spice --debug`                     | 开启调试日志                                        |

主 agent 每次用户请求最多执行 100 轮模型/工具交互。预算用尽后，会额外尝试一次不调用工具的收尾请求
（最多 2,048 输出 tokens、30 秒，不重试），整理已记录的进展、验证状态和剩余工作；失败时使用本地执行记录摘要。
CLI/TUI 将其显示为“暂停待继续”，已完成的工具结果和续跑检查点会保存到当前会话。在同一会话输入“继续”，
或恢复该会话后继续输入，即可接着处理。正常结束和执行失败分别记录为 `completed`、`failed`，预算用尽记录为 `paused`；
`completed` 表示本轮正常结束，验证是否通过仍以验证记录为准。
`spice run` 的退出码为：`0` 正常结束、`1` 执行失败、`2` 预算用尽待继续、`130` 中断；
`--json` 的 `turn_end` 事件包含 `status` 和可选的 `checkpoint`。

已通过 `/task <目标>` 或 `/goal <目标>` 启动长任务时，使用 `/task continue [补充说明]` 或
`/goal continue [补充说明]` 发起一次受控续跑。恢复会话后也使用同一命令。运行中按 Ctrl+C 可停下当前这轮。
中断或需要用户决策后，补充说明再继续。`/task cancel` 结束当前长任务。`/task status` 查看剩余额度、
停止原因、已记录 Token 和费用。

每个长任务默认可续跑 12 次。同一会话默认可续跑 24 次，在 `settings.json` 中用
`max_session_continuations` 调整。额度在模型请求前扣除，回退分支后仍计入同一会话。
`long_task_usage_limits` 可设置 `task_tokens`、`session_tokens`、`task_cost_usd` 和
`session_cost_usd`。仅当已记录用量或费用达到阈值时，才拦截下一次续跑。单个请求仍由模型输出上限约束，
请求结束后才可能取得用量，实际费用以 Provider 账单为准。状态会标出缺少用量或费率的请求。

### 会话管理（`spice sessions`）

| 子命令                                              | 说明                                                |
|-----------------------------------------------------|-----------------------------------------------------|
| `spice sessions [--limit N] [--all]`                | 列出当前 cwd 的会话（可跨 cwd）                     |
| `spice sessions show <id> [--tree] [--raw]`         | 查看会话历史或树状结构                              |
| `spice sessions rewind <id> <entry-id>`             | 把当前 leaf 指针移到某个 entry                      |
| `spice sessions stats [--all]`                      | 会话数量、空会话数、存储路径等指标                  |
| `spice sessions workspaces`                         | 列出有过会话的所有工作目录                          |
| `spice sessions delete <id> [--yes]`                | 删除单个会话                                        |
| `spice sessions prune --keep-recent N \| --before … \| --from … --to … \| --all-sessions [--yes]` | 按规则批量清理 |

### 配置（`spice config`）

| 子命令                              | 说明                                                |
|-------------------------------------|-----------------------------------------------------|
| `spice config show`                 | 打印当前配置和 settings/secrets 路径                |
| `spice config path`                 | 仅打印配置文件路径                                  |
| `spice config get <key>`            | 读取某个配置项                                      |
| `spice config set <key> <value>`    | 设置模型、密钥、memory、storage、工具运行参数和模型路由 |

支持的配置键包括：

- `default-model`、`api-key`
- `memory.enabled`、`logging.retention_days`
- `storage.backend`、`storage.sqlitePath`
- `tools.max_concurrency`、`tools.default_timeout_seconds`
- `modelRouting.requestTimeoutSeconds`
- `modelRouting.retry.enabled`、`modelRouting.retry.maxAttempts`
- `modelRouting.fallback.enabled`、`modelRouting.fallback.profiles`

`--debug` 提升标准运行日志级别；`run --trace` 生成结构化运行轨迹。

`tools.default_timeout_seconds` 是未声明专用时限的工具的默认值。Bash 的命令默认时限为 30 秒，单次 `timeout` 可指定 1 至 600 秒。执行器另外留出收尾和落盘时间。子代理并行批次的时限为 600 秒。

`modelRouting.requestTimeoutSeconds` 可用 `spice config set` 设置为 1 至 3600 秒或 `off`，默认为 `off`。该时限覆盖每次模型请求从启动到流结束。OpenAI 兼容端点与 Anthropic 的连接和流读取仍由各自 SDK 控制，Gemini 使用其 SDK HTTP 配置。超过 Spice 的总时限会返回 `timeout`，是否重试由现有流式路由规则决定。

交互执行过程中，TUI 可用 `Esc` 或 `Ctrl+C` 取消当前模型/工具调用并继续会话；普通 CLI 可用 `Ctrl+C`。取消不会回滚工具已经产生的文件或外部副作用。Textual TUI 在工作时仍可继续输入，提交的内容会进入可见队列；provider 返回的 Thinking 会在流式阶段展开，完成后自动折叠并可点击重新展开。普通 CLI 会把完成的 Thinking 收成摘要，可通过 `/thinking` 查看最近一段全文。

### Sandbox（`spice sandbox`）

| 子命令                              | 说明                                                |
|-------------------------------------|-----------------------------------------------------|
| `spice sandbox status`              | 查看当前 workspace 的执行模式与后端状态             |
| `spice sandbox init`                | 创建、启动并检查 Docker sandbox；本机模式直接 ready |
| `spice sandbox exec "<command>"`    | 通过当前 sandbox 后端执行 shell 命令                 |
| `spice sandbox stop`                | 停止 Docker 容器；workspace/local 模式不支持 stop   |

Docker 默认复用当前工作区的持久容器。配置 `sandbox.docker.persist=false` 后，每个会话使用独立容器并在关闭时回收。沙箱镜像需提供 Bash 和 GNU `timeout`，用于控制容器内的工具命令时限。

Docker 初始化或执行失败时，Spice 停止该次执行。旧配置若启用了 `sandbox.docker.fallback_to_local`，启动时会报错并提示删除该字段或设为 `false`。

### Storage（`spice storage`）

默认使用 `~/.spice/sessions/` 下的 JSONL 文件。切换 SQLite 时：

```bash
spice config set storage.backend sqlite
spice config set storage.sqlitePath ~/.spice/spice.db
spice storage init
```

超长工具输出保存在 `~/.spice/tool-results/` 的会话子目录，可在该会话内通过 `read_tool_output` 分段读取。重置或删除会话时会清理对应产物，也兼容工作区 `.spice/tool-results/` 下的旧产物。

### 技能（`spice skills`）

| 子命令                                  | 说明                                                |
|-----------------------------------------|-----------------------------------------------------|
| `spice skills list`                     | 列出当前可用 skill（来源、优先级、触发词）          |
| `spice skills view <name> [-f file]`    | 查看 SKILL.md 或 skill 目录下的某个文件             |
| `spice skills doctor`                   | 显示 skill 加载诊断（冲突、解析失败等）             |

### MCP（`spice mcp`）

Spice 从 `~/.spice/settings.json` 的 `mcpServers` 读取全局服务器，并兼容项目级 `.mcp.json`。项目级 stdio 和 Streamable HTTP 服务都需要信任配置。未授权的同名项目服务会保留全局服务可用。

```json
{
  "mcpServers": {
    "filesystem": {
      "command": "npx",
      "args": ["-y", "@modelcontextprotocol/server-filesystem", "."]
    },
    "remote": {
      "url": "https://example.com/mcp",
      "headers": {"Authorization": "Bearer ${REMOTE_MCP_TOKEN}"}
    }
  }
}
```

密钥放在环境变量或 `~/.spice/secrets.json`，配置中通过 `${VAR}` 引用。项目服务先确认配置和变量授权，再解析变量。项目 HTTP URL 使用固定地址，凭据引用放在 headers。可用 `tools.readOnly` 显式列出允许免确认并在 plan 模式使用的工具名称。项目级工具许可随服务配置一起确认。

| 命令 | 说明 |
|---|---|
| `spice mcp list` | 列出全局与项目 MCP 配置的安全摘要 |
| `spice mcp add <name> --command ... --arg ...` | 添加全局 stdio Server |
| `spice mcp add <name> --url ...` | 添加全局 Streamable HTTP Server |
| `spice mcp test <name>` | 连接并检查 Server |
| `spice mcp tools <name>` | 查看发现的工具及确认策略 |
| `spice mcp enable\|disable <name>` | 启用或禁用全局 Server |
| `spice mcp remove <name>` | 删除全局 Server |
| `spice mcp trust <name>` | 信任当前项目的 MCP 服务配置和所列授权 |

交互模式使用 `/mcp` 查看连接状态，使用 `/mcp reload` 重载配置和工具。

### 长期记忆（`spice memory`）

| 子命令                  | 说明                                                |
|-------------------------|-----------------------------------------------------|
| `spice memory status`   | 显示记忆历史、游标、容量等状态                      |
| `spice memory enable`   | 开启长期记忆                                        |
| `spice memory disable`  | 关闭长期记忆                                        |
| `spice memory distill`  | 触发一次记忆萃取（把会话总结写入 MEMORY.md）        |

---

## 💬 交互式 Slash Commands

进入 `spice` / `spice chat` / `spice tui` 后，输入 `/` 触发命令补全：

| 命令                | 说明                                                |
|---------------------|-----------------------------------------------------|
| `/models`           | 选择 provider/model，并更新当前会话                 |
| `/sessions`         | 浏览当前 cwd 的会话列表                             |
| `/resume`           | 打开会话选择器，恢复某个历史会话                    |
| `/clear`            | 清空可见对话（不删除会话）                          |
| `/reset`            | 确认后清空当前会话所有消息                          |
| `/delete [id|current]` | 删除会话（默认 current）                         |
| `/history [--tree|--raw]` | 查看当前会话历史                              |
| `/rewind <entry-id>`| 把当前 leaf 指针移到某个 entry                      |
| `/tools`            | 查看内置工具与启用状态                              |
| `/mcp [reload]`     | 查看 MCP 连接状态，或重载服务器和工具               |
| `/settings`         | 当前交互设置（模型、reasoning、工具开关、输出模式） |
| `/thinking`         | 查看最近一次已折叠的 provider reasoning             |
| `/cost`、`/usage`   | 查看当前会话的 token usage 与预估费用               |
| `/subagent [on|off|status]` | 控制子代理工具开关                          |
| `/compact [status|focus]`  | 手动压缩上下文                              |
| `/memory [project|global|all|status|show ...]` | 萃取或查看长期记忆       |
| `/plan [task|execute|cancel]` | 进入只读 plan 模式或规划任务             |
| `/task <objective\|status\|continue [instruction]\|cancel\|complete>` | 长任务管理 |
| `/goal <objective\|status\|continue [instruction]\|cancel\|complete>` | 长期目标管理 |
| `/skills`           | 列出已安装 skill                                    |
| `/skill:<name> [任务说明]` | 加载 skill 并启动当前 agent 执行工作流          |
| `/skill --show <name>` | 仅查看 skill 内容，不启动模型调用                |
| `/help`             | 显示所有 slash command                              |
| `/quit`             | 退出                                                |

CLI 与 TUI 复用 command registry 和会话服务；少量界面相关的选择与渲染逻辑由各自前端实现。

上下文容量保护会在首次模型请求前，以及完整工具轮次结束、下一次请求前检查预算，估算包括消息、运行时状态、临时 reasoning 和工具 schema。主会话超预算时先保存进度，再压缩旧历史，保留完整的 tool call/result 配对；压缩失败、没有安全分界或压缩后仍超预算时，以 `context_limit` 停止，不再继续调用主模型。已完成操作不会回滚，历史仍可恢复；可通过 `/compact`、减少输入或切换更大窗口模型后继续。子代理暂不自动压缩，超预算时返回错误。该保护依赖模型的 `context_window` 配置与轻量 token 估算，不是 provider 精确计数。

图片按需进入模型输入：新上传的图片、`view_image` 和 `browser_check` 返回的图片供下一次模型回复使用，同轮多张图片一起发送；模型回复后，后续请求只保留文字与工具结果，不再累计发送旧图片。失败请求的重试仍携带尚未获得回复的图片。会话原始图片记录继续保留；需要再次查看时，模型重新调用图片或浏览器工具。CLI、TUI、子代理及恢复的会话使用同一规则。

`browser_check` 默认只连接公网地址。检查本地开发站点时，在用户 `settings.json` 的 `tools.browser.allowed_private_origins` 写入允许的源，例如 `["http://127.0.0.1:3000"]`。跳转和页面资源也按各自的源校验。

执行错误作为独立会话事件保存，不进入模型消息上下文。CLI/TUI 重新进入或 `/resume` 恢复会话时，按当前分支的原始顺序展示“历史错误”，后续成功的回复不会抹去先前的失败记录。旧会话只有失败状态、没有具体错误文本时，会显示失败提示并指向运行日志。

验证通过与失败都绑定代码指纹及执行环境。代码或环境变化后，旧失败变为“证据过期，需复验”，保留原始失败记录；当前版本上的失败仍会阻止验证通过。收尾摘要包含需要关注的检查命令、退出码和原因。结构化编辑工具返回 `changed`、`files_changed` 等实际变更信息，无变化时不重复写盘；普通 bash 的退出码不作为文件变更或任务进展的证明。

---

## 🧩 内置工具集

工具按集合（toolset）注册，可通过 `/tools` 查看启用状态：

| Toolset    | 工具                                                                                          |
|------------|-----------------------------------------------------------------------------------------------|
| `core`     | `get_current_time`                                                                            |
| `file`     | `list_dir`、`read_file`、`read_files`、`write_file`、`edit_file`、`apply_patch`、`search_files` |
| `bash`     | `bash`                                                                                        |
| `web`      | `web_search`（依赖 Tavily）                                                                   |
| `skill`    | `skills_list`、`skill_view`                                                                   |
| `memory`   | `memory`                                                                                      |
| `subagent` | `spawn_subagents`                                                                             |

所有工具走统一的 `Tool` 协议（`schema` + `execute`），错误结构统一为结构化 `tool_error`。read-only 集合（如 `list_dir`、`read_file`、`web_search`、`skill_view` 等）默认无需确认门，写操作类工具（`write_file`、`edit_file`、`apply_patch`、`bash`）会触发确认提示。

---

## 🪄 Skills

Skill 是 Markdown 描述的复用工作流。Spice 从以下位置加载 `<name>/SKILL.md`，同名时后列来源覆盖前列来源：

1. 用户级：`~/.spice/skills/<name>/SKILL.md`
2. 项目级：从当前目录向上查找最近的 `.spice/skills/<name>/SKILL.md`，使用已授信目录中的项目技能
3. 显式路径：通过 `--skill-path` 或 API 提供的 skill 文件/目录

项目级 `SPICE.md` 和 skills 共用工作区信任。审阅项目内容后，可用 `spice trust-workspace <目录>` 授信，使用 `--revoke` 撤销。目录应为这些项目配置所在的根目录。

每个 skill 支持 `description`、`triggers`、`always` 等 frontmatter，可被模型通过 `skills_list` / `skill_view` 工具检索查看，或通过 `/skill:<name> [任务说明]`（也支持 `/skill <name> [任务说明]`）直接触发。调用会把技能说明、资源目录及可选任务说明交给当前 agent，继续遵守当前会话的模式、工具权限与确认要求；使用 `/skill --show <name>` 或 `spice skills view <name>` 可仅查看内容，不启动模型调用。

---

## 🔌 Extensions

Extension 使用可信本地 Python 代码，扫描路径：

- `~/.spice/extensions/*.py`
- `~/.spice/extensions/<name>/{__init__.py,extension.py,main.py,index.py}`

Extension 入口暴露 `extension(api)` / `activate(api)` / `default(api)`，可：

- `@api.tool(...)` 装饰函数并注册模型可调用工具（参数 schema 可从类型注解推导，也可显式传入）
- `api.command(...)` 注册 slash command
- `api.on(...)` 注册 hook（`input`、`tool_call_start`、`tool_call_end` 等）

Agent runtime 事件（`agent_start`、`turn_start`、`text_delta`、`assistant_message`、`tool_execution_start/end`、`agent_end`、`agent_error`）会转发给 extension observer hook。Extension 与 Spice 进程同权限运行；后续若加载项目内 extension，会先补 project trust。

---

## 🗂️ 项目结构

```text
spice/
├── agent/        agent loop、事件、会话内状态、compaction、plan/long task、subagent
├── cli/          typer 命令、prompt_toolkit 交互、rich 渲染
├── extensions/   本地 Python 扩展加载与 hook 分发
├── llm/          provider、模型注册、消息转换、streaming
│   └── providers/  openai / anthropic / gemini 等具体实现
├── mcp/          MCP 配置、连接管理、工具适配与项目信任
├── sandbox/      local / workspace / Docker 执行环境与策略
├── skills/       skill 加载与读取
├── storage/      文件与 SQLite 应用状态存储
├── tools/        工具 base、registry 与 file/bash/web/memory/subagent/skill 实现
└── tui/          Textual 全屏 TUI 与临时 legacy 回退
tests/            行为与回归测试
```

依赖方向：`cli` / `tui` → `agent` → `tools` / `llm`；`llm` 不感知 CLI、会话文件和 UI；事件是层与层之间的边界。

---

## 🧪 开发与测试

```bash
# 运行全部测试
uv run pytest

# 运行单个文件
uv run pytest tests/spice/agent/test_loop.py

# 调试模式下运行 CLI
uv run spice --debug
```

测试约定：

- 优先覆盖**事件顺序、会话格式、provider 转换、工具执行、compaction、stdout 清洁度**等行为。
- 不冻结实现细节，避免大段 mock。
- TUI / CLI 共享逻辑应同时被两端的测试覆盖。

## 📄 许可证

本项目基于 [Apache License 2.0](LICENSE) 开源。
