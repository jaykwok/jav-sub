# 进阶设置与排错

[返回使用说明](../README.md) · [启动与下载](#启动与下载) · [API 翻译](#api-翻译) · [本地翻译](#本地翻译) · [翻译风格与词表](#翻译风格与词表) · [显卡与取消](#显卡与取消) · [结果与恢复](#结果与恢复) · [存储与清理](#存储与清理) · [配置校验](#配置校验) · [从源码运行](#从源码运行) · [反馈问题](#反馈问题)

本文补充 README 未展开的参数设置、命令行用法、排错方法与源码运行步骤。初次使用建议先按 [快速开始](../README.md#快速开始) 测试一个短视频。

## 启动与下载

### 程序窗口打不开

`jav-sub.exe` 默认以无黑窗桌面方式启动；如需排查启动异常或使用命令行，请使用同目录的 `jav-sub-cli.cmd`。

直接双击 `jav-sub-cli.cmd` 即可运行环境自检与修复，或在 PowerShell 中执行：

```powershell
.\jav-sub-cli.cmd --doctor
```

自检会检查程序文件、FFmpeg、NVIDIA CUDA 显卡、推理运行库与 Python 依赖，缺少依赖时自动补装。若提示程序文件不完整，按 [升级与模型更新](../README.md#升级与模型更新) 将同版本压缩包重新覆盖一次即可。

启动器常用参数：

| 参数 | 作用 |
| --- | --- |
| `--update` | 检查 GitHub Releases 最新稳定版并在线覆盖升级 |
| `--doctor` | 检查环境与依赖完整性，自动修复缺失依赖 |
| `--keep-console` | 打开主窗口后保留控制台，便于查看实时日志 |
| `--proxy <地址>` | 指定本次启动使用的 HTTP / HTTPS / SOCKS5 代理 |
| `--yes` | 安装、自检和升级过程中跳过交互确认 |
| `--reinstall` | 重新安装 `.venv` 运行环境 |
| `--install-only` | 仅执行安装、自检或升级，不打开主窗口 |

发布包本身约 100 MB（内置 FFmpeg / FFprobe），装齐 Python 环境、CUDA 运行库与默认模型后共占约 10 GB，请预留充足磁盘空间。

### 下载慢或连接失败

首次启动时程序会测速并询问是否配置代理。安装完成后，也可在控制台左侧展开 **网络代理**，选择 `http`、`https` 或 `socks5`，填写主机与端口后开启开关，点击 **测试连接** 验证 Hugging Face 连通性；如需使用 Hugging Face 镜像站，可在 `config/config.json` 中设置 `HF_ENDPOINT`。启动时也可直接通过命令行传入代理：

```powershell
.\jav-sub-cli.cmd --proxy http://127.0.0.1:7890
.\jav-sub-cli.cmd --proxy socks5://127.0.0.1:1080
```

### 在线升级

发布版支持在线一键升级（源码 Git 目录默认不覆盖更新，请直接使用 `git pull`）：

- **自动检测**：启动时默认后台查询 GitHub 最新正式版（忽略草稿与预发布版本）。可在右上角版本号弹窗关闭「启动时自动检测新版本」，或在 `config/config.json` 中设置 `"JAV_SUB_DISABLE_UPDATE_CHECK": "1"`。
- **轻量更新**：点击升级或运行 `jav-sub-cli.cmd --update` 时，若本机 `bin/`（FFmpeg 组件）SHA-256 与新版 `release-manifest.json` 一致，会自动仅下载不含 `bin/` 的 `jav-sub-update.zip`（约 8 MB，支持跨任意版本直接升级）；组件缺失、变更或轻量包不可用时自动回退下载完整 `jav-sub-windows-x64.zip`。
- **保留数据**：升级过程会自动校验安装包与文件清单，覆盖更新程序文件后自动重启，完整保留 `.venv`、`.python/`、`models/`、`config/`、`outputs/` 与 `cache/`。

### 语音识别模型可选更新

- 程序内置推荐的 MOSS 主模型与音频投影（`mmproj`）校验信息，并在右上角版本号弹窗提供 **检查模型更新** 入口。本机已有默认权重且未关闭「启动时自动检测新版本」时，启动后也会在后台静默检查 Hugging Face 最新配对权重（仅提示，不自动下载）。
- 本机已有完整旧权重时可直接继续使用，不会强制重下；若选择更新，程序会固定同一 Hugging Face 提交仅下载发生变化的文件，校验通过后统一切换（非内置校验的远端新版在切换前会先验证本地 CUDA 兼容性）。
- 若在 `config/config.json` 中自定义了 `ASR_MODEL_REPO`、模型文件名或显式本地路径，将自动跳过默认模型更新提示。

## API 翻译

API 翻译使用 Responses 协议，所选接口必须支持 `/responses`；仅支持 Chat Completions 的端点不可用。

### 常见服务配置

| 服务 | Base URL 示例 | 模型名示例 |
| --- | --- | --- |
| OpenRouter（默认） | `https://openrouter.ai/api/v1` | `deepseek/deepseek-v4-flash` |
| DeepSeek 官方 | `https://api.deepseek.com` | `deepseek-v4-flash` |

切换服务商时，先填写 API Key 与 Base URL，再点击模型旁的 **获取** 重新选择模型并保存。

### 结构化输出兼容

默认使用严格 JSON Schema 输出（DeepSeek 官方地址自动切换为 `json_object`）。如第三方中转端点不支持严格 Schema，可在 `config/config.json` 中手动指定：

```json
{
  "LLM_STRUCTURED_OUTPUT": "json_object"
}
```

### 翻译分批与复译

API 翻译与本地翻译均按批处理，遇到空译文、原文回显、假名残留或术语漏用时会自动触发局部复译。API 默认每批 200 条（6000 字上限），本地翻译默认每批 32 条（2400 字上限）并携带上下文邻句。

## 本地翻译

默认使用本地翻译后端（`TRANSLATION_BACKEND=llamacpp`，搭配 `Hy-MT3-7B Q4`）：

- **共享 CUDA 运行库**：MOSS 语音识别与本地翻译共用 `./models/runtime/llama-cpp/` 下的官方 Windows x64 CUDA 13.5 运行库（`b12977` 及配套 `cudart` DLL，约 630 MB），缺失时自动下载。
- **自适应显存**：首次本地翻译自动下载 `Hy-MT3-7B-Q4_K_M.gguf`（约 4.8 GB）。`LLAMACPP_CTX_SIZE` 与 `LLAMACPP_PARALLEL` 默认为 `auto`，启动时根据空闲显存自动选档（8 GB 显卡常用 `4096 × 2 槽`，10–16+ GB 显卡自动扩展至 `6144/8192 × 3–4 槽`），也可在 `config/config.json` 填写整数覆盖。
- **离线覆盖**：如需手动提供运行库或权重，可将官方 Windows x64 CUDA 运行库解压到 `./models/runtime/llama-cpp/`（或在 `config/config.json` 设置 `LLAMACPP_SERVER_PATH`），并通过 `LLAMACPP_GGUF_PATH`（或 `LLAMACPP_MODEL_REPO` / `LLAMACPP_MODEL_FILE`）指定本地 GGUF 翻译模型。

## 翻译风格与词表

以下设置对 **本地翻译** 与 **API 翻译** 均生效。在控制台 **翻译设置** 中可直接切换 `默认（忠实口语）` / `色气` / `自定义` 风格，点击 **微调** 可调整对应项（持久化到 `config/config.json`）：

- `TRANSLATION_STYLE`：自定义翻译风格提示词（最多 400 字，留空走默认忠实口语）；仅用于设定语气与口吻，勿填写删句或修改 JSON 格式的指令。
- `TRANSLATION_TERM_MALE` / `TRANSLATION_TERM_FEMALE`：中文目标语言下的默认部位译词（默认 `肉棒` / `小穴`，最多 16 字）；自动覆盖常见平/片假名变体，留空则由模型按原文自译。
- `TRANSLATION_CUSTOM_GLOSSARY`：自定义术语表，每行 `日文-译文`（也支持 `词1/词2-译文` 同义词合并写法），优先级高于默认部位译词。

## 显卡与取消

### CUDA 不可用或显存不足

语音识别与本地翻译均使用 NVIDIA CUDA 加速（驱动需支持 CUDA 13），不支持 CPU 回退。语音识别最低需要 4 GB 显存（`ASR_MIN_PHYSICAL_VRAM_MB` 默认 `4096`），搭配本地 7B 翻译推荐 8 GB 及以上显存。

### 语音识别与自定义模型

长视频会自动在低能量停顿处按默认 180 秒目标上限分块识别（尾段过短时最多顺延 15% 合并，避免切出极短碎片），并结合原文句末与停顿边界整理字幕时间轴。常用高级配置项可在 `config/config.json` 中设置：

- `ASR_MODEL_REPO` / `ASR_MODEL_FILE` / `ASR_MMPROJ_FILE`：切换默认语音识别仓库或文件名。
- `ASR_GGUF_PATH` / `ASR_MMPROJ_PATH`：直接指定本地 GGUF 主模型与音频投影文件路径。
- `ASR_MOSS_HOTWORDS`：补充人名、专有名词等识别热词。
- `SUBTITLE_FILTER_VOCALISATIONS`：设为 `"1"` 开启纯喘息 / 语气词过滤（默认 `"0"` 关闭，也可在控制台左侧 **翻译设置** 中直接切换）；在分句后、翻译与排版前生效，规则阈值位于 `src/subtitles/vocalisation.py` 顶部常量。

### 取消任务与 GPU 释放

点击任务卡 **取消** 后，任务会进入「停止中」并在当前阶段安全退出后变为「已取消」。语音识别与本地翻译互斥使用 GPU：连续识别时会复用已驻留模型，切换到本地翻译前会自动释放识别显存；本地翻译完成后会自动卸载 `llama-server` 释放显存。若子进程异常残留，任务列表顶部会提示并提供 **重新检查** 与 **重试清理**。

## 结果与恢复

### 导出失败恢复

任务完成后，程序会先将 SRT、双语 JSON 与任务日志归档至 `outputs/<job_id>/`，再写出到所选输出目录。若目标目录因权限不足或磁盘满导致导出失败，排除问题后在任务卡点击 **重试导出** 即可直接写出，无需重新识别和翻译。

### 命令行与本地接口

除桌面窗口外，也可使用无头命令行批处理或自检（加 `--json` 输出结构化 JSON / JSONL）：

```powershell
# 命令行生成字幕（支持视频或已有日文 .srt；--mode 支持 zh | bilingual | ja_only；
# --on-exists 支持 overwrite | skip | rename；可选 --output-dir / --backend / --target-lang / --max-workers）
.\jav-sub-cli.cmd run sample-a.mp4 --mode bilingual --on-exists skip --json

# 直接翻译已有日文 SRT（自动跳过语音识别，不会覆盖原文件）
.\jav-sub-cli.cmd run sample-b.ja.srt --mode zh

# 环境与模型状态自检
.\jav-sub-cli.cmd doctor --json

# 查看、校验或修改配置
.\jav-sub-cli.cmd config show --json
.\jav-sub-cli.cmd config validate --json
.\jav-sub-cli.cmd config set TARGET_LANG=繁體中文 SUBTITLE_FILTER_VOCALISATIONS=1
```

Web 服务同时提供本地 HTTP 接口（仅监听本机地址）：

- `GET /api/settings`、`POST /api/settings`：读取或保存界面可写配置（未知字段返回 HTTP 422）
- `POST /api/jobs/preflight`、`POST /api/jobs`：预检已有字幕/输出冲突并提交视频或 `.srt` 任务（支持 `on_exists=skip|rename|overwrite`，输出冲突返回 HTTP 409）
- `GET /api/jobs/{job_id}`：查询任务状态、进度、字幕条数与归档可用性（已删除返回 HTTP 410）
- `POST /api/jobs/{job_id}/reexport`、`POST /api/jobs/{job_id}/retranslate`：基于已完成任务的内部归档重新导出字幕或跳过识别重新翻译
- `POST /api/jobs/{job_id}/retry`：重试失败或导出失败任务
- `DELETE /api/jobs/{job_id}`：取消或删除任务
- `GET /api/storage/summary`、`POST /api/storage/clean`：统计目录占用或按白名单分类执行后台清理

### 存储与清理

点击控制台右上角 **存储与清理** 图标可按分类查看空间占用并执行二次确认清理：

- **推荐清理（默认勾选）**：包含 `v1.0.x` 与早期旧格式识别缓存、已完成任务的临时文件与历史 `cache/uv/` 安装缓存（自动保留待重启升级文件与未结束/失败任务音频），以及 7 天前的 `.log` 历史日志。
- **其他可清理内容（默认折叠、不勾选）**：包含现役识别缓存（`cache/asr/chunks.db` 与未迁移的旧分块 JSON）、翻译缓存（`cache/llm/`）、失败任务保留的提取音频与升级备份（`tmp/upgrade-leftovers/`）、经清单校验的正式任务归档（`outputs/`，含陌生文件的目录自动跳过，不影响已导出 `.srt`；清理后对应历史任务卡的 **`···` 重新导出 / 重新翻译** 入口将提示归档已清理），以及可逐项勾选的 **未使用的模型权重**（仅涵盖受管旧版本与历代官方退役仓库，现役权重与自定义模型受保护；配置或清单损坏时自动禁清）。
- **并发与暂停规则**：存在运行中或排队中的任务、正在归档重导出、正在执行软件/模型更新，或同目录开着其他程序窗口时禁止清理；全部任务处于「已暂停」状态时允许清理，并自动保护暂停任务的音频、重译依赖的源归档与待重试导出归档。

### 目录用途与清理

| 位置 | 内容 | 说明 |
| --- | --- | --- |
| 所选输出目录 | 导出的 `.srt`（仅日文为 `.ja.srt`） | 留空时保存在视频同目录，不受存储清理影响 |
| `config/config.json` | 持久化设置（API Key、代理、高级参数） | 升级保留，请勿公开分享 |
| `logs/` | 进程日志、识别/翻译子进程日志与任务 `.run.log` | 排查报错时查看；可在「存储与清理」中按 7 天前清理 `.log` 文件 |
| `outputs/` | 历史任务归档（SRT、`.bilingual.json`、`.run.log`） | 删除任务卡不删归档，可通过「存储与清理」按清单安全清理 |
| `cache/` | 任务状态库（`cache/web/state.db`）、单文件语音识别缓存（`cache/asr/chunks.db`，自动 LRU 上限 50,000 条 / 512 MB）与翻译缓存（`cache/llm/`） | 升级保留，用于中断续跑与复译复用；旧版 `v1.1.x` 识别 JSON 命中后会自动迁入 SQLite；发布版同步依赖不再沉淀 `cache/uv/` |
| `models/` | 受管模型权重（`asr-managed/`、`hub/`）与 CUDA 运行库（`runtime/llama-cpp/`） | 升级保留，详见 [模型目录说明](../models/README.md) |
| `tmp/` | 临时工作目录（提取音频、分块、升级暂存） | 成功任务自动清理，失败保留音频便于重试；可通过「存储与清理」释放残留 |

## 配置校验

`config/config.json` 使用标准 JSON 对象格式，未填写项使用默认值；同名进程环境变量优先于 `config/config.json`。若配置文件格式损坏，界面日志与 `doctor` 会明确提示错误，保存设置时不会覆盖损坏的原文件；数值越界或文本超长会自动修正并在日志中提示。保存设置时会自动清理已废弃的旧配置键，并拒绝写入未知配置项。

## 从源码运行

从源码运行需要 Git、`uv`、满足 `pyproject.toml` 要求的 Python（`> 3.14`），以及 `PATH` 中可用的 `ffmpeg` 与 `ffprobe`：

```powershell
winget install --id Gyan.FFmpeg --exact

git clone https://github.com/jaykwok/jav-sub.git
cd jav-sub

$env:PYTHONIOENCODING = "utf-8"
uv venv
uv sync
uv run --no-sync python launcher.py
```

无头命令行模式可直接运行 `uv run --no-sync python launcher.py doctor` 或 `uv run --no-sync python launcher.py run sample-a.mp4`。

## 反馈问题

请在 [GitHub Issues](https://github.com/jaykwok/jav-sub/issues) 提交反馈，说明所用模式与复现步骤，并附上 `logs/` 中对应的 `.run.log`、`app-<PID>.log` 或 `asr-worker-*.log` 报错片段。

> 提交反馈时请勿附带 API Key 或 `config/config.json`。
