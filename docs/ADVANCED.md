# 进阶设置与排错

[返回使用说明](../README.md) · [启动与下载](#启动与下载) · [API 翻译](#api-翻译) · [本地翻译](#本地翻译) · [显卡与取消](#显卡与取消) · [结果与恢复](#结果与恢复) · [配置校验](#配置校验) · [从源码运行](#从源码运行) · [反馈问题](#反馈问题)

本文补充 README 没有展开的设置、命令行用法、排错、任务恢复和源码运行方法。初次使用建议先按[快速开始](../README.md#快速开始)处理一个短视频。

## 启动与下载

### 程序窗口打不开

在程序目录打开 PowerShell，运行自检：

```powershell
.\jav-sub.exe --doctor
```

自检会逐项检查程序文件、FFmpeg、NVIDIA CUDA 显卡、推理运行库与 Python 依赖，缺少依赖时当场补装。提示“程序文件不完整”时，把同版本压缩包按[升级步骤](../README.md#升级到新版本)重新覆盖一次即可。

启动器常用参数：

| 参数 | 作用 |
| --- | --- |
| `--update` | 检查 GitHub Releases 最新稳定版并在线下载覆盖升级 |
| `--doctor` | 检查环境与依赖完整性，自动修复缺失依赖 |
| `--keep-console` | 桌面窗口打开后保留命令行窗口，便于查看实时日志 |
| `--proxy <地址>` | 指定本次启动使用的 HTTP/HTTPS/SOCKS5 代理 |
| `--yes` | 自检、升级和安装过程中不等待交互确认 |
| `--reinstall` | 重新安装 `.venv` 运行环境 |
| `--install-only` | 仅完成安装、自检或升级，不打开主窗口 |

发布包本身约 100 MB（内置 FFmpeg / FFprobe），装好 Python 环境、CUDA 运行库与模型后共占约 10 GB，请预留充足磁盘空间。

### 下载慢或连接失败

首次安装前，启动器会测速并询问是否配置本地代理。安装完成后，也可在控制台左侧展开「网络代理」，选择 `http`、`https` 或 `socks5`，填写主机与端口并开启开关，点击「测试连接」验证能否连通 HuggingFace。启动时也可直接传入代理：

```powershell
.\jav-sub.exe --proxy http://127.0.0.1:7890
.\jav-sub.exe --proxy socks5://127.0.0.1:1080
```

### 在线升级与自动检测

发布版内置在线升级（源码 Git 工作副本默认跳过覆盖升级，请使用 `git pull`）：

- **自动检测开关**：默认在启动时后台查询 GitHub `releases/latest` 的 `x.y.z` 正式稳定版（忽略草稿与预发布标签）。可在右上角版本号弹窗取消勾选「启动时自动检测新版本」，或在 `config/config.json` 中设 `"JAV_SUB_DISABLE_UPDATE_CHECK": "1"` 关闭。
- **校验与覆盖流程**：下载会校验压缩包 SHA-256 摘要并落盘验证 `release-manifest.json` 全部文件哈希；主窗口退出后由 `jav-sub.exe` 再次复核全部暂存文件哈希后原子覆盖程序文件、替换 `jav-sub.exe` 并清理 `tmp/updates/`，完整保留 `.venv`、`.python/`、`models/`、`config/`、`outputs/` 与 `cache/`。
- **语音识别模型可选更新**：程序内置推荐的 MOSS 主模型与音频投影（`mmproj`）SHA-256，并在右上角版本号弹窗中提供手动「检查模型更新」入口。本机已有完整旧权重时保持可用不强制重下；触发更新时会固定同一 HF 提交按需差量下载变化文件、逐文件校验 SHA-256（远端新版本额外执行 CUDA 试加载）后再原子切换活动清单 `models/.asr_active_manifest.json`。自定义仓库、文件名或显式路径时自动跳过更新提示。

## API 翻译

程序使用 Responses 协议，所选接口必须支持 `/responses`；仅支持 Chat Completions 的端点无法使用。

### 地址与模型配套

| 服务 | Base URL 示例 | 模型名示例 |
| --- | --- | --- |
| OpenRouter（默认） | `https://openrouter.ai/api/v1` | `deepseek/deepseek-v4-flash` |
| DeepSeek 官方 | `https://api.deepseek.com` | `deepseek-v4-flash` |

更换服务后，先填写 API Key 与 Base URL，再点击模型右侧的「获取」重新选择模型并点击「保存翻译设置」。

### 结构化输出报错

程序默认请求严格的 JSON Schema 输出（DeepSeek 官方地址自动切换为 `json_object`）。若第三方兼容端点不支持严格 Schema，可在 `config/config.json` 中设置：

```json
{
  "LLM_STRUCTURED_OUTPUT": "json_object"
}
```

### 翻译与上下文

API 翻译与本地翻译共用同一套 `json@v4.1` 批翻译与两阶段局部复译流程（空译文、原文回显、假名残留、用户术语漏用会自动触发针对性复译）。API 默认 200 条/批（6000 字上限）；本地翻译默认 32 条/批（2400 字上限）并携带窗口化邻句与相连分句语义单元。

## 本地翻译

默认翻译后端为本地翻译（`TRANSLATION_BACKEND=llamacpp`，固定使用 `Hy-MT3-7B Q4 · llama.cpp`）：

- **统一受管运行库**：语音识别（MOSS-Transcribe-Diarize BF16 GGUF）与本地翻译共用 `./models/runtime/llama-cpp/` 下的官方锁定构建（`v1.1.0` / `b12774` Windows x64 CUDA 13.5 及配套 `cudart` DLL，共约 650 MB）。缺失时自动下载并校验 SHA-256 与 CUDA 设备。
- **自适应显存调度**：`Hy-MT3-7B-Q4_K_M.gguf`（约 4.8 GB）首次本地翻译时自动下载。服务启用 `q8_0` KV 缓存与 `--kv-unified`，`LLAMACPP_CTX_SIZE` 与 `LLAMACPP_PARALLEL` 默认均为 `auto`，启动时按模型头信息与实时空闲显存自动选档（8 GB 显卡常用 `4096 × 2 槽`，10–16+ GB 显卡自动扩展至 `6144/8192 × 3–4 槽`；也可在 `config/config.json` 填整数覆盖）。

如需离线手动放置运行库，可下载官方 Windows x64 CUDA 版解压至 `./models/runtime/llama-cpp/`，或在 `config/config.json` 中设置 `"LLAMACPP_SERVER_PATH"`。

## 显卡与取消

### CUDA 不可用或显存不足

语音识别与本地翻译均要求 NVIDIA CUDA 显卡，不静默回退 CPU。语音识别最低要求 4 GB 物理显存（`ASR_MIN_PHYSICAL_VRAM_MB` 默认 `4096`），搭配本地 7B 翻译推荐使用 8 GB 及以上物理显存。

长视频自动在低能量停顿处按默认 180 秒上限切片识别，并按日语原文句末与分句边界规划字幕时间轴。可通过 `config/config.json` 配置 `ASR_MODEL_REPO`、`ASR_GGUF_PATH`、`ASR_MMPROJ_PATH` 或 `ASR_MOSS_HOTWORDS`。

### 取消任务与 GPU 释放

点击任务卡上的「取消」后，任务显示「停止中」，待当前阶段安全退出后变为「已取消」。语音识别与本地翻译由统一的 GPU 协调器互斥调度：连续执行语音识别任务时会复用已驻留的模型，切换到本地翻译前会自动关闭识别子进程释放显存。若子进程意外残留未退出，列表顶部会显示提示条并提供「重新检查」与「重试清理」。

## 结果与恢复

### 导出恢复

每次任务完成后，正式产物（SRT、双语 JSON 与刷新后的 `.run.log`）会先经 SHA-256 校验原子提交至 `outputs/<job_id>/`，再导出到目标目录。若目标目录因磁盘满或权限问题导致导出失败（状态显示「导出失败」），排除目录问题后点击任务卡上的「重试导出」，即可直接从已归档产物秒级写出，无需重新识别或翻译。

### 命令行与自动化接口

除了桌面窗口外，可直接通过无头命令行运行批处理或环境检查（加入 `--json` 输出结构化 JSON / JSONL）：

```powershell
# 无头生成字幕（支持 --mode zh|bilingual|ja_only）
.\jav-sub.exe run sample-a.mp4 --mode bilingual --json

# 结构化环境与模型状态自检
.\jav-sub.exe doctor --json

# 查看或校验配置
.\jav-sub.exe config validate --json
```

Web 服务同样提供本地 HTTP 接口（仅响应本机环回请求）：`POST /api/jobs` 提交任务（输出路径冲突返回 HTTP 409），`GET /api/jobs/{job_id}` 查询进度与 `subtitle_cue_count`（已删除任务返回 HTTP 410），`POST /api/jobs/{job_id}/retry` 重试失败或导出失败任务，`DELETE /api/jobs/{job_id}` 取消或删除任务。

### 目录用途与清理

| 位置 | 内容 | 说明 |
| --- | --- | --- |
| 所选输出目录 | 导出的 `.srt`（仅日文为 `.ja.srt`） | 留空时保存在视频所在目录 |
| `config/config.json` | 本机持久化设置（API Key、代理、高级参数） | 升级保留，独立存放 |
| `logs/` | 进程日志、`asr-worker-*.log`、`llamacpp_server.log` 与任务 `.run.log` | 便于排查问题 |
| `outputs/` | 每次完成任务的不可变正式归档（SRT、`.bilingual.json`、`.run.log`） | 删任务卡不删除，需腾空间可手动清理 |
| `cache/` | SQLite 任务状态库（`cache/web/state.db`）与跨任务识别/翻译缓存（`asr/`、`llm/`、`uv/`） | 升级保留，支持中断续跑复用 |
| `models/` | 模型权重与本地 CUDA 运行库（`models/runtime/llama-cpp/`） | 升级保留 |
| `tmp/` | 纯临时工作区（`tmp/jobs/`、`tmp/chunks/`、`tmp/launcher/`、`tmp/updates/`） | 成功任务自动清理，失败任务保留 `audio/` 便于复现；关闭程序后整目录清空不影响历史与配置 |

## 配置校验

`config/config.json` 采用标准 JSON 对象格式，未填写的字段使用内置默认值，进程环境变量优先于 `config/config.json`。格式损坏的 `config/config.json` 会在界面日志与 `doctor` 中明确报错，且保存设置时绝不会静默覆盖损坏文件。数字越界时，上限类配置夹断至合法边界，速率类配置回退默认值并在日志提示。

## 从源码运行

从源码运行需要 Git、`uv`、满足 `pyproject.toml` 约束的 Python（> 3.14），以及 `PATH` 中可用的 `ffmpeg` 与 `ffprobe`。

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

请在 [GitHub Issues](https://github.com/jaykwok/jav-sub/issues) 反馈，说明所用模式、操作步骤并附上 `logs/` 下相关的 `.run.log`、`app-<PID>.log` 或 `asr-worker-*.log` 报错片段。

反馈时请勿附带 API Key 或 `config/config.json`。
