# 本地模型与运行库目录

本目录存放运行时自动下载的模型权重与受管 CUDA 推理运行库（不纳入 Git 跟踪，程序升级时自动保留）。

- `asr-managed/<commit>/` 与 `.asr_active_manifest.json`：新安装或通过界面更新得到的默认 MOSS 语音识别权重（主模型 `MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf` 与音频投影 `mmproj-MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf`，合计约 1.8 GB）及当前启用清单。同目录下的 `.gguf_sha256_cache.json` 与 `.asr_update_state.json` 用于记录本地校验缓存与「忽略此版」状态。
- `jaykwok-MOSS-Transcribe-Diarize-JA-NSFW-GGUF/`：旧版默认 MOSS 权重目录。若已包含完整的一对旧权重，程序升级后会自动识别并继续使用，不会强制重新下载。
- `hub/` 与 `xet/`：Hugging Face 下载缓存（含本地翻译模型 `Hy-MT3-7B-Q4_K_M.gguf`，约 4.8 GB）。删除后下次执行对应阶段会重新下载。
- `runtime/llama-cpp/`：受管官方 Windows x64 CUDA `llama.cpp` 运行库（`b12977` 及配套 `cudart` DLL，约 630 MB），由 MOSS 语音识别与本地 `llama-server` 翻译共用。

如需释放旧版官方权重或更新后留下的历史 `asr-managed/` 版本，可在控制台右上角 **存储与清理 → 其他可清理内容 → 未使用的模型权重** 中逐项勾选清理；当前生效的权重、运行库以及用户自行放入的未知模型目录均受保护。
