jav-sub 安装与使用
====================

双击 jav-sub.exe。第一次运行会先装好运行环境，之后每次双击同一个
jav-sub.exe 即可直接启动程序。

第一次运行会做两件事：

1. 测速并询问代理。
   程序会测试依赖源连接速度。速度正常可直接按回车跳过；太慢或连接失败时，
   输入 y 填写本地代理（如 http://127.0.0.1:7890 或 socks5://127.0.0.1:1080）。
   代理会保存到 config\config.json，后续下载运行库与模型时自动复用。

2. 安装运行环境。
   控制台显示 Python 依赖安装进度，约占 75 MB 磁盘。
   中途断网或关闭窗口后重新双击 jav-sub.exe 会自动续装。

语音识别与本地翻译共用本地 CUDA 推理运行库（约 630 MB，启动后自动准备到
models\runtime\llama-cpp\）；语音识别模型（MOSS-Transcribe-Diarize BF16，约 1.8 GB）
在首次识别时自动下载；本地翻译模型（Hy-MT3-7B Q4，约 4.8 GB）在首次本地翻译时自动下载。

批量处理时，任务列表按「运行中 -> 待处理/已暂停（实际执行顺序）-> 已结束」排列，
可在列表顶部一键「全部暂停 / 全部开始」（释放显存并保留顺序与提取音频，重启后保持
已暂停状态，恢复后自动复用已完成缓存），或在排队/已暂停任务卡点击「下一个」插队。

长期使用如需释放磁盘空间，可点击界面右上角「存储与清理」图标，一键清理旧版废弃缓存、
临时文件与历史安装缓存及 7 天前日志，或按需展开清理现役缓存、历史归档及未使用的
旧版模型权重（自动保护现役模型、运行/暂停任务与已导出 .srt；语音识别缓存默认使用
单文件 SQLite 并按上限自动淘汰，发布版同步依赖不再累积 cache\uv\）。

升级到新版本
------------

推荐方式（在线一键升级）：

启动时默认在后台检测 GitHub 最新稳定版（可在右上角版本号弹窗中关闭自动检测；
若 GitHub API 触发频率限制，会自动回退至发布页跳转链接检测正式版，遇到其他失败可
展开「详细信息」或点击「查看发布页」）。
检测到新版本时，待队列中未结束任务（含已暂停）全部完成或取消后，点击右上角高亮版本号
即可查看更新说明并点「立即升级」，程序会自动下载
（本机 bin\ 未变化时优先下载约 8 MB 的轻量更新包）、校验完整性、覆盖安装并重启。也可在命令行运行：

  jav-sub-cli.cmd --update

手动覆盖方式（离线备用）：

1. 关闭程序窗口。
2. 打开新版压缩包，进入里面的 jav-sub 文件夹，全选其中的文件和文件夹，
   复制到旧版程序目录并选择「替换同名文件」。
3. 双击 jav-sub.exe（依赖未变化时直接启动，有更新时自动增量同步）。

运行环境（.venv、.python\）、模型（models\）、设置（config\）、产物（outputs\）与缓存（cache\）
均自动保留；从 v1.0.x 升级时不自动导入旧版界面队列历史（原文件与 outputs\ 产物不受影响）。
已下载的旧版语音识别模型无需重下，启动后会静默检查远端新权重（仅提示不自动下载），
可在界面提示或版本号弹窗中按需更新。

打不开时怎么办
--------------

直接双击同目录的 jav-sub-cli.cmd 即可自动运行环境自检并修复，
或在程序目录打开 PowerShell 运行：

  jav-sub-cli.cmd --doctor

自检会检查程序文件、FFmpeg、CUDA 显卡与 Python 依赖，缺失依赖会自动补装。
若提示缺少 Microsoft Edge WebView2 运行时，可在微软官网下载安装：
https://developer.microsoft.com/en-us/microsoft-edge/webview2/

需要注意
--------

* 请解压到普通可写目录并预留约 10 GB 空间，勿放在 C:\Program Files。
* 需要 NVIDIA 独立显卡与较新驱动（需支持 CUDA 13；语音识别最低 4 GB 显存，搭配本地翻译推荐 >= 8 GB 显存）。
* 反馈问题时可提供 logs\ 下对应的 .run.log、app-<PID>.log 或 asr-worker-*.log 片段，
  请勿附带 API Key 或 config\config.json。

常用命令行参数
--------------

  jav-sub-cli.cmd                             双击运行环境自检与修复
  jav-sub-cli.cmd --update                    检查并在线覆盖升级到最新稳定版
  jav-sub-cli.cmd --doctor                    环境自检与依赖修复
  jav-sub-cli.cmd --keep-console              窗口打开后保留命令行窗口
  jav-sub-cli.cmd --no-window                 启动常驻本地 HTTP + SSE 服务（不打开桌面窗口）
  jav-sub-cli.cmd --proxy http://127.0.0.1:7890  指定代理启动
  jav-sub-cli.cmd --yes                       自动确认交互提示
  jav-sub-cli.cmd --reinstall                 重新安装 .venv 运行环境
  jav-sub-cli.cmd --install-only              仅完成安装/自检/升级后退出
  jav-sub-cli.cmd run sample-a.mp4 --json     命令行无头生成字幕并输出 JSONL 进度
  jav-sub-cli.cmd config validate --json      校验 config\config.json 配置项
