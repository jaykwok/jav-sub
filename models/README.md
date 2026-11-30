# Local Models

Runtime models and managed CUDA inference binaries are downloaded here on first
use and are intentionally not tracked by git.

- `jaykwok-MOSS-Transcribe-Diarize-JA-NSFW-GGUF/` (canonical directory for
  `jaykwok/MOSS-Transcribe-Diarize-JA-NSFW-GGUF`): default lossless BF16 GGUF
  weights (`MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf` and
  `mmproj-MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf`, ~1.7 GB total) for
  Japanese ASR, timestamping, and speaker diarization.
- `hub/` and `xet/`: Hugging Face download caches (including `Hy-MT3-7B-Q4_K_M.gguf`
  for local translation). Deleting them requires re-downloading weights.
- `runtime/llama-cpp/`: pinned official Windows x64 CUDA `llama.cpp` runtime
  (`v1.1.0` / `b12774` + companion `cudart` DLLs), shared by both the MOSS ASR
  engine and the local `llama-server` translation backend.
