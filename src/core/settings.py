"""Declarative settings schema, config/config.json persistence, and runtime snapshots."""

from __future__ import annotations

import ipaddress
import json
import logging
import math
import os
import re
import threading
from dataclasses import dataclass
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from core.paths import WorkspacePaths, default_paths, write_json_atomic

logger = logging.getLogger(__name__)

_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
VALID_REASONING_EFFORTS = ("none", "low", "high")
VALID_TRANSLATION_BACKENDS = ("llamacpp", "openai")
VALID_PROXY_PROTOCOLS = ("http", "https", "socks5")
VALID_SUBTITLE_MODES = ("zh", "bilingual", "ja_only")
DEFAULT_TERM_MALE = "肉棒"
DEFAULT_TERM_FEMALE = "小穴"
MAX_TRANSLATION_STYLE_CHARS = 400
MAX_TRANSLATION_TERM_CHARS = 16


@dataclass(frozen=True)
class SettingSpec:
    key: str
    kind: str  # text | int | float | bool | choice | auto_or_int | opt_int
    default: str
    minimum: float | None = None
    maximum: float | None = None
    choices: tuple[str, ...] = ()
    clamp: bool = True
    secret: bool = False
    ui_writable: bool = False


@dataclass(frozen=True)
class ConfigIssue:
    key: str
    raw_value: str
    message: str


SETTINGS_SPECS: tuple[SettingSpec, ...] = (
    # Network & Hub
    SettingSpec("HF_HOME", "text", "./models"),
    SettingSpec("HF_ENDPOINT", "text", "", ui_writable=True),
    SettingSpec(
        "PROXY_PROTOCOL",
        "choice",
        "http",
        choices=VALID_PROXY_PROTOCOLS,
        ui_writable=True,
    ),
    SettingSpec("PROXY_HOST", "text", "", ui_writable=True),
    SettingSpec("PROXY_PORT", "text", "", ui_writable=True),
    # ASR (MOSS-Transcribe-Diarize GGUF)
    SettingSpec("ASR_MODEL_REPO", "text", "jaykwok/MOSS-Transcribe-Diarize-JA-NSFW-GGUF"),
    SettingSpec("ASR_MODEL_FILE", "text", "MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf"),
    SettingSpec("ASR_MMPROJ_FILE", "text", "mmproj-MOSS-Transcribe-Diarize-JA-NSFW-BF16.gguf"),
    SettingSpec("ASR_GGUF_PATH", "text", ""),
    SettingSpec("ASR_MMPROJ_PATH", "text", ""),
    SettingSpec("ASR_MOSS_CHUNK_MAX_S", "float", "180.0", minimum=10.0, maximum=3600.0),
    SettingSpec("ASR_MOSS_CHUNK_MIN_S", "float", "30.0", minimum=2.0, maximum=3600.0),
    SettingSpec(
        "ASR_MOSS_DECODE_TOKENS_PER_SECOND",
        "float",
        "22.0",
        minimum=2.0,
        maximum=60.0,
        clamp=False,
    ),
    SettingSpec(
        "ASR_MOSS_REPETITION_PENALTY",
        "float",
        "1.10",
        minimum=1.0,
        maximum=2.0,
    ),
    SettingSpec(
        "ASR_MOSS_RECENT_REPEAT_WINDOW",
        "int",
        "160",
        minimum=0,
        maximum=512,
    ),
    SettingSpec(
        "ASR_MOSS_RECENT_REPEAT_MIN_COUNT",
        "int",
        "5",
        minimum=2,
        maximum=64,
    ),
    SettingSpec(
        "ASR_MOSS_RECENT_REPEAT_PENALTY",
        "float",
        "0.60",
        minimum=0.0,
        maximum=5.0,
    ),
    SettingSpec(
        "ASR_MOSS_TRANSCRIPTION_TIMEOUT_S",
        "float",
        "600.0",
        minimum=5.0,
        maximum=7200.0,
    ),
    SettingSpec("ASR_MOSS_PROMPT", "text", ""),
    SettingSpec("ASR_MOSS_HOTWORDS", "text", ""),
    SettingSpec("ASR_MAX_NEW_TOKENS", "opt_int", "", minimum=64, maximum=65536),
    SettingSpec("ASR_CHUNK_MIN_PAUSE_S", "float", "0.6", minimum=0.0, maximum=30.0),
    SettingSpec("ASR_MIN_PHYSICAL_VRAM_MB", "int", "4096", minimum=1024, maximum=131072),
    SettingSpec("ASR_STAGE_WORKER_MAX_IDLE_S", "float", "300.0", minimum=0.0, maximum=86400.0),
    SettingSpec("ASR_RESULT_CACHE_ENABLED", "bool", "1"),
    # Subtitle planning & timing
    SettingSpec("SUBTITLE_MAX_SOURCE_CHARS", "int", "32", minimum=10, maximum=120),
    SettingSpec("SUBTITLE_MAX_DISPLAY_DURATION_S", "float", "7.0", minimum=1.5, maximum=30.0),
    SettingSpec("MIN_SUBTITLE_DURATION", "float", "0.6", minimum=0.1, maximum=5.0),
    SettingSpec("SUBTITLE_LINGER_S", "float", "0.35", minimum=0.0, maximum=3.0),
    SettingSpec("SUBTITLE_FILTER_VOCALISATIONS", "bool", "0", ui_writable=True),
    # Translation settings
    SettingSpec(
        "TRANSLATION_BACKEND",
        "choice",
        "llamacpp",
        choices=VALID_TRANSLATION_BACKENDS,
        ui_writable=True,
    ),
    SettingSpec("API_KEY", "text", "", secret=True, ui_writable=True),
    SettingSpec(
        "OPENAI_COMPATIBILITY_BASE_URL",
        "text",
        "https://openrouter.ai/api/v1",
        ui_writable=True,
    ),
    SettingSpec("LLM_MODEL_NAME", "text", "deepseek/deepseek-v4-flash", ui_writable=True),
    SettingSpec(
        "LLM_REASONING_EFFORT",
        "choice",
        "low",
        choices=VALID_REASONING_EFFORTS,
        ui_writable=True,
    ),
    SettingSpec("LLM_TEMPERATURE", "float", "0.6", minimum=0.0, maximum=2.0),
    SettingSpec(
        "LLM_STRUCTURED_OUTPUT",
        "choice",
        "auto",
        choices=("auto", "json_schema", "json_object"),
    ),
    SettingSpec("TRANSLATION_BATCH_SIZE", "int", "200", minimum=8, maximum=400),
    SettingSpec("TRANSLATION_BATCH_MAX_SOURCE_CHARS", "int", "6000", minimum=400, maximum=30000),
    SettingSpec("TRANSLATION_MAX_WORKERS", "int", "4", minimum=1, maximum=64, ui_writable=True),
    SettingSpec("TRANSLATION_MAX_TOKENS", "int", "65536", minimum=512, maximum=262144),
    SettingSpec("TARGET_LANG", "text", "简体中文", ui_writable=True),
    SettingSpec(
        "TRANSLATION_STYLE",
        "text",
        "",
        maximum=MAX_TRANSLATION_STYLE_CHARS,
        ui_writable=True,
    ),
    SettingSpec(
        "TRANSLATION_TERM_MALE",
        "text",
        DEFAULT_TERM_MALE,
        maximum=MAX_TRANSLATION_TERM_CHARS,
        ui_writable=True,
    ),
    SettingSpec(
        "TRANSLATION_TERM_FEMALE",
        "text",
        DEFAULT_TERM_FEMALE,
        maximum=MAX_TRANSLATION_TERM_CHARS,
        ui_writable=True,
    ),
    SettingSpec("TRANSLATION_CUSTOM_GLOSSARY", "text", "", ui_writable=True),
    # Managed local llama.cpp settings
    SettingSpec("LLAMACPP_SERVER_PATH", "text", ""),
    SettingSpec("LLAMACPP_AUTO_DOWNLOAD", "bool", "1"),
    SettingSpec("LLAMACPP_MODEL_REPO", "text", "tencent/Hy-MT3-7B-GGUF"),
    SettingSpec("LLAMACPP_MODEL_FILE", "text", "Hy-MT3-7B-Q4_K_M.gguf"),
    SettingSpec("LLAMACPP_GGUF_PATH", "text", ""),
    SettingSpec("LLAMACPP_TRANSLATION_BATCH_SIZE", "int", "32", minimum=4, maximum=128),
    SettingSpec("LLAMACPP_BATCH_MAX_SOURCE_CHARS", "int", "2400", minimum=200, maximum=12000),
    SettingSpec("LLAMACPP_CTX_SIZE", "auto_or_int", "auto", minimum=2048, maximum=131072),
    SettingSpec("LLAMACPP_PARALLEL", "auto_or_int", "auto", minimum=1, maximum=8),
    SettingSpec("LLAMACPP_N_GPU_LAYERS", "int", "999", minimum=1, maximum=999),
    SettingSpec("LLAMACPP_STARTUP_TIMEOUT_S", "float", "300.0", minimum=10.0, maximum=1800.0),
    SettingSpec("LOCAL_BACKEND_WAIT_TIMEOUT_S", "float", "600.0", minimum=5.0, maximum=7200.0),
    # Audio & system
    SettingSpec("AUDIO_DYNAUDNORM", "bool", "1"),
    SettingSpec("AUDIO_USE_LOUDNORM", "bool", "0"),
    SettingSpec("FFPROBE_TIMEOUT_S", "float", "60.0", minimum=5.0, maximum=600.0),
    SettingSpec("RUN_LOG_ENABLED", "bool", "1"),
    SettingSpec("JAV_SUB_PORT", "int", "2233", minimum=1024, maximum=65535),
    SettingSpec("JAV_SUB_DISABLE_UPDATE_CHECK", "bool", "0", ui_writable=True),
)

SPEC_BY_KEY: dict[str, SettingSpec] = {spec.key: spec for spec in SETTINGS_SPECS}
DEFAULT_SETTINGS: dict[str, str] = {spec.key: spec.default for spec in SETTINGS_SPECS}
UI_WRITABLE_KEYS: frozenset[str] = frozenset(
    spec.key for spec in SETTINGS_SPECS if spec.ui_writable
)


def mask_secret(value: str) -> str:
    cleaned = (value or "").strip()
    if not cleaned:
        return ""
    if len(cleaned) <= 8:
        return "*" * len(cleaned)
    return f"{cleaned[:4]}...{cleaned[-4:]}"


def validate_proxy_host(host: str) -> str:
    cleaned = (host or "").strip()
    if not cleaned:
        return ""
    if "://" in cleaned or "/" in cleaned or "?" in cleaned or "@" in cleaned or ":" in cleaned:
        try:
            ipaddress.ip_address(cleaned.strip("[]"))
        except ValueError as exc:
            raise ValueError("代理地址只需填写主机名或 IP，不要包含协议、端口或路径") from exc
    return cleaned


def validate_proxy_port(port: str | int | None) -> str:
    raw = str(port if port is not None else "").strip()
    if not raw:
        return ""
    if not raw.isdigit():
        raise ValueError("代理端口必须是 1–65535 之间的整数")
    num = int(raw)
    if not (1 <= num <= 65535):
        raise ValueError("代理端口必须是 1–65535 之间的整数")
    return str(num)


def build_proxy_url(protocol: str, host: str, port: str) -> str:
    h = (host or "").strip()
    p = (port or "").strip()
    if not h or not p:
        return ""
    proto = (protocol or "http").strip().lower()
    if proto not in VALID_PROXY_PROTOCOLS:
        proto = "http"
    if ":" in h and not h.startswith("["):
        h = f"[{h}]"
    return f"{proto}://{h}:{p}"


def parse_proxy_url(url: str) -> tuple[str, str, str]:
    cleaned = (url or "").strip()
    if not cleaned:
        return ("http", "", "")
    if "://" not in cleaned:
        cleaned = f"http://{cleaned}"
    parts = urlsplit(cleaned)
    scheme = (parts.scheme or "http").lower()
    if scheme in ("socks5h", "socks"):
        scheme = "socks5"
    if scheme not in VALID_PROXY_PROTOCOLS:
        raise ValueError(f"不支持的代理协议：{parts.scheme}")
    host = parts.hostname or ""
    port = parts.port
    if not host or port is None or not (1 <= port <= 65535):
        raise ValueError(f"无效的代理地址：{url}")
    return (scheme, host, str(port))


def normalize_base_url(url: str) -> str:
    cleaned = (url or "").strip()
    if not cleaned:
        return DEFAULT_SETTINGS["OPENAI_COMPATIBILITY_BASE_URL"]
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        raise ValueError("API Base URL 必须是以 http:// 或 https:// 开头的有效地址")
    return cleaned.rstrip("/")


def normalize_hf_endpoint(endpoint: str) -> str:
    cleaned = (endpoint or "").strip().rstrip("/")
    if not cleaned:
        return "https://huggingface.co"
    parts = urlsplit(cleaned)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return "https://huggingface.co"
    return cleaned


def _parse_bool(raw: str, default: bool) -> tuple[bool, str | None]:
    text = raw.strip().lower()
    if not text:
        return default, None
    if text in ("1", "true", "yes", "on"):
        return True, None
    if text in ("0", "false", "no", "off"):
        return False, None
    return default, f"布尔配置值 {raw!r} 无效，已回退默认值"


def _parse_int(
    raw: str,
    default: int,
    *,
    minimum: float | None,
    maximum: float | None,
    clamp: bool,
) -> tuple[int, str | None]:
    text = raw.strip()
    if not text:
        return default, None
    try:
        val = int(text)
    except ValueError:
        return default, f"整数配置值 {raw!r} 无法解析，已使用默认值 {default}"
    if minimum is not None and val < int(minimum):
        if clamp:
            return int(minimum), f"低于最小值 {int(minimum)}，已按边界处理"
        return default, f"低于最小值 {int(minimum)}，已回退默认值 {default}"
    if maximum is not None and val > int(maximum):
        if clamp:
            return int(maximum), f"高于最大值 {int(maximum)}，已按边界处理"
        return default, f"高于最大值 {int(maximum)}，已回退默认值 {default}"
    return val, None


def _parse_float(
    raw: str,
    default: float,
    *,
    minimum: float | None,
    maximum: float | None,
    clamp: bool,
) -> tuple[float, str | None]:
    text = raw.strip()
    if not text:
        return default, None
    try:
        val = float(text)
    except ValueError:
        return default, f"数值配置值 {raw!r} 无法解析，已使用默认值 {default}"
    if not math.isfinite(val):
        return default, f"数值配置值 {raw!r} 非有限实数，已使用默认值 {default}"
    if minimum is not None and val < minimum:
        if clamp:
            return float(minimum), f"低于允许的最小值 {minimum:g}，已按该边界处理"
        return default, f"低于允许的最小值 {minimum:g}，已回退默认值 {default}"
    if maximum is not None and val > maximum:
        if clamp:
            return float(maximum), f"高于允许的最大值 {maximum:g}，已按该边界处理"
        return default, f"高于允许的最大值 {maximum:g}，已回退默认值 {default}"
    return val, None


class ConfigSnapshot:
    """Immutable, validated configuration snapshot frozen for a single job or request."""

    def __init__(
        self,
        raw: dict[str, str],
        resolved: dict[str, Any],
        issues: tuple[ConfigIssue, ...] = (),
    ) -> None:
        self._raw = dict(raw)
        self._resolved = dict(resolved)
        self.issues = issues

    def get(self, key: str, default: Any = None) -> Any:
        return self._resolved.get(key, default)

    def raw(self, key: str, default: str = "") -> str:
        return self._raw.get(key, default)

    @property
    def proxy_url(self) -> str:
        env_proxy = (
            os.getenv("JAV_SUB_CLI_PROXY", "").strip()
            or build_proxy_url(
                self.get("PROXY_PROTOCOL", "http"),
                self.get("PROXY_HOST", ""),
                self.get("PROXY_PORT", ""),
            )
        )
        return env_proxy

    @property
    def hf_endpoint(self) -> str:
        return normalize_hf_endpoint(self.get("HF_ENDPOINT", ""))

    @property
    def translation_backend(self) -> str:
        return str(self.get("TRANSLATION_BACKEND", "llamacpp"))

    @property
    def target_lang(self) -> str:
        return str(self.get("TARGET_LANG", "简体中文")).strip() or "简体中文"

    @property
    def translation_style(self) -> str:
        return str(self.get("TRANSLATION_STYLE", ""))

    @property
    def term_male(self) -> str:
        return str(self.get("TRANSLATION_TERM_MALE", ""))

    @property
    def term_female(self) -> str:
        return str(self.get("TRANSLATION_TERM_FEMALE", ""))

    @property
    def glossary(self) -> str:
        return str(self.get("TRANSLATION_CUSTOM_GLOSSARY", ""))

    @property
    def filter_vocalisations(self) -> bool:
        return bool(self.get("SUBTITLE_FILTER_VOCALISATIONS", False))

    def with_overrides(self, **overrides: Any) -> ConfigSnapshot:
        merged_raw = dict(self._raw)
        for key, value in overrides.items():
            if value is not None:
                merged_raw[key] = str(value)
        resolved, issues = evaluate_settings(merged_raw)
        return ConfigSnapshot(merged_raw, resolved, issues)


def evaluate_settings(raw_values: dict[str, str]) -> tuple[dict[str, Any], tuple[ConfigIssue, ...]]:
    resolved: dict[str, Any] = {}
    issues: list[ConfigIssue] = []
    for spec in SETTINGS_SPECS:
        raw = str(raw_values.get(spec.key, spec.default))
        issue_msg: str | None = None
        if spec.kind == "text":
            cleaned_text = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
            if spec.key in ("TRANSLATION_TERM_MALE", "TRANSLATION_TERM_FEMALE"):
                cleaned_text = re.sub(r"\s+", " ", cleaned_text).strip()
            if spec.maximum is not None and len(cleaned_text) > int(spec.maximum):
                max_chars = int(spec.maximum)
                issue_msg = f"超出最大长度 {max_chars} 字，已自动截断"
                cleaned_text = cleaned_text[:max_chars].strip()
            val: Any = cleaned_text
        elif spec.kind == "bool":
            val, issue_msg = _parse_bool(raw, spec.default == "1")
        elif spec.kind == "int":
            val, issue_msg = _parse_int(
                raw,
                int(spec.default),
                minimum=spec.minimum,
                maximum=spec.maximum,
                clamp=spec.clamp,
            )
        elif spec.kind == "opt_int":
            if not raw.strip():
                val = None
            else:
                val, issue_msg = _parse_int(
                    raw,
                    int(spec.minimum or 64),
                    minimum=spec.minimum,
                    maximum=spec.maximum,
                    clamp=spec.clamp,
                )
        elif spec.kind == "auto_or_int":
            cleaned = raw.strip().lower()
            if not cleaned or cleaned == "auto":
                val = "auto"
            else:
                parsed_int, issue_msg = _parse_int(
                    raw,
                    0,
                    minimum=spec.minimum,
                    maximum=spec.maximum,
                    clamp=spec.clamp,
                )
                val = "auto" if issue_msg and parsed_int == 0 else parsed_int
        elif spec.kind == "float":
            val, issue_msg = _parse_float(
                raw,
                float(spec.default),
                minimum=spec.minimum,
                maximum=spec.maximum,
                clamp=spec.clamp,
            )
        elif spec.kind == "choice":
            cleaned = raw.strip()
            if not cleaned:
                val = spec.default
            elif cleaned in spec.choices:
                val = cleaned
            else:
                val = spec.default
                issue_msg = f"取值 {raw!r} 不在允许集合 {spec.choices} 内，已回退默认值 {spec.default!r}"
        else:
            val = raw.strip()
        resolved[spec.key] = val
        if issue_msg:
            issues.append(ConfigIssue(spec.key, raw, issue_msg))
    return resolved, tuple(issues)


class SettingsManager:
    """Thread-safe owner of ``config/config.json`` and process proxy environment."""

    def __init__(self, paths: WorkspacePaths | None = None) -> None:
        self.paths = paths or default_paths()
        self._lock = threading.RLock()
        self._process_env_keys: set[str] = {
            key for key in SPEC_BY_KEY if key in os.environ
        }
        self._file_error: str = ""
        self._file_values: dict[str, str] = {}
        self._snapshot: ConfigSnapshot = self.reload()

    @property
    def file_error(self) -> str:
        with self._lock:
            return self._file_error

    def current(self) -> ConfigSnapshot:
        with self._lock:
            return self._snapshot

    def reload(self) -> ConfigSnapshot:
        with self._lock:
            file_values, err = self._read_config_file()
            self._file_values = file_values
            self._file_error = err

            merged = dict(DEFAULT_SETTINGS)
            merged.update(file_values)
            for key in self._process_env_keys:
                if key in os.environ:
                    merged[key] = os.environ[key]

            resolved, issues = evaluate_settings(merged)
            snap = ConfigSnapshot(merged, resolved, issues)
            self._snapshot = snap
            self._apply_process_environment(snap)
            return snap

    def save(self, updates: dict[str, Any]) -> ConfigSnapshot:
        with self._lock:
            current_disk, err = self._read_config_file()
            if err:
                raise ValueError(
                    f"配置文件 config/config.json 格式损坏，已拒绝覆盖保存：{err}"
                )
            next_disk = {k: v for k, v in current_disk.items() if k in SPEC_BY_KEY}
            for key, raw_val in updates.items():
                if not _KEY_RE.match(key):
                    raise ValueError(f"非法配置项名称：{key!r}")
                if key not in SPEC_BY_KEY:
                    raise ValueError(f"未知配置项：{key!r}")
                if raw_val is None:
                    continue
                str_val = str(raw_val).replace("\r\n", "\n").replace("\r", "\n").strip()
                if key in ("TRANSLATION_TERM_MALE", "TRANSLATION_TERM_FEMALE"):
                    str_val = re.sub(r"\s+", " ", str_val).strip()
                if key == "PROXY_HOST":
                    str_val = validate_proxy_host(str_val)
                elif key == "PROXY_PORT":
                    str_val = validate_proxy_port(str_val)
                elif key == "OPENAI_COMPATIBILITY_BASE_URL" and str_val:
                    str_val = normalize_base_url(str_val)
                next_disk[key] = str_val

            write_json_atomic(self.paths.config_file, next_disk)
            return self.reload()

    def _read_config_file(self) -> tuple[dict[str, str], str]:
        cfg = self.paths.config_file
        if not cfg.exists():
            return {}, ""
        try:
            text = cfg.read_text(encoding="utf-8")
        except UnicodeDecodeError as exc:
            return {}, f"文件不是有效的 UTF-8 编码 ({exc})"
        except OSError as exc:
            return {}, f"无法读取配置文件 ({exc})"
        if not text.strip():
            return {}, ""
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError as exc:
            return {}, f"JSON 语法错误 (第 {exc.lineno} 行): {exc.msg}"
        if not isinstance(parsed, dict):
            return {}, "根节点必须是 JSON 对象 {...}"
        out: dict[str, str] = {}
        for k, v in parsed.items():
            if isinstance(k, str) and _KEY_RE.match(k) and v is not None:
                if isinstance(v, bool):
                    out[k] = "1" if v else "0"
                else:
                    out[k] = str(v)
        return out, ""

    def _apply_process_environment(self, snap: ConfigSnapshot) -> None:
        hf_home = snap.raw("HF_HOME", "./models").strip() or "./models"
        hf_path = Path(hf_home).expanduser()
        if not hf_path.is_absolute():
            hf_path = (self.paths.root / hf_path).resolve()
        os.environ["HF_HOME"] = str(hf_path)
        os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

        raw_endpoint = snap.raw("HF_ENDPOINT", "").strip()
        if raw_endpoint:
            os.environ["HF_ENDPOINT"] = normalize_hf_endpoint(raw_endpoint)
        elif "HF_ENDPOINT" not in self._process_env_keys:
            os.environ.pop("HF_ENDPOINT", None)

        proxy = snap.proxy_url
        for env_name in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "http_proxy", "https_proxy", "all_proxy"):
            if proxy:
                os.environ[env_name] = proxy
            else:
                os.environ.pop(env_name, None)
        if proxy:
            os.environ["NO_PROXY"] = "127.0.0.1,localhost,::1"
            os.environ["no_proxy"] = "127.0.0.1,localhost,::1"
