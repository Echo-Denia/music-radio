"""
音乐文件处理工具 —— 歌词识别、翻译、嵌入一体化流水线。

功能覆盖:
  - M4A→MP3 格式转换 / MP3 文件头修复
  - 多 GPU 并行管理 (DataParallel / 模型并行)
  - Demucs 人声分离 → Whisper 语音识别 → 翻译
  - VAD 智能分段 (pyannote / webrtcvad 双引擎)
  - 内嵌歌词读取 (SYLT / USLT / FLAC Vorbis)
  - 外部歌词解析 (LRC / SRT / TXT)
  - 翻译引擎: 本地 NLLB/M2M100 模型 + LLM API (OpenAI 兼容)
  - 歌词嵌入: MP3(ID3v2.3) / FLAC(Vorbis)
  - 封面自动匹配与嵌入
  - 日文歌词罗马音自动生成
  - 文件完整性检测 / 目录比对 / MP3-FLAC 匹配迁移
"""

# ============================================================================
# 导入
# ============================================================================
import gc
import json
import logging
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import traceback
import unicodedata
import locale
from pathlib import Path
import importlib
import requests
import difflib
from mutagen import File
from mutagen.flac import FLAC, Picture
from mutagen.id3 import (
    ID3,
    USLT,
    SYLT,
    Encoding,
    CTOC,
    CTOCFlags,
    CHAP,
    TIT2,
    APIC,
)
from mutagen.mp3 import MP3
from mutagen.mp4 import MP4
from send2trash import send2trash


class _LazyModule:
    """惰性模块/属性代理：首次访问属性或调用时才真正 import。

    用法：把 `torch` / `whisper` / `nn` 等裸名绑定到这类代理对象上，
    函数内部的 `torch.cuda`、`whisper.load_model(...)` 会命中代理并触发
    真实 import，从而避免 mode 3/5/6/8/9 等纯文件操作也拖入重型依赖。
    """

    __slots__ = ("_mod_name", "_attr", "_obj")

    def __init__(self, mod_name, attr=None):
        self._mod_name = mod_name
        self._attr = attr
        self._obj = None

    def _load(self):
        if self._obj is None:
            module = importlib.import_module(self._mod_name)
            self._obj = getattr(module, self._attr) if self._attr else module
        return self._obj

    def __getattr__(self, name):
        return getattr(self._load(), name)

    def __call__(self, *args, **kwargs):
        return self._load()(*args, **kwargs)


# 重型 ML 依赖的惰性代理：模块加载时不会 import，真正使用时才加载。
torch = _LazyModule("torch")
nn = _LazyModule("torch", "nn")
torchaudio = _LazyModule("torchaudio")
np = _LazyModule("numpy")
webrtcvad = _LazyModule("webrtcvad")
whisper = _LazyModule("whisper")
kakasi = _LazyModule("pykakasi", "kakasi")
tqdm = _LazyModule("tqdm", "tqdm")
VoiceActivityDetection = _LazyModule(
    "pyannote.audio.pipelines", "VoiceActivityDetection"
)
AutoTokenizer = _LazyModule("transformers", "AutoTokenizer")
AutoModelForSeq2SeqLM = _LazyModule("transformers", "AutoModelForSeq2SeqLM")


# Demucs 同样延迟加载（它内部会拉起 torch）。
_demucs_api = None
_demucs_error = None


def _get_demucs_api():
    global _demucs_api, _demucs_error
    if _demucs_api is not None or _demucs_error is not None:
        return _demucs_api
    try:
        from demucs import api as demucs_api

        _demucs_api = demucs_api
    except ImportError as e:
        _demucs_error = e
        _demucs_api = None
    return _demucs_api


# ============================================================================
# 日志
# ============================================================================
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)
logger = logging.getLogger(__name__)

# ============================================================================
# 全局配置（从外挂 config.py 加载，脱敏后不再硬编码）
# ============================================================================
# 所有可调参数统一存放在同目录下的 config.py 中：模式、路径、GPU、VAD、Demucs、
# 翻译/Whisper 模型、API、封面等。main() 入口和各功能模块均从这里读取。
#
# 使用方式：
#   1. 本目录须存在 config.py（真实配置，已被 .gitignore 排除，不会被 git 提交）。
#      若缺少 config.py，可复制脱敏模板生成：copy config.example.py config.py
#   2. 修改配置只需编辑 config.py 后重新运行本脚本，无需改动主脚本。
#   3. 如确实缺少 config.py，以下 import 会抛出 FileNotFoundError 提示补齐。
from config import CONFIG

# 模块级别名：各功能函数继续按原常量名读取同一份配置
MULTI_GPU_CONFIG = CONFIG["gpu"]
VAD_MODEL_CONFIG = CONFIG["vad"]
DEMUCS_CONFIG = CONFIG["demucs"]
MODEL_CONFIGS = CONFIG["translation_models"]
WHISPER_MODELS = CONFIG["whisper_models"]
SUPPORTED_AUDIO_EXTENSIONS = CONFIG["audio_extensions"]
PROCESSING_CONFIG = CONFIG["processing"]
WHISPER_API_CONFIG = CONFIG["api"]["whisper"]
LLM_API_CONFIG = CONFIG["api"]["llm"]

# ============================================================================
# 设备/GPU 工具
# ============================================================================


def get_device():
    """获取当前最优设备 (CUDA GPU > CPU)。"""
    return "cuda" if torch.cuda.is_available() else "cpu"


def cleanup_gpu():
    """清理 GPU 显存缓存。"""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()


class MultiGPUManager:
    """多 GPU 管理器 —— 检测可用 GPU 并协调模型加载策略。"""

    def __init__(self, config=None):
        cfg = config or MULTI_GPU_CONFIG
        self.enabled = cfg.get("enabled", True)
        self.strategy = cfg.get("strategy", "auto")
        self.gpu_ids_cfg = cfg.get("gpu_ids", "all")
        self.available_gpus = self._detect()

    def _detect(self):
        if not torch.cuda.is_available():
            logger.warning("CUDA 不可用，将使用 CPU")
            return []
        count = torch.cuda.device_count()
        logger.info(f"检测到 {count} 个 GPU")
        for i in range(count):
            name = torch.cuda.get_device_name(i)
            mem = torch.cuda.get_device_properties(i).total_memory / 1024**3
            logger.info(f"  GPU {i}: {name} ({mem:.1f} GB)")
        ids = list(range(count)) if self.gpu_ids_cfg == "all" else self.gpu_ids_cfg
        valid = [i for i in ids if i < count]
        if not valid:
            logger.warning("无可用 GPU，将使用 CPU")
            return []
        logger.info(f"将使用 GPU: {valid}")
        return valid

    @property
    def device(self):
        return f"cuda:{self.available_gpus[0]}" if self.available_gpus else "cpu"

    def setup_model(self, model, model_type="translation"):
        """为模型分配 GPU 策略。"""
        if not self.available_gpus or not self.enabled:
            return model.to(self.device)
        if len(self.available_gpus) == 1:
            return model.to(self.device)
        if self.strategy == "data_parallel":
            logger.info(f"数据并行, GPU: {self.available_gpus}")
            return nn.DataParallel(model, device_ids=self.available_gpus)
        return self._model_parallel(model, model_type)

    def _model_parallel(self, model, model_type):
        gpu_count = len(self.available_gpus)
        if gpu_count < 2:
            return model.to(self.device)
        try:
            if model_type == "whisper":
                device = f"cuda:{self.available_gpus[0]}"
                model = model.to(device)
                for attr in ("encoder", "decoder"):
                    if hasattr(model, attr) and getattr(model, attr) is not None:
                        setattr(model, attr, getattr(model, attr).to(device))
                logger.info(f"Whisper 模型统一分配到: {device}")
            elif model_type == "translation":
                if hasattr(model, "encoder"):
                    model.encoder = model.encoder.to(f"cuda:{self.available_gpus[0]}")
                if hasattr(model, "decoder") and gpu_count >= 2:
                    model.decoder = model.decoder.to(f"cuda:{self.available_gpus[1]}")
        except Exception as e:
            logger.warning(f"模型并行设置失败: {e}, 回退到 DataParallel")
            return nn.DataParallel(model, device_ids=self.available_gpus)
        return model


# 全局 GPU 管理器实例（延迟初始化，避免模块加载时重复检测）
_gpu_manager = None


def _get_gpu_manager():
    """获取或初始化全局 GPU 管理器。"""
    global _gpu_manager
    if _gpu_manager is None:
        _gpu_manager = MultiGPUManager()
    return _gpu_manager


def setup_multi_gpu(config=None):
    global _gpu_manager
    if config:
        _gpu_manager = MultiGPUManager(config)
    elif _gpu_manager is None:
        _gpu_manager = MultiGPUManager()
    return _gpu_manager


# ============================================================================
# M4A → MP3 转换
# ============================================================================


def convert_m4a_to_mp3(m4a_path):
    """将 .m4a 转码为 .mp3 (320kbps)，成功后删除原始 m4a。"""
    if not os.path.exists(m4a_path):
        return False, m4a_path, "文件不存在"
    temp_dir = tempfile.mkdtemp(prefix="m4a_to_mp3_")
    mp3_filename = os.path.splitext(os.path.basename(m4a_path))[0] + ".mp3"
    temp_mp3_path = os.path.join(temp_dir, mp3_filename)
    try:
        cmd = [
            "ffmpeg",
            "-i",
            m4a_path,
            "-y",
            "-codec:a",
            "libmp3lame",
            "-b:a",
            "320k",
            temp_mp3_path,
        ]
        logger.info(f"转码: {' '.join(cmd)}")
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            return False, m4a_path, f"ffmpeg 失败: {result.stderr}"
        final_path = os.path.join(os.path.dirname(m4a_path), mp3_filename)
        shutil.move(temp_mp3_path, final_path)
        os.remove(m4a_path)
        logger.info(f"M4A 转换成功: {final_path}")
        return True, final_path, None
    except subprocess.TimeoutExpired:
        return False, m4a_path, "转码超时"
    except Exception as e:
        return False, m4a_path, f"转码异常: {e}"
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


def process_m4a_files(audio_files):
    """将列表中的 .m4a 全部转为 .mp3，已存在对应 mp3 则跳过。"""
    processed = []
    converted = []
    for f in audio_files:
        if not f.lower().endswith(".m4a"):
            processed.append(f)
            continue
        mp3_path = os.path.splitext(f)[0] + ".mp3"
        if os.path.exists(mp3_path):
            logger.info(f"对应 MP3 已存在，跳过: {mp3_path}")
            processed.append(mp3_path)
            continue
        ok, new_path, err = convert_m4a_to_mp3(f)
        if ok:
            processed.append(new_path)
            converted.append((f, new_path))
        else:
            logger.error(f"M4A 转换失败: {f}, {err}")
            processed.append(f)
    if converted:
        logger.info(f"M4A 转换完成: {len(converted)} 个")
    return processed


# ============================================================================
# MP3 文件头修复
# ============================================================================


def repair_mp3_file(audio_path):
    """用 ffmpeg 重新封装 MP3，修复文件头损坏。"""
    if not os.path.exists(audio_path):
        return False, audio_path, "文件不存在"
    temp_dir = tempfile.mkdtemp(prefix="mp3_repair_")
    backup_path = os.path.join(temp_dir, os.path.basename(audio_path))
    repaired_path = os.path.join(temp_dir, "repaired_" + os.path.basename(audio_path))
    try:
        shutil.copy2(audio_path, backup_path)
        result = subprocess.run(
            ["ffmpeg", "-i", audio_path, "-y", repaired_path],
            capture_output=True,
            text=True,
            timeout=300,
        )
        if result.returncode != 0:
            shutil.move(backup_path, audio_path)
            return False, audio_path, f"ffmpeg 修复失败: {result.stderr}"
        shutil.move(repaired_path, audio_path)
        logger.info(f"MP3 修复成功: {audio_path}")
        return True, audio_path, None
    except subprocess.TimeoutExpired:
        if os.path.exists(backup_path):
            shutil.move(backup_path, audio_path)
        return False, audio_path, "修复超时"
    except Exception as e:
        if os.path.exists(backup_path):
            shutil.move(backup_path, audio_path)
        return False, audio_path, f"修复异常: {e}"
    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)


# ============================================================================
# 时间戳解析工具 (多处复用)
# ============================================================================

_TIMESTAMP_PATTERN_DOT = re.compile(r"\[(\d+):(\d+)\.(\d+)\](.*)")  # [mm:ss.mmm]
_TIMESTAMP_PATTERN_COLON = re.compile(r"\[(\d+):(\d+):(\d+)\](.*)")  # [mm:ss:mmm]


def _parse_timestamp_line(line):
    """解析一行 LRC 风格的时间戳，返回 (timestamp_ms, text) 或 None。"""
    for pat in (_TIMESTAMP_PATTERN_DOT, _TIMESTAMP_PATTERN_COLON):
        m = pat.match(line.strip())
        if m:
            mins, secs, frac, text = m.groups()
            ms = int(frac)
            if len(frac) == 2:
                ms *= 10
            ts = (int(mins) * 60 + int(secs)) * 1000 + ms
            return ts, text.strip()
    return None


def _parse_synced_with_continuations(text):
    """解析同步歌词，把紧跟时间戳行的无时间戳续行（罗马音/译文）合并进同一行。

    标准 LRC 结构里，罗马音/译文通常以「无时间戳的续行」紧跟在原文行之后。
    直接按行解析会把这些续行丢掉，导致三语变单语。这里按
    ``原文\\n罗马音\\n译文`` 顺序归并到上一时间戳行，输出
    [(ts_ms, "日文\\n罗马音\\n中文"), ...]。
    """
    result = []
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line:
            continue
        parsed = _parse_timestamp_line(line)
        if parsed is not None:
            ts, content = parsed
            if not content:
                result.append([ts, []])
            else:
                result.append([ts, [content]])
        elif result:
            result[-1][1].append(line)
    return [(ts, "\n".join(parts).strip()) for ts, parts in result if parts]


def _format_timestamp(ms):
    """毫秒 → [mm:ss.mmm] 字符串。"""
    m = ms // 60000
    s = (ms % 60000) // 1000
    r = ms % 1000
    return f"[{m:02d}:{s:02d}.{r:03d}]"


# ============================================================================
# 安全文件操作 —— 捕获 MP3 头错误并自动修复
# ============================================================================


def _is_mp3_header_error(exc):
    msg = str(exc)
    return "can't sync to MPEG frame" in msg or "HeaderNotFoundError" in msg


def _safe_open_audio(audio_path):
    """尝试打开音频文件 (mutagen)，MP3 头损坏时自动修复重试。"""
    repair_attempted = False
    while True:
        try:
            return File(audio_path)
        except Exception as e:
            if (
                not repair_attempted
                and audio_path.lower().endswith(".mp3")
                and _is_mp3_header_error(e)
            ):
                logger.info("检测到 MP3 文件头错误，尝试自动修复...")
                repair_attempted = True
                ok, _, err = repair_mp3_file(audio_path)
                if ok:
                    continue
                logger.error(f"MP3 修复失败: {err}")
            return None


# ============================================================================
# 已有歌词检测与处理
# ============================================================================

_METADATA_KEYWORDS = [
    "作词",
    "作詞",
    "作曲",
    "词曲",
    "詞曲",
    "编曲",
    "編曲",
    "歌手",
    "演唱",
    "词曲",
    "詞曲",
    "制作人",
    "製作人",
    "混音",
    "作词 :",
    "作詞 :",
    "作曲 :",
    "编曲 :",
    "編曲 :",
    "歌手 :",
    "演唱 :",
    "作词:",
    "作詞:",
    "作曲:",
    "编曲:",
    "編曲:",
    "歌手:",
    "演唱:",
    "Title",
    "title",
    "TITLE",
    "Artist",
    "artist",
    "ARTIST",
    "Album",
    "album",
    "ALBUM",
    "By",
    "by",
    "BY",
]


def extract_lyrics_from_uslt(uslt_content):
    """从 USLT 文本中提取带时间戳的歌词列表 [(timestamp_ms, text), ...]。"""
    if not uslt_content:
        return []
    lyrics = []
    for line in uslt_content.split("\n"):
        parsed = _parse_timestamp_line(line)
        if parsed is None:
            continue
        ts, text = parsed
        is_meta = any(kw in text for kw in _METADATA_KEYWORDS)
        if text and not is_meta and len(text) > 1:
            lyrics.append((ts, text))
    lyrics.sort(key=lambda x: x[0])
    logger.info(f"从 USLT 提取到 {len(lyrics)} 行歌词")
    return lyrics


def _build_segments_from_trilingual(lyrics_data, source_name):
    """三语歌词 (日/罗马音/中) → segments。"""
    segments = []
    for ts, text in lyrics_data:
        parts = text.split("\n", 2)
        orig = parts[0] if len(parts) >= 1 else ""
        romaji = parts[1] if len(parts) >= 2 else ""
        trans = (
            parts[2] if len(parts) >= 3 else (parts[1] if len(parts) >= 2 else parts[0])
        )
        segments.append(
            {
                "start": ts / 1000.0,
                "end": ts / 1000.0 + 3.0,
                "original_text": orig.strip(),
                "romaji_text": romaji.strip(),
                "translated_text": trans.strip(),
            }
        )
    return {
        "segments": segments,
        "language": "ja",
        "is_bilingual": True,
        "is_trilingual": True,
        "source": source_name,
    }


def _build_segments_from_bilingual(lyrics_data, source_name):
    """双语歌词 → segments。"""
    segments = []
    for ts, text in lyrics_data:
        parts = text.split("\n")
        orig = parts[0].strip() if parts else ""
        romaji = ""
        trans = ""
        if len(parts) >= 3:
            # 三语结构：日文/罗马音/中文
            romaji = parts[1].strip()
            trans = parts[2].strip()
        elif len(parts) == 2:
            trans = parts[1].strip()
        else:
            trans = orig
        segments.append(
            {
                "start": ts / 1000.0,
                "end": ts / 1000.0 + 3.0,
                "original_text": orig,
                "romaji_text": romaji,
                "translated_text": trans,
            }
        )
    return {
        "segments": segments,
        "language": "unknown",
        "is_bilingual": True,
        "source": source_name,
    }


def check_and_process_existing_lyrics(
    audio_path,
    local_model_dir=None,
    translation_mode="line_by_line",
    llm_api_config=None,
    detected_lang=None,
    whisper_model_size="large-v3",
):
    """
    检查音频文件内嵌歌词 (SYLT / USLT / FLAC Vorbis) 并据此决定:
      - 已有双语 → 直接返回
      - 单语 → 触发翻译
      - 无歌词 → 返回 None
    """
    audio = _safe_open_audio(audio_path)
    if audio is None:
        return None

    tags = audio.tags

    # ---- MP3 (ID3) ----
    if tags and isinstance(tags, ID3):
        # 同步歌词 SYLT
        sylt_frames = tags.getall("SYLT")
        if sylt_frames:
            logger.info("检测到 SYLT 同步歌词")
            sylt_data = sylt_frames[0].text
            lyrics_data = [(ts, txt) for txt, ts in sylt_data]
            has_nl = any("\n" in txt for _, txt in lyrics_data[:5])
            if has_nl:
                sample = [txt for _, txt in lyrics_data[:5] if "\n" in txt]
                is_tri = sample and sample[0].count("\n") >= 2
                if is_tri:
                    logger.info("检测到三语 SYLT (日语/罗马音/中文)")
                    return _build_segments_from_trilingual(
                        lyrics_data, "sylt_trilingual"
                    )
                else:
                    logger.info("检测到双语 SYLT")
                    if PROCESSING_CONFIG.get(
                        "enable_trilingual", True
                    ) and is_japanese_lyrics(
                        lyrics_data,
                        detected_lang=detected_lang,
                        filename=os.path.basename(audio_path),
                    ):
                        logger.info("双语 SYLT 为日语，补充罗马音")
                        lyrics_data = add_romaji_to_lyrics_data(
                            lyrics_data,
                            detected_lang=detected_lang,
                            filename=os.path.basename(audio_path),
                        )
                        return _build_segments_from_trilingual(
                            lyrics_data, "sylt_trilingual_added"
                        )
                    return _build_segments_from_bilingual(lyrics_data, "sylt_bilingual")
            else:
                logger.info("单语 SYLT，需要翻译")
                return process_lyrics_with_translation(
                    lyrics_data,
                    audio_path,
                    local_model_dir,
                    translation_mode,
                    llm_api_config,
                    detected_lang,
                    whisper_model_size,
                )

        # 非同步歌词 USLT
        uslt_frames = tags.getall("USLT")
        if uslt_frames:
            logger.info("检测到 USLT 歌词帧")
            content = uslt_frames[0].text if hasattr(uslt_frames[0], "text") else None
            if content:
                lyrics_data = extract_lyrics_from_uslt(content)
                if lyrics_data:
                    has_nl = any("\n" in txt for _, txt in lyrics_data[:5])
                    if has_nl:
                        sample = [txt for _, txt in lyrics_data[:5] if "\n" in txt]
                        is_tri = sample and sample[0].count("\n") >= 2
                        if is_tri:
                            return _build_segments_from_trilingual(
                                lyrics_data, "uslt_trilingual"
                            )
                        else:
                            if PROCESSING_CONFIG.get(
                                "enable_trilingual", True
                            ) and is_japanese_lyrics(
                                lyrics_data,
                                detected_lang=detected_lang,
                                filename=os.path.basename(audio_path),
                            ):
                                logger.info("双语 USLT 为日语，补充罗马音")
                                lyrics_data = add_romaji_to_lyrics_data(
                                    lyrics_data,
                                    detected_lang=detected_lang,
                                    filename=os.path.basename(audio_path),
                                )
                                return _build_segments_from_trilingual(
                                    lyrics_data, "uslt_trilingual_added"
                                )
                            return _build_segments_from_bilingual(
                                lyrics_data, "uslt_bilingual"
                            )
                    else:
                        return process_lyrics_with_translation(
                            lyrics_data,
                            audio_path,
                            local_model_dir,
                            translation_mode,
                            llm_api_config,
                            detected_lang,
                            whisper_model_size,
                        )

    # ---- FLAC (Vorbis) ----
    if isinstance(audio, FLAC) and tags:
        synced_fields = ["SYNCED LYRICS", "SYNCED_LYRICS", "slyrics", "SLYRICS"]
        for field in synced_fields:
            if field in tags:
                lyrics_data = []
                for raw in tags[field]:
                    lyrics_data.extend(_parse_synced_with_continuations(str(raw)))
                if lyrics_data:
                    lyrics_data.sort(key=lambda x: x[0])
                    logger.info("检测到 FLAC 同步歌词")
                    return process_lyrics_with_translation(
                        lyrics_data,
                        audio_path,
                        local_model_dir,
                        translation_mode,
                        llm_api_config,
                        detected_lang,
                        whisper_model_size,
                    )

    # ---- 外部歌词文件 ----
    external = _check_external_lyric_files(
        audio_path,
        local_model_dir,
        translation_mode,
        llm_api_config,
        detected_lang,
        whisper_model_size,
    )
    if external:
        return external

    return None


# ============================================================================
# 外部歌词文件处理
# ============================================================================


def _check_external_lyric_files(
    audio_path,
    local_model_dir,
    translation_mode,
    llm_api_config,
    detected_lang,
    whisper_model_size,
):
    """搜索与音频同名的外部歌词文件 (.lrc/.srt/.txt 等)。"""
    audio_dir = os.path.dirname(audio_path)
    audio_name = os.path.splitext(os.path.basename(audio_path))[0]
    extensions = [".lrc", ".txt", ".srt", ".ass", ".ssa", ".uslt", ".sylt"]
    lyric_files = []
    for ext in extensions:
        exact = os.path.join(audio_dir, audio_name + ext)
        if os.path.exists(exact):
            lyric_files.append(exact)
        for f in os.listdir(audio_dir):
            if f.startswith(audio_name) and f.lower().endswith(ext):
                full = os.path.join(audio_dir, f)
                if full not in lyric_files:
                    lyric_files.append(full)
    if not lyric_files:
        return None
    logger.info(f"找到 {len(lyric_files)} 个外部歌词文件")
    for lf in lyric_files:
        try:
            result = _process_external_lyric(
                lf,
                audio_path,
                local_model_dir,
                translation_mode,
                llm_api_config,
                detected_lang,
                whisper_model_size,
            )
            if result:
                return result
        except Exception as e:
            logger.warning(f"处理外部歌词失败 {lf}: {e}")
    return None


def _process_external_lyric(
    lyric_path,
    audio_path,
    local_model_dir,
    translation_mode,
    llm_api_config,
    detected_lang,
    whisper_model_size,
):
    """处理单个外部歌词文件。"""
    ext = os.path.splitext(lyric_path)[1].lower()
    if ext == ".lrc":
        lyrics_data = parse_lrc_file(lyric_path)
    elif ext == ".srt":
        lyrics_data = parse_srt_file(lyric_path)
    elif ext == ".txt":
        lyrics_data = parse_txt_file(lyric_path, audio_path)
    else:
        lyrics_data = parse_lrc_file(lyric_path)

    if not lyrics_data:
        return None
    logger.info(f"解析外部歌词: {len(lyrics_data)} 行")

    if detected_lang is None:
        detected_lang = detect_language_from_lyrics(
            lyrics_data, audio_path, whisper_model_size
        )

    if detected_lang == "zh":
        segments = [
            {
                "start": ts / 1000.0,
                "end": ts / 1000.0 + 3.0,
                "original_text": txt,
                "translated_text": txt,
            }
            for ts, txt in lyrics_data
        ]
        return {
            "segments": segments,
            "language": "zh",
            "is_bilingual": False,
            "source": f"external_{ext[1:]}",
        }

    if translation_mode == "llm" and llm_api_config:
        return translate_with_llm_api(
            lyrics_data,
            llm_api_config,
            audio_path,
            local_model_dir,
            detected_lang,
            whisper_model_size,
        )
    return process_lyrics_with_translation(
        lyrics_data,
        audio_path,
        local_model_dir,
        translation_mode,
        llm_api_config,
        detected_lang,
        whisper_model_size,
    )


# ============================================================================
# 歌词文件解析器
# ============================================================================


def parse_lrc_content(content):
    """解析 LRC 格式字符串 → [(timestamp_ms, text), ...]。"""
    lyrics = []
    for line in content.split("\n"):
        line = line.strip()
        if not line:
            continue
        # 跳过元数据行如 [ar:...]
        if line.startswith("[") and ":" in line:
            bracket_part = line.split("]")[0] if "]" in line else line
            if not any(c.isdigit() for c in bracket_part):
                continue
        parsed = _parse_timestamp_line(line)
        if parsed:
            ts, text = parsed
            if text and not text.startswith("作詞") and len(text) > 1:
                lyrics.append((ts, text))
    lyrics.sort(key=lambda x: x[0])
    return lyrics


def parse_lrc_file(lrc_path):
    """解析 .lrc 文件。"""
    try:
        with open(lrc_path, "r", encoding="utf-8") as f:
            return parse_lrc_content(f.read())
    except UnicodeDecodeError:
        try:
            with open(lrc_path, "r", encoding="gbk") as f:
                return parse_lrc_content(f.read())
        except Exception as e:
            logger.warning(f"LRC 编码解析失败: {e}")
    except Exception as e:
        logger.warning(f"解析 LRC 失败: {e}")
    return []


def parse_srt_file(srt_path):
    """解析 .srt 字幕文件。"""
    lyrics = []
    try:
        with open(srt_path, "r", encoding="utf-8") as f:
            blocks = f.read().strip().split("\n\n")
        for block in blocks:
            lines = block.split("\n")
            if len(lines) < 3 or "-->" not in lines[1]:
                continue
            time_parts = lines[1].split("-->")
            if len(time_parts) != 2:
                continue
            start_str = time_parts[0].strip()
            text = " ".join(lines[2:]).strip()
            if not text:
                continue
            if "," in start_str:
                main, frac = start_str.split(",", 1)
                ms = int(frac) if frac else 0
            else:
                main, ms = start_str, 0
            parts = main.split(":")
            if len(parts) == 3:
                h, m, s = map(int, parts)
                ts = (h * 3600 + m * 60 + s) * 1000 + ms
                lyrics.append((ts, text))
    except Exception as e:
        logger.warning(f"解析 SRT 失败: {e}")
    lyrics.sort(key=lambda x: x[0])
    return lyrics


def parse_txt_file(txt_path, audio_path):
    """解析 .txt 歌词 (无时间戳，按音频时长均分)。"""
    lyrics = []
    try:
        with open(txt_path, "r", encoding="utf-8") as f:
            lines = [l.strip() for l in f if l.strip()]
        try:
            audio = File(audio_path)
            duration = (
                audio.info.length if audio and hasattr(audio.info, "length") else 180
            )
        except Exception:
            duration = 180
        if lines:
            interval = (duration * 1000) / len(lines)
            for i, line in enumerate(lines):
                lyrics.append((int(i * interval), line))
    except Exception as e:
        logger.warning(f"解析 TXT 失败: {e}")
    return lyrics


# ============================================================================
# 语言检测
# ============================================================================


def detect_language_from_lyrics(lyrics_data, audio_path, whisper_model_size="large-v3"):
    """基于歌词文本内容判断语言 (ja/zh/ko/en)，无法判断时回退到 Whisper。"""
    all_text = " ".join(txt for _, txt in lyrics_data)
    if not all_text.strip():
        return detect_language(audio_path, whisper_model_size)
    if re.search(r"[\u4e00-\u9fff]", all_text):
        return "zh"
    if re.search(r"[\u3040-\u309f\u30a0-\u30ff]", all_text):
        return "ja"
    if re.search(r"[\uac00-\ud7af]", all_text):
        return "ko"
    return detect_language(audio_path, whisper_model_size)


def detect_language(
    audio_path,
    whisper_model_size="large-v3",
    device=None,
    vad_model_path=None,
    vocal_audio_path=None,
    manual_language=None,
):
    """用 Whisper 检测音频语言代码。返回 'nn' 表示纯音乐。
    vocal_audio_path: 预先用 Demucs 分离的人声文件（更精准）
    manual_language: 手动指定语言，跳过自动检测"""
    if manual_language:
        logger.info(f"使用手动指定的语言: {manual_language}")
        return manual_language

    if device is None:
        device = get_device()
    logger.info(f"检测语言, 模型: {whisper_model_size}")

    # 优先使用预提取的人声 (Demucs)，其次用 VAD 提取
    audio_for_detect = audio_path
    temp_dir = None
    if vocal_audio_path and os.path.exists(vocal_audio_path):
        audio_for_detect = vocal_audio_path
        logger.info("使用 Demucs 分离的人声进行语言检测")
    elif vad_model_path is not None:
        temp_dir = tempfile.mkdtemp()
        vocal_path = os.path.join(temp_dir, "vocal_for_detection.wav")
        try:
            extract_vocal_with_vad(audio_path, vocal_path, vad_model_path)
            if os.path.exists(vocal_path):
                audio_for_detect = vocal_path
                logger.info("已用人声进行语言检测")
        except Exception as e:
            logger.warning(f"VAD 提取失败: {e}")

    try:
        model = whisper.load_model(whisper_model_size, device=device)
        audio = whisper.load_audio(audio_for_detect)
        audio = whisper.pad_or_trim(audio)
        mel = whisper.log_mel_spectrogram(audio, n_mels=model.dims.n_mels).to(
            model.device
        )
        _, probs = model.detect_language(mel)
        lang = max(probs, key=probs.get)
        logger.info(f"检测到语言: {lang} (置信度: {probs[lang]:.2f})")
        del model
        cleanup_gpu()
        if lang == "nn" or probs[lang] < 0.5:
            logger.info("可能是纯音乐")
            return "nn"
        return lang
    finally:
        if temp_dir and os.path.exists(temp_dir):
            shutil.rmtree(temp_dir, ignore_errors=True)


def detect_language_multi_gpu(audio_path, whisper_model_size, device, vad_model_path):
    """多 GPU 优化的语言检测 (Whisper 加载用 GPU 管理器)。"""
    if device is None:
        device = _get_gpu_manager().device
    logger.info(f"检测语言, 设备: {device}")
    model = load_whisper_model(whisper_model_size, device)
    audio = whisper.load_audio(audio_path)
    audio = whisper.pad_or_trim(audio)
    mel = whisper.log_mel_spectrogram(audio, n_mels=model.dims.n_mels).to(device)
    _, probs = model.detect_language(mel)
    lang = max(probs, key=probs.get)
    del model
    cleanup_gpu()
    logger.info(f"检测到语言: {lang} (置信度: {probs[lang]:.2f})")
    return lang


# ============================================================================
# 模型加载
# ============================================================================


def load_whisper_model(model_size, device=None):
    """加载 Whisper 模型 (支持多 GPU 优化)。"""
    if device is None:
        device = _get_gpu_manager().device
    logger.info(f"加载 Whisper {model_size} → {device}")
    model = whisper.load_model(model_size, device=device)
    if _get_gpu_manager().available_gpus and MULTI_GPU_CONFIG["enabled"]:
        model = _get_gpu_manager().setup_model(model, "whisper")
    return model


def load_translation_model(model_name, local_model_dir=None, device=None):
    """加载翻译模型 (AutoModelForSeq2SeqLM + tokenizer)。"""
    if device is None:
        device = _get_gpu_manager().device
    logger.info(f"加载翻译模型 → {device}")
    if local_model_dir and os.path.isdir(local_model_dir):
        logger.info(f"使用本地模型: {local_model_dir}")
        tokenizer = AutoTokenizer.from_pretrained(local_model_dir)
        model = AutoModelForSeq2SeqLM.from_pretrained(local_model_dir)
    else:
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        tokenizer = AutoTokenizer.from_pretrained(model_name)
        model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
    if _get_gpu_manager().available_gpus and MULTI_GPU_CONFIG["enabled"]:
        model = _get_gpu_manager().setup_model(model, "translation")
    else:
        model = model.to(device)
    return tokenizer, model


def get_model_config(local_model_dir=None):
    """根据模型路径推断配置 (NLLB / M2M100)。"""
    if local_model_dir and os.path.isdir(local_model_dir):
        path_lower = local_model_dir.lower()
        if "nllb" in path_lower or "3.3b" in path_lower:
            return MODEL_CONFIGS["NLLB-200-3.3B"]
        if "m2m100" in path_lower or "418m" in path_lower:
            return MODEL_CONFIGS["M2M100_418M"]
        config_path = os.path.join(local_model_dir, "config.json")
        if os.path.exists(config_path):
            try:
                with open(config_path, "r", encoding="utf-8") as f:
                    cfg = json.load(f)
                if "nllb" in cfg.get("_name_or_path", "").lower():
                    return MODEL_CONFIGS["NLLB-200-3.3B"]
            except Exception:
                pass
        return MODEL_CONFIGS["M2M100_418M"]
    # 在线模式
    name = local_model_dir or ""
    if "nllb" in name.lower():
        return MODEL_CONFIGS["NLLB-200-3.3B"]
    return MODEL_CONFIGS["M2M100_418M"]


# ============================================================================
# 翻译模型加载器 (消除重复代码)
# ============================================================================


def _load_translation_model_for_processing(local_model_dir, device):
    """统一的翻译模型加载入口 (被多处翻译函数复用)。"""
    model_config = get_model_config(local_model_dir)
    logger.info(f"使用模型: {model_config.get('model_name', local_model_dir)}")
    if local_model_dir and os.path.isdir(local_model_dir):
        tokenizer = AutoTokenizer.from_pretrained(local_model_dir)
        model = AutoModelForSeq2SeqLM.from_pretrained(
            local_model_dir,
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        ).to(device)
    else:
        os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
        os.environ.setdefault("HF_HUB_ENABLE_HF_TRANSFER", "1")
        model_name = model_config.get("model_name", "facebook/m2m100_418M")
        tokenizer = AutoTokenizer.from_pretrained(model_name, cache_dir="./model_cache")
        model = AutoModelForSeq2SeqLM.from_pretrained(
            model_name,
            cache_dir="./model_cache",
            torch_dtype=torch.float16 if device == "cuda" else torch.float32,
        ).to(device)
    return tokenizer, model, model_config


def _configure_tokenizer_lang(tokenizer, model_config, detected_lang):
    """配置 tokenizer 的源语言。"""
    src_lang = model_config["lang_mapping"].get(detected_lang, detected_lang)
    tokenizer.src_lang = src_lang
    return src_lang, model_config["tgt_lang"]


def _get_forced_bos_id(tokenizer, tgt_lang, is_nllb):
    """获取翻译时的 forced_bos_token_id。"""
    if is_nllb:
        return tokenizer.convert_tokens_to_ids(tgt_lang)
    return tokenizer.lang_code_to_id[tgt_lang]


def _generate_translation(model, encoded, forced_bos_id, max_length=512, **kwargs):
    """执行模型推理生成翻译。额外 kwargs 会透传给 generate()。"""
    gen_kwargs = dict(
        forced_bos_token_id=forced_bos_id,
        max_length=max_length,
        num_beams=5,
        early_stopping=True,
        **kwargs,
    )
    if isinstance(model, nn.DataParallel):
        return model.module.generate(**encoded, **gen_kwargs)
    return model.generate(**encoded, **gen_kwargs)


def _convert_traditional_to_simplified(segments):
    """繁体中文 → 简体中文 (依赖 zhconv)。"""
    try:
        from zhconv import convert

        for seg in segments:
            seg["translated_text"] = convert(seg["translated_text"], "zh-cn")
        logger.info("繁体中文已转换为简体中文")
    except ImportError:
        logger.warning("未安装 zhconv，跳过繁简转换")
    except Exception as e:
        logger.warning(f"繁简转换出错: {e}")


# ============================================================================
# 本地模型逐行翻译
# ============================================================================


def process_lyrics_with_translation(
    lyrics_data,
    audio_path,
    local_model_dir=None,
    translation_mode="line_by_line",
    llm_api_config=None,
    detected_lang=None,
    whisper_model_size="large-v3",
):
    """
    对歌词逐行翻译 —— 若为中文则原样返回，否则加载本地翻译模型逐行翻译。
    """
    if detected_lang is None:
        detected_lang = detect_language(audio_path, whisper_model_size)
    logger.info(f"歌词语言: {detected_lang}")

    if detected_lang == "zh":
        segments = [
            {
                "start": ts / 1000.0,
                "end": ts / 1000.0 + 3.0,
                "original_text": txt,
                "translated_text": txt,
            }
            for ts, txt in lyrics_data
        ]
        return {
            "segments": segments,
            "language": detected_lang,
            "is_bilingual": False,
            "source": "existing_chinese",
        }

    if translation_mode == "llm" and llm_api_config:
        return translate_with_llm_api(
            lyrics_data,
            llm_api_config,
            audio_path,
            local_model_dir,
            detected_lang,
            whisper_model_size,
        )

    logger.info("正在使用本地模型逐行翻译...")
    device = get_device()
    tokenizer, model, model_config = _load_translation_model_for_processing(
        local_model_dir, device
    )
    src_lang, tgt_lang = _configure_tokenizer_lang(
        tokenizer, model_config, detected_lang
    )
    forced_bos_id = _get_forced_bos_id(tokenizer, tgt_lang, model_config["is_nllb"])

    segments = []
    for ts, orig_text in tqdm(lyrics_data, desc="歌词翻译"):
        try:
            encoded = tokenizer(orig_text, return_tensors="pt", padding=True).to(device)
            generated = _generate_translation(model, encoded, forced_bos_id)
            translated = tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
            segments.append(
                {
                    "start": ts / 1000.0,
                    "end": ts / 1000.0 + 3.0,
                    "original_text": orig_text,
                    "translated_text": translated,
                }
            )
        except Exception as e:
            logger.warning(f"翻译失败 [{orig_text}]: {e}")
            segments.append(
                {
                    "start": ts / 1000.0,
                    "end": ts / 1000.0 + 3.0,
                    "original_text": orig_text,
                    "translated_text": orig_text,
                }
            )

    _convert_traditional_to_simplified(segments)
    del model
    cleanup_gpu()
    return {
        "segments": segments,
        "language": detected_lang,
        "is_bilingual": True,
        "source": "translated",
    }


# ============================================================================
# 罗马音三语增强
# ============================================================================


def _apply_romaji_to_segments(result, detected_lang, filename=None, artist=None):
    """为日语翻译结果注入罗马音，产出三语 segments。

    segments 结构变为:
      original_text = 日文原文
      romaji_text   = 罗马音（新增）
      translated_text = 中文译文

    对单语（无罗马音）的日语 segment 逐行生成罗马音。
    """
    segments = result.get("segments", []) if result else []
    if not segments:
        return result

    for seg in segments:
        orig = (seg.get("original_text") or "").strip()
        romaji = (seg.get("romaji_text") or "").strip()
        if romaji:
            continue
        if not orig:
            continue
        # 仅对含日文假名的原文生成罗马音
        if _KANA_RE.search(orig):
            try:
                seg["romaji_text"] = get_romaji(orig)
            except Exception as e:
                logger.warning(f"罗马音生成失败 [{orig}]: {e}")
                seg["romaji_text"] = ""

    result["is_trilingual"] = True
    result["romaji_added"] = True
    result["segments"] = segments
    return result


def add_romaji_to_lyrics_data(
    lyrics_data, detected_lang=None, filename=None, artist=None
):
    """给 (ts, text) 形式的歌词逐行生成罗马音。

    text 形如 "日文\n中文"（双语）或 "日文"（单语）时，
    输出统一为 "日文\n罗马音\n中文" 或 "日文\n罗马音" 三语/双语结构。
    非日语直接原样返回。
    """
    if not is_japanese_lyrics(
        lyrics_data, detected_lang=detected_lang, filename=filename, artist=artist
    ):
        return lyrics_data

    out = []
    for ts, text in lyrics_data:
        lines = (text or "").split("\n")
        orig = lines[0].strip() if lines else ""
        if not _KANA_RE.search(orig):
            out.append((ts, text))
            continue

        # 已有罗马音：保持原文结构不变，避免把译文挤到第 4 行后被截断丢失。
        if len(lines) >= 2 and _looks_like_romaji(lines[1]):
            out.append((ts, text))
            continue

        try:
            romaji = get_romaji(orig)
        except Exception:
            romaji = ""
        if len(lines) >= 2:
            rest = "\n".join(lines[1:])
            new_text = f"{orig}\n{romaji}\n{rest}".rstrip("\n")
        else:
            new_text = f"{orig}\n{romaji}"
        out.append((ts, new_text))
    return out


# ============================================================================
# LLM API 整首翻译 (OpenAI 兼容)
# ============================================================================


def translate_with_llm_api(
    lyrics_data,
    api_config,
    audio_path,
    local_model_dir=None,
    detected_lang=None,
    whisper_model_size="large-v3",
):
    """
    将整首带时间戳歌词一次性发给 LLM API 翻译 (OpenAI 兼容端点)。
    返回结构化 segments。
    """
    endpoint = api_config.get("endpoint")
    model_name = api_config.get("model")
    if not model_name:
        raise ValueError("api_config 缺少 'model'")
    provider = api_config.get("provider", "")
    timeout = api_config.get("timeout", 120)
    temperature = api_config.get("temperature", 0.7)
    response_format = api_config.get("response_format", {"type": "json_object"})
    max_tokens = api_config.get("max_tokens")

    # 构建带时间戳的歌词文本
    lyrics_text = "".join(f"{_format_timestamp(ts)}{txt}\n" for ts, txt in lyrics_data)

    prompt = api_config.get(
        "prompt",
        "严格逐行翻译下面每一行日文歌词为简体中文。"
        "规则：输入行 `[时间戳]日文`，输出 `[相同时间戳]中文`。"
        "一行对一行，多少行就输出多少行，绝不合并、绝不加说明、绝不输出任何解释。"
        "只输出译文。\n",
    )

    messages = [{"role": "user", "content": f"{prompt}\n{lyrics_text}"}]
    if api_config.get("prompt_system"):
        messages.insert(0, {"role": "system", "content": api_config["prompt_system"]})

    payload = {"model": model_name, "messages": messages, "temperature": temperature}
    if max_tokens:
        payload["max_tokens"] = max_tokens
    if response_format:
        payload["response_format"] = response_format

    try:
        logger.info(f"调用 {provider} API 翻译整首歌词 ({len(lyrics_data)} 行)")
        resp = requests.post(
            endpoint,
            headers={
                "Authorization": f"Bearer {api_config['api_key']}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
        if resp.status_code != 200:
            raise Exception(f"API 请求失败: {resp.status_code}")
        result = resp.json()
        translated_text = result["choices"][0]["message"]["content"]
        return parse_llm_translation(lyrics_data, translated_text, api_config)
    except Exception as e:
        logger.error(f"{provider} API 翻译失败: {e}")
        return translate_line_by_line_fallback(
            lyrics_data,
            audio_path,
            local_model_dir,
            detected_lang,
            whisper_model_size,
        )


def translate_line_by_line_fallback(
    lyrics_data,
    audio_path,
    local_model_dir=None,
    detected_lang=None,
    whisper_model_size="large-v3",
):
    """API 翻译失败时回退到本地模型逐行翻译。"""
    logger.warning("API 翻译失败，回退到逐行翻译")
    if detected_lang is None:
        detected_lang = detect_language(audio_path, whisper_model_size)
    if detected_lang == "zh":
        segments = [
            {
                "start": ts / 1000.0,
                "end": ts / 1000.0 + 3.0,
                "original_text": txt,
                "translated_text": txt,
            }
            for ts, txt in lyrics_data
        ]
        return {
            "segments": segments,
            "language": detected_lang,
            "is_bilingual": False,
            "source": "existing_chinese",
        }
    return process_lyrics_with_translation(
        lyrics_data,
        audio_path,
        local_model_dir,
        "line_by_line",
        None,
        detected_lang,
        whisper_model_size,
    )


def parse_llm_translation(lyrics_data, translated_text, api_config=None):
    """解析 API 返回的翻译结果: 优先 JSON，回退逐行对齐。"""
    json_segments = _parse_llm_json(lyrics_data, translated_text)
    if json_segments is not None:
        return json_segments

    lines = [ln.strip() for ln in translated_text.splitlines() if ln.strip()]
    if lines and len(lines) == len(lyrics_data):
        segments = []
        for (ts, orig), line in zip(lyrics_data, lines):
            trans = line.split("]", 1)[1].strip() if "]" in line else line
            segments.append(
                {
                    "start": ts / 1000.0,
                    "end": ts / 1000.0 + 3.0,
                    "original_text": orig,
                    "translated_text": trans,
                }
            )
        return {
            "segments": segments,
            "language": "unknown",
            "is_bilingual": True,
            "source": "llm_api",
        }

    logger.warning(
        f"API 返回行数 ({len(lines)}) 与原文 ({len(lyrics_data)}) 不匹配，智能对齐"
    )
    return smart_match_translation(lyrics_data, lines)


def _parse_llm_json(lyrics_data, translated_text):
    """尝试将 API 返回解析为 JSON 并按原文内容匹配时间戳。"""
    text = translated_text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    try:
        data = json.loads(text)
    except Exception:
        return None

    items = None
    if isinstance(data, list):
        items = data
    elif isinstance(data, dict):
        for key in ("translation", "segments", "lines", "data"):
            if key in data and isinstance(data[key], list):
                items = data[key]
                break
    if not items:
        return None

    pairs = []
    for it in items:
        if not isinstance(it, dict):
            continue
        orig = it.get("original") or it.get("source") or it.get("原词")
        trans = it.get("translated") or it.get("translation") or it.get("译文")
        if orig and trans:
            pairs.append((str(orig).strip(), str(trans).strip()))

    if not pairs:
        return None

    text_to_ts = {str(txt).strip(): ts for ts, txt in lyrics_data}
    segments = []
    for orig, trans in pairs:
        ts = text_to_ts.get(orig)
        if ts is None:
            norm = re.sub(r"\s+", "", orig)
            for raw_txt, cand_ts in text_to_ts.items():
                if re.sub(r"\s+", "", raw_txt) == norm:
                    ts = cand_ts
                    break
        if ts is None:
            logger.warning(f"JSON 翻译未匹配到原文: {orig!r}")
            continue
        segments.append(
            {
                "start": ts / 1000.0,
                "end": ts / 1000.0 + 3.0,
                "original_text": orig,
                "translated_text": trans,
            }
        )
    return {
        "segments": segments,
        "language": "unknown",
        "is_bilingual": True,
        "source": "llm_api_json",
    }


def smart_match_translation(lyrics_data, translated_lines):
    """行数不匹配时按时间戳 + 顺序智能对齐。"""
    by_time = {}
    untimed = []
    for line in translated_lines:
        line = line.strip()
        if not line:
            continue
        m = re.match(r"^\[(\d{1,2}):(\d{1,2})(?:[.:](\d{1,3}))?\]\s*(.*)$", line)
        if m:
            ts = int(m.group(1)) * 60000 + int(m.group(2)) * 1000
            frac = (m.group(3) or "0")[:3].ljust(3, "0")
            ts += int(frac)
            by_time[ts] = m.group(4).strip()
        else:
            untimed.append(line)

    segments = []
    for ts, orig in lyrics_data:
        trans = by_time.get(ts)
        if trans is None:
            for t, txt in by_time.items():
                if abs(t - ts) <= 1500:
                    trans = txt
                    break
        if trans is None and untimed:
            trans = untimed.pop(0)
        if trans is None:
            trans = orig
        segments.append(
            {
                "start": ts / 1000.0,
                "end": ts / 1000.0 + 3.0,
                "original_text": orig,
                "translated_text": trans,
            }
        )
    return {
        "segments": segments,
        "language": "unknown",
        "is_bilingual": True,
        "source": "llm_api",
    }


# ============================================================================
# 多 GPU 本地翻译
# ============================================================================


def translate_with_local_model_multi_gpu(
    transcription, detected_lang, local_model_dir, device
):
    """多 GPU 优化的本地模型翻译。"""
    if device is None:
        device = _get_gpu_manager().device
    model_config = get_model_config(local_model_dir)
    tokenizer, model = load_translation_model(
        model_config["model_name"], local_model_dir, device
    )
    src_lang, tgt_lang = _configure_tokenizer_lang(
        tokenizer, model_config, detected_lang
    )
    forced_bos_id = _get_forced_bos_id(tokenizer, tgt_lang, model_config["is_nllb"])

    # 按段打包翻译
    seg_texts = [
        s["text"].strip()
        for s in transcription["segments"]
        if s.get("text", "").strip()
    ]
    chunks = _pack_chunks(seg_texts, model_config["chunk_size"])

    translated_chunks = []
    for chunk in tqdm(chunks, desc="翻译进度"):
        encoded = tokenizer(chunk, return_tensors="pt", padding=True).to(device)
        generated = _generate_translation(model, encoded, forced_bos_id)
        translated_chunks.append(
            tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
        )

    translated_text = " ".join(translated_chunks)

    # 逐段翻译保留时间戳
    segments = []
    for seg in tqdm(transcription["segments"], desc="分段翻译"):
        encoded = tokenizer(seg["text"], return_tensors="pt", padding=True).to(device)
        generated = _generate_translation(model, encoded, forced_bos_id)
        trans = tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
        segments.append(
            {
                "start": seg["start"],
                "end": seg["end"],
                "original_text": seg["text"],
                "translated_text": trans,
            }
        )

    del model
    cleanup_gpu()

    # 繁简转换
    try:
        from zhconv import convert

        for seg in segments:
            seg["translated_text"] = convert(seg["translated_text"], "zh-cn")
    except ImportError:
        pass

    return {
        "original_text": transcription["text"],
        "translated_text": translated_text,
        "segments": segments,
        "language": detected_lang,
        "duration": 0,
    }


def _pack_chunks(texts, max_chars):
    """将文本列表按字符上限打包为 chunk。"""
    chunks = []
    cur = ""
    for t in texts:
        if len(cur) + len(t) + 1 > max_chars and cur:
            chunks.append(cur)
            cur = t
        else:
            cur = f"{cur} {t}".strip() if cur else t
    if cur:
        chunks.append(cur)
    return chunks


# ============================================================================
# Demucs 人声分离
# ============================================================================


def separate_vocals_with_demucs(audio_path, output_dir=None, demucs_config=None):
    """使用 Demucs 从音乐中分离人声。返回人声文件路径或 None。"""
    demucs_api = _get_demucs_api()
    if not demucs_api:
        logger.warning("Demucs 不可用，跳过人声分离")
        return None
    cfg = demucs_config or DEMUCS_CONFIG
    if not cfg.get("enabled", True):
        return None

    try:
        logger.info("=" * 50)
        logger.info(f"Demucs 人声分离: 模型={cfg['model']}")
        device = cfg.get("device", "auto")
        if device == "auto":
            device = get_device()

        hf_endpoint = cfg.get("hf_endpoint", "https://hf-mirror.com")
        if hf_endpoint:
            os.environ.setdefault("HF_ENDPOINT", hf_endpoint)

        repo_path = Path(cfg["local_repo"]) if cfg.get("local_repo") else None

        use_temp = output_dir is None
        if use_temp:
            output_dir = tempfile.mkdtemp(prefix="demucs_vocals_")
        os.makedirs(output_dir, exist_ok=True)

        separator = demucs_api.Separator(
            model=cfg["model"],
            repo=repo_path,
            device=device,
            segment=cfg.get("segment"),
            shifts=cfg.get("shifts", 1),
        )
        logger.info("正在分离人声...")

        import threading as _threading

        result_holder = [None]
        error_holder = [None]

        def _run_separation():
            try:
                result_holder[0] = separator.separate_audio_file(Path(audio_path))
            except Exception as ex:
                error_holder[0] = ex

        thread = _threading.Thread(target=_run_separation, daemon=True)
        thread.start()

        with tqdm(desc="Demucs 分离人声", bar_format="{desc}: {elapsed}") as pbar:
            while thread.is_alive():
                pbar.update(0)
                thread.join(0.1)

        if error_holder[0] is not None:
            raise error_holder[0]
        _mix, stems = result_holder[0]

        vocal_filename = (
            os.path.splitext(os.path.basename(audio_path))[0] + "_vocals.wav"
        )
        vocal_path = os.path.join(output_dir, vocal_filename)
        _get_demucs_api().save_audio(
            stems["vocals"],
            vocal_path,
            samplerate=separator.samplerate,
            bits_per_sample=24,
        )
        logger.info(f"人声分离完成 → {vocal_path}")
        return vocal_path
    except Exception as e:
        logger.warning(f"Demucs 人声分离失败: {e}")
        return None


# ============================================================================
# VAD 语音检测
# ============================================================================

_vad_pipeline_cache = None


def _get_vad_pipeline():
    """加载 pyannote VAD pipeline (本地优先，带缓存)。"""
    global _vad_pipeline_cache
    if _vad_pipeline_cache is not None:
        return _vad_pipeline_cache

    logger.info("加载 pyannote VAD 模型...")
    os.environ.setdefault("HF_ENDPOINT", VAD_MODEL_CONFIG["hf_mirror"])
    model_dir = VAD_MODEL_CONFIG["local_path"]

    local_bin = os.path.join(model_dir, "pytorch_model.bin")
    if os.path.isfile(local_bin):
        try:
            from pyannote.audio import Model

            vad_model = Model.from_pretrained(local_bin, strict=False)
            _vad_pipeline_cache = VoiceActivityDetection(segmentation=vad_model)
            _vad_pipeline_cache.instantiate(
                {
                    "onset": 0.5,
                    "offset": 0.5,
                    "min_duration_on": 0.0,
                    "min_duration_off": 0.0,
                }
            )
            logger.info("pyannote VAD 本地模型加载成功")
            return _vad_pipeline_cache
        except Exception as e:
            logger.warning(f"本地 VAD 加载失败: {e}")

    try:
        from pyannote.audio import Pipeline

        _vad_pipeline_cache = Pipeline.from_pretrained(
            VAD_MODEL_CONFIG["model_name"],
            use_auth_token=False,
        )
        logger.info("pyannote VAD 在线模型加载成功")
    except Exception as e:
        logger.warning(f"pyannote VAD 在线加载失败: {e}")
    return _vad_pipeline_cache


def _release_vad_pipeline():
    global _vad_pipeline_cache
    if _vad_pipeline_cache is not None:
        del _vad_pipeline_cache
        _vad_pipeline_cache = None
        cleanup_gpu()


def _get_speech_segments_webrtcvad(audio_path):
    """webrtcvad 检测语音段 (纯本地 fallback)。"""
    logger.info("运行 webrtcvad 检测语音段...")
    waveform, sr = torchaudio.load(audio_path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0, keepdim=True)
    if sr != 16000:
        waveform = torchaudio.transforms.Resample(orig_freq=sr, new_freq=16000)(
            waveform
        )
        sr = 16000
    audio_data = (waveform.numpy().squeeze() * 32767).astype(np.int16)

    vad = webrtcvad.Vad()
    vad.set_mode(3)
    frame_ms = 30
    frame_size = int(sr * frame_ms / 1000)

    speech_frames = []
    for i in range(0, len(audio_data) - frame_size + 1, frame_size):
        if vad.is_speech(audio_data[i : i + frame_size].tobytes(), sr):
            speech_frames.append(i / sr)

    if not speech_frames:
        return []

    segments = []
    seg_start = speech_frames[0]
    prev = speech_frames[0]
    for ft in speech_frames[1:]:
        if ft - prev > frame_ms / 1000 * 2:
            segments.append((seg_start, prev + frame_ms / 1000))
            seg_start = ft
        prev = ft
    segments.append((seg_start, prev + frame_ms / 1000))

    # 合并短间隙
    merged = []
    if segments:
        ms_, me_ = segments[0]
        for ns, ne in segments[1:]:
            if ns - me <= 0.3:
                me = ne
            else:
                merged.append((ms_, me_))
                ms_, me_ = ns, ne
        merged.append((ms_, me_))

    total_speech = sum(e - s for s, e in merged)
    logger.info(f"   VAD 检测到 {len(merged)} 个语音段，总时长 {total_speech:.1f}s")
    return merged


def _get_speech_segments_from_vad(audio_path, vad_pipeline):
    """对纯净人声运行 pyannote VAD，返回语音段时间线。"""
    logger.info("运行 pyannote VAD 检测语音段时间线...")
    vad_result = vad_pipeline(audio_path)
    segments = [(r.start, r.end) for r in vad_result.get_timeline().support()]
    total_speech = sum(e - s for s, e in segments)
    logger.info(f"   VAD 检测到 {len(segments)} 个语音段，总时长 {total_speech:.1f}s")
    return segments


def _merge_speech_segments(speech_segments, merge_gap=2.0):
    """合并重叠或短间隔的 VAD 语音段为互不相交的连续块。"""
    if not speech_segments:
        return []
    sorted_segs = sorted(speech_segments, key=lambda s: s[0])
    merged_blocks = []
    block_start, block_end = sorted_segs[0]
    for seg_start, seg_end in sorted_segs[1:]:
        if seg_start - block_end <= merge_gap:
            block_end = max(block_end, seg_end)
        else:
            merged_blocks.append((block_start, block_end))
            block_start, block_end = seg_start, seg_end
    merged_blocks.append((block_start, block_end))
    logger.info(
        f"   合并后: {len(speech_segments)} → {len(merged_blocks)} 个连续语音块"
    )
    return merged_blocks


def _merge_tail_short_blocks(merged_blocks, min_duration=15.0, max_gap=6.0):
    """把尾部过短的语音块合并到前一块，改善短块识别质量。

    whisper（含 large-v3 / large-v3-turbo）对孤立短块——尤其是音乐尾奏里
    VAD 切出的碎片段——容易幻觉乱词（本例中 11.4s 的尾块被两路都识别崩了）。
    若末块时长 < min_duration 且与前块间隔 < max_gap，则并入前块，
    让模型拿到更完整的上文，减少幻觉。
    """
    if len(merged_blocks) < 2:
        return merged_blocks
    blocks = list(merged_blocks)
    last_start, last_end = blocks[-1]
    last_dur = last_end - last_start
    if last_dur >= min_duration:
        return blocks

    prev_start, prev_end = blocks[-2]
    gap = last_start - prev_end
    if gap > max_gap:
        return blocks

    blocks[-2] = (prev_start, max(prev_end, last_end))
    blocks.pop()
    logger.info(
        f"   尾部短块合并: 末块 {last_dur:.1f}s 并入前块 → 前块时长 "
        f"{blocks[-1][1] - blocks[-1][0]:.1f}s"
    )
    return blocks


def _transcribe_single_block_with_fallback(
    whisper_model, block_path, whisper_options, block_duration
):
    """转录单个语音块，并在疑似幻觉时用策略 C/D 回退重试。"""
    t_start = time.time()
    result = whisper_model.transcribe(block_path, **whisper_options)
    elapsed = time.time() - t_start

    segs = result.get("segments", [])
    chars = len(result.get("text", ""))
    chars_per_sec = chars / block_duration if block_duration > 0 else 0
    total_frames = block_duration * 100
    decoding_speed = total_frames / elapsed if elapsed > 0 else 0

    logger.info(
        f"      → 转录返回: {len(segs)} 个段, {chars} 字符 "
        f"(耗时 {elapsed:.1f}s, {chars_per_sec:.1f} 字符/秒, 解码 {decoding_speed:.0f} fps)"
    )

    is_hallucination = (chars_per_sec < 1.0) and (decoding_speed > 500)
    if not is_hallucination:
        return segs, elapsed

    logger.warning(f"   ⚠️ 疑似幻觉: {chars_per_sec:.1f} 字符/秒 → 回退重试")

    fallback_c = dict(whisper_options)
    fallback_c["temperature"] = 0.0
    fallback_c["beam_size"] = 1
    fallback_c["best_of"] = 1
    fallback_c["compression_ratio_threshold"] = 10.0
    try:
        result_c = whisper_model.transcribe(block_path, **fallback_c)
        segs_c = result_c.get("segments", [])
        chars_c = len(result_c.get("text", ""))
    except Exception:
        segs_c, chars_c = [], 0

    fallback_d = dict(fallback_c)
    fallback_d["initial_prompt"] = "歌詞"
    try:
        result_d = whisper_model.transcribe(block_path, **fallback_d)
        segs_d = result_d.get("segments", [])
        chars_d = len(result_d.get("text", ""))
    except Exception:
        segs_d, chars_d = [], 0

    candidates = [(chars, segs), (chars_c, segs_c), (chars_d, segs_d)]
    best_chars, best_segs = max(candidates, key=lambda x: x[0])
    logger.info(f"   ℹ️ 选择最优结果: {best_chars} 字符")
    return best_segs, elapsed


def _split_speech_blocks(audio_path, vad_pipeline=None):
    """VAD 切分人声音频为自然块，返回 (chunks, tmpdir)。

    chunks 为 [(block_start, block_end, chunk_path), ...]，按时间递增，
    时间戳为「在原音频中的绝对时间（秒）」。本地 Whisper 与 Groq API
    共用同一份切片，保证两路转录工作流一致（都能经 VAD 切片后再送模型，
    避免 Groq 收到整段长音频触发 413 长度超限）。
    """
    waveform, sr = torchaudio.load(audio_path)
    if waveform.shape[0] > 1:
        waveform = waveform.mean(dim=0)
    else:
        waveform = waveform.squeeze(0)

    if vad_pipeline is None:
        vad_pipeline = _get_vad_pipeline()

    if vad_pipeline is not None:
        speech_segments = _get_speech_segments_from_vad(audio_path, vad_pipeline)
    else:
        logger.warning("pyannote VAD 不可用，使用 webrtcvad 替代")
        speech_segments = _get_speech_segments_webrtcvad(audio_path)

    if not speech_segments:
        logger.info("VAD 未检测到语音，可能是纯音乐")
        return [], None

    merged_blocks = _merge_speech_segments(speech_segments)
    merged_blocks = _merge_tail_short_blocks(merged_blocks)
    tmpdir = tempfile.mkdtemp(prefix="whisper_blocks_")
    chunks = []

    for bi, (block_start, block_end) in enumerate(merged_blocks):
        block_duration = block_end - block_start
        start_sample = int(block_start * sr)
        end_sample = int(min(block_end * sr, len(waveform)))
        chunk = waveform[start_sample:end_sample]

        if chunk.numel() == 0 or chunk.abs().max() < 0.001:
            continue

        chunk_path = os.path.join(tmpdir, f"block_{bi:04d}.wav")
        torchaudio.save(chunk_path, chunk.unsqueeze(0), sr)
        logger.info(
            f"   🎤 切块 {bi}: {block_start:.1f}s → {block_end:.1f}s (时长 {block_duration:.1f}s)"
        )
        chunks.append((block_start, block_end, chunk_path))

    return chunks, tmpdir


def _transcribe_vad_guided(
    whisper_model, audio_path, whisper_options, vad_pipeline=None
):
    """VAD 引导的按自然块转录 —— 每块独立转录，时间戳锚定到块的原始起点。"""
    chunks, tmpdir = _split_speech_blocks(audio_path, vad_pipeline=vad_pipeline)

    if not chunks:
        return {
            "text": "",
            "segments": [],
            "language": whisper_options.get("language", ""),
        }

    all_segments = []
    total_time = 0.0

    try:
        for block_start, block_end, chunk_path in chunks:
            block_duration = block_end - block_start
            segs, elapsed = _transcribe_single_block_with_fallback(
                whisper_model,
                chunk_path,
                whisper_options,
                block_duration,
            )
            total_time += elapsed

            for seg in segs:
                seg_start = seg.get("start", 0)
                seg_end = seg.get("end", 0)
                text = seg.get("text", "").strip()
                if not text or len(text) <= 1:
                    continue
                if text in (
                    "歌詞",
                    "歌词",
                    "lyrics",
                    "♪",
                    "ご視聴ありがとうございました",
                ):
                    continue
                all_segments.append(
                    {
                        "start": block_start + seg_start,
                        "end": block_start + seg_end,
                        "text": text,
                    }
                )
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    all_segments.sort(key=lambda s: s["start"])
    full_text = " ".join(s["text"] for s in all_segments)
    logger.info(
        f"   ✅ 按自然块转录完成: {len(all_segments)} 个段落 ({total_time:.1f}s)"
    )
    return {
        "text": full_text,
        "segments": all_segments,
        "language": whisper_options.get("language", ""),
    }


def _merge_segments_for_translation(segments, max_gap=0.8, max_chars=120):
    """把时间上紧密相邻的碎段合并为完整歌词句，提升翻译质量。"""
    if not segments:
        return []
    merged = []
    cur = dict(segments[0])
    for seg in segments[1:]:
        gap = seg["start"] - cur["end"]
        combined_len = len(cur["text"]) + len(seg["text"])
        if gap <= max_gap and combined_len <= max_chars:
            cur["text"] = f"{cur['text']} {seg['text']}".strip()
            cur["end"] = seg["end"]
        else:
            merged.append(cur)
            cur = dict(seg)
    merged.append(cur)
    return merged


# ============================================================================
# 安全歌词检查 / 文件操作包装
# ============================================================================


def safe_check_and_process_existing_lyrics(
    audio_path,
    local_model_dir=None,
    translation_mode="line_by_line",
    llm_api_config=None,
    whisper_model_size="large-v3",
):
    """安全的歌词检查：文件不存在/为空直接跳过，损坏 MP3 自动修复后重试。"""
    if not os.path.exists(audio_path):
        logger.warning(f"文件不存在: {audio_path}")
        return None
    if os.path.getsize(audio_path) == 0:
        logger.warning(f"文件为空: {audio_path}")
        return None
    audio = _safe_open_audio(audio_path)
    if audio is None:
        logger.warning(f"无法识别音频文件: {audio_path}")
        return None
    return check_and_process_existing_lyrics(
        audio_path,
        local_model_dir,
        translation_mode,
        llm_api_config,
        whisper_model_size=whisper_model_size,
    )


def safe_file_operation(audio_path, operation_func, *args, **kwargs):
    """安全的文件操作包装：损坏 MP3 自动修复后重试一次操作。"""
    if not os.path.exists(audio_path):
        logger.warning(f"文件不存在: {audio_path}")
        return None
    if os.path.getsize(audio_path) == 0:
        logger.warning(f"文件为空: {audio_path}")
        return None
    try:
        return operation_func(audio_path, *args, **kwargs)
    except Exception as e:
        if audio_path.lower().endswith(".mp3") and _is_mp3_header_error(e):
            logger.info("检测到 MP3 文件头错误，尝试自动修复...")
            ok, _, err = repair_mp3_file(audio_path)
            if ok:
                logger.info("文件修复成功，重新执行操作...")
                return operation_func(audio_path, *args, **kwargs)
            logger.error(f"MP3 修复失败: {err}")
            return None
        logger.warning(f"文件操作出错: {e}")
        return None


def check_output_file_complete(audio_path):
    """检查输出目录是否已有处理完成的文件（含 M4A→MP3 映射与纯音乐特殊标签）。"""
    audio_output_dir = os.path.join(os.path.dirname(audio_path), "audio_with_lyrics")
    base_name = os.path.basename(audio_path)
    name, ext = os.path.splitext(base_name)
    if ext.lower() == ".m4a":
        output_path = os.path.join(audio_output_dir, name + ".mp3")
    else:
        output_path = os.path.join(audio_output_dir, base_name)
    if not os.path.exists(output_path):
        return False

    def check_audio_file(file_path):
        try:
            audio = File(file_path)
            if audio is None:
                return False
            if audio.tags and isinstance(audio.tags, ID3):
                sylt = audio.tags.getall("SYLT")
                uslt = audio.tags.getall("USLT")
                if sylt and uslt:
                    if (
                        uslt[0].text == "纯音乐 (Instrumental)"
                        and sylt[0].text
                        and sylt[0].text[0][0] == "纯音乐 (Instrumental)"
                    ):
                        logger.info(f"文件是已处理的纯音乐: {output_path}")
                    else:
                        logger.info(f"文件已处理且包含完整歌词: {output_path}")
                    return True
            elif isinstance(audio, FLAC) and audio.tags:
                has_synced = any(
                    f in audio.tags
                    for f in ["SYNCED LYRICS", "SYNCED_LYRICS", "slyrics", "SLYRICS"]
                )
                has_unsynced = any(f in audio.tags for f in ["LYRICS", "lyrics"])
                if has_synced and has_unsynced:
                    unsynced = audio.tags.get("LYRICS", audio.tags.get("lyrics", [""]))
                    unsynced_text = unsynced[0] if unsynced else ""
                    synced_text = ""
                    for sf in ["SYNCED_LYRICS", "SYNCED LYRICS", "slyrics", "SLYRICS"]:
                        if sf in audio.tags:
                            synced_text = audio.tags.get(sf, [""])
                            if isinstance(synced_text, list):
                                synced_text = "\n".join(synced_text)
                            break
                    if (
                        unsynced_text == "纯音乐 (Instrumental)"
                        and "纯音乐 (Instrumental)" in synced_text
                    ):
                        logger.info(f"文件是已处理的纯音乐: {output_path}")
                    else:
                        logger.info(f"文件已处理且包含完整歌词: {output_path}")
                    return True
            logger.info(f"文件已存在但不包含完整歌词: {output_path}")
            return False
        except Exception as e:
            logger.warning(f"检查输出文件时出错: {e}")
            return False

    return safe_file_operation(output_path, check_audio_file)


# ============================================================================
# romaji_only 子模式：仅对已有歌词补罗马音
# ============================================================================


_METADATA_START = (
    "作词作曲",
    "作詞作曲",
    "词曲",
    "詞曲",
    "作词",
    "作詞",
    "作曲",
    "编曲",
    "編曲",
    "演唱",
    "歌手",
    "制作人",
    "製作人",
    "混音师",
    "混音師",
    "混音工程师",
    "混音工程師",
    "混音",
)


def _is_metadata_line(text):
    """判断一行是否为元数据行（作词/作曲/编曲/歌手/制作人/混音等）。

    用 startswith 而非子串匹配，避免误删歌词正文中含这些词的行。
    text 可能形如 "作词 : 未知瑠"、"作詞・作曲・編曲"、"制作人 : xxx"、
    "作词作曲 李宗盛"、"混音师" 等。
    """
    t = (text or "").strip()
    if not t:
        return False
    # 处理 "作词 : xxx"、"作詞・作曲"、"制作人/xxx"、"作词作曲 李宗盛" 等复合形式
    for kw in _METADATA_START:
        if t.startswith(kw):
            # 元数据关键字后应紧跟分隔符（:：∶・/空格等）而非普通歌词文字，
            # 避免 "歌手舞" 这种极端情况误判（实际歌词很少见，但保守处理）
            rest = t[len(kw) :]
            if not rest:
                return True
            # 冒号类、顿号类、斜杠、空格、全角空格等分隔符
            if rest[0] in " :：∶﹕・/｜|（）()　\t":
                return True
    return False


def _looks_chinese_translation(text):
    """判断一行是否为中文译文：含 CJK 汉字且无日文假名。"""
    t = (text or "").strip()
    if not t:
        return False
    if _KANA_RE.search(t):
        return False
    return bool(_KANJI_RE.search(t))


def _pair_by_timestamp_tolerance(orig, trans, tolerance_ms=600):
    """按时间戳把译文配对到原文，支持 ±tolerance_ms 容差。

    原歌词与翻译段的时间戳常因来源不同而存在几十到几百毫秒的偏差
    （如 00:03.391 vs 00:03.690），精确匹配会漏配。这里对每个原文
    时间戳在容差窗口内找最近的译文。

    原文、译文都按时间戳单调递增。外层 j 指针只前进、跳过已过期的
    译文（对后续原文也不可能匹配）；内层用独立游标 k 在容差窗口内
    找最近者，避免污染 j。
    返回 {orig_ts: 译文文本}。
    """
    if not orig or not trans:
        return {}
    orig = sorted(orig)
    trans = sorted(trans, key=lambda x: x[0])
    n = len(trans)
    result = {}
    j = 0
    for ots, _otext in orig:
        # 跳过已过期译文：其时间戳早于当前原文 - 容差，对当前及后续原文都不可能匹配
        while j < n and trans[j][0] < ots - tolerance_ms:
            j += 1
        # 在 [ots - tolerance, ots + tolerance] 窗口内找最近的译文
        best = None
        best_diff = tolerance_ms + 1
        k = j
        while k < n and trans[k][0] <= ots + tolerance_ms:
            adiff = abs(trans[k][0] - ots)
            if adiff < best_diff:
                best = trans[k][1]
                best_diff = adiff
            k += 1
        if best is not None:
            result[ots] = best
    return result


def _extract_translation_map_from_flac_unsynced(raw_text):
    """从 FLAC 非同步 lyrics 字段提取 {timestamp_ms: 中文译文}。

    适配三种常见结构：
      1. 「原歌词 / 翻译」双段式（各自带时间戳，按时间戳配对）
      2. 每行带时间戳、译文用【】包裹（与原文同时间戳）
      3. 每行带时间戳、译文为裸中文（与原文同时间戳，无【】包裹）
    """
    if not raw_text:
        return {}

    trans_map = {}

    double_section_markers = (
        "原歌词",
        "原歌詞",
        "原文",
        "日本語",
        "日文",
        "翻译",
        "翻譯",
        "译文",
        "譯文",
        "中文",
    )
    has_double_marker = any(
        any(m in line for m in double_section_markers) for line in raw_text.splitlines()
    )
    if has_double_marker:
        section = None
        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            if not line.startswith("["):
                if line.startswith(("翻译", "翻譯", "译文", "譯文", "中文")):
                    section = "trans"
                elif line.startswith(("原歌词", "原歌詞", "原文", "日本語", "日文")):
                    section = "orig"
                continue
            parsed = _parse_timestamp_line(line)
            if parsed is None:
                continue
            ts, text = parsed
            if section == "trans" and text:
                if _is_metadata_line(text):
                    continue
                # 过滤括号注释行，如 "(歌词翻译来源为B站up主...)"
                if text.startswith("(") or text.startswith("（"):
                    continue
                trans_map[ts] = text
        return trans_map

    # 单段式：按时间戳分组，优先取【】译文，否则取裸中文译文
    by_ts = {}
    for line in raw_text.splitlines():
        line = line.strip()
        parsed = _parse_timestamp_line(line)
        if parsed is None:
            continue
        ts, text = parsed
        if not text:
            continue
        if text.startswith(_METADATA_START):
            continue
        by_ts.setdefault(ts, []).append(text)

    for ts, texts in by_ts.items():
        for t in texts:
            if t.startswith("【"):
                trans_map[ts] = t.strip("【】").strip()
                break
        else:
            for t in texts:
                if _looks_chinese_translation(t):
                    trans_map[ts] = t
                    break
    return trans_map


def _parse_flac_unsynced_lyrics(raw_text):
    """解析 FLAC 非同步 lyrics 字段 → [(timestamp_ms, "日文\\n罗马音\\n中文"), ...]。

    支持三种常见结构：
      1. "原歌词:" / "翻译:" 双段式（两段各自带时间戳，按时间戳配对）
      2. 单段内嵌续行 LRC（罗马音/译文紧跟在原文行后面，没有自己的时间戳）
      3. 纯单段普通 LRC

    跳过作词/作曲/元数据行；第 2 种结构直接保留全部续行，避免把罗马音/译文丢掉。
    """
    if not raw_text:
        return []

    # 先判断是否存在明确的双段标记，有 → 走老分支
    double_section_markers = (
        "原歌词",
        "原歌詞",
        "原文",
        "日本語",
        "日文",
        "翻译",
        "翻譯",
        "译文",
        "譯文",
        "中文",
    )
    has_double_marker = any(
        any(m in line for m in double_section_markers) for line in raw_text.splitlines()
    )
    if has_double_marker:
        orig = []
        trans = []
        section = None  # None / "orig" / "trans"

        for line in raw_text.splitlines():
            line = line.strip()
            if not line:
                continue
            # 无时间戳行 → 段落标记识别
            if not line.startswith("["):
                if line.startswith(("原歌词", "原歌詞", "原文", "日本語", "日文")):
                    section = "orig"
                elif line.startswith(("翻译", "翻譯", "译文", "譯文", "中文")):
                    section = "trans"
                continue
            parsed = _parse_timestamp_line(line)
            if parsed is None:
                continue  # 跳过 [by:xxx] 等元数据
            ts, text = parsed
            if not text:
                continue
            if _is_metadata_line(text):
                continue
            if section == "trans":
                trans.append((ts, text))
            else:
                orig.append((ts, text))

        if not orig:
            return []

        orig.sort(key=lambda x: x[0])

        if trans:
            trans_map = _pair_by_timestamp_tolerance(orig, trans)
            return [
                (ts, f"{txt}\n{trans_map[ts]}") if ts in trans_map else (ts, txt)
                for ts, txt in orig
            ]
        return orig

    # 无分段标记 → 用续行保留解析器处理单段，保证罗马音/译文续行不会丢
    result = _parse_synced_with_continuations(raw_text)
    filtered = []
    for ts, text in result:
        # 只过滤整行是元数据的（取首行判断），正文里的普通行不误删
        first_line = (text or "").split("\n", 1)[0]
        if not text.strip() or _is_metadata_line(first_line):
            continue
        filtered.append((ts, text))
    return filtered


def process_existing_lyrics_romaji_only(audio_path):
    """仅对已有歌词补罗马音（mode 2 的 romaji_only 子模式）。

    复用 mode 2 的精确日语判断（is_japanese_lyrics）与逐行内联补罗马音
    （add_romaji_to_lyrics_data），产出与 mode 2 三语一致的 segments 结构，
    但不做转录 / 翻译 / 语言检测。

    输出 segment 结构：
      original_text = 日文原文
      romaji_text   = 罗马音（新增）
      translated_text = 已有中文译文（若存在），否则为空
    """
    audio = _safe_open_audio(audio_path)
    if audio is None:
        return None

    filename = os.path.basename(audio_path)
    tags = audio.tags
    lyrics_data = None
    source_name = None

    # ---- MP3 (ID3) ----
    if tags and isinstance(tags, ID3):
        sylt_frames = tags.getall("SYLT")
        if sylt_frames and sylt_frames[0].text:
            lyrics_data = [(ts, txt) for txt, ts in sylt_frames[0].text]
            source_name = "sylt"
        if lyrics_data is None:
            uslt_frames = tags.getall("USLT")
            if uslt_frames:
                content = (
                    uslt_frames[0].text if hasattr(uslt_frames[0], "text") else None
                )
                if content:
                    lyrics_data = extract_lyrics_from_uslt(content)
                    if lyrics_data:
                        source_name = "uslt"

    # ---- FLAC (Vorbis) ----
    if lyrics_data is None and isinstance(audio, FLAC) and tags:
        # 1) 同步歌词字段
        for field in ["SYNCED LYRICS", "SYNCED_LYRICS", "slyrics", "SLYRICS"]:
            if field in tags:
                parsed = []
                for raw in tags[field]:
                    parsed.extend(_parse_synced_with_continuations(str(raw)))
                if parsed:
                    # 过滤元数据行（作词/作曲/制作人等），避免被误加罗马音或参与译文配对
                    parsed = [
                        (ts, txt) for ts, txt in parsed if not _is_metadata_line(txt)
                    ]
                    parsed.sort(key=lambda x: x[0])
                    lyrics_data = parsed
                    source_name = "flac_synced"
                    break

        # 2) 非同步歌词字段（lyrics / LYRICS 等），双段式解析。
        #    若同步字段只有日文，非同步字段里还有中文译文，则按时间戳合并，
        #    避免补罗马音时丢掉已有翻译。
        if lyrics_data is not None:
            unsynced = None
            for field in ["lyrics", "LYRICS", "UNSYNCED LYRICS", "UNSYNCED_LYRICS"]:
                if field in tags and tags[field]:
                    unsynced = tags[field][0]
                    break
            if unsynced:
                trans_map = _extract_translation_map_from_flac_unsynced(str(unsynced))
                if trans_map:
                    # 原文与译文时间戳可能错位，用容差配对
                    paired = _pair_by_timestamp_tolerance(
                        lyrics_data, list(trans_map.items())
                    )
                    merged = []
                    for ts, text in lyrics_data:
                        if ts in paired:
                            merged.append((ts, f"{text}\n{paired[ts]}"))
                        else:
                            merged.append((ts, text))
                    lyrics_data = merged
                    source_name = "flac_synced+trans"
        if lyrics_data is None:
            for field in ["lyrics", "LYRICS", "UNSYNCED LYRICS", "UNSYNCED_LYRICS"]:
                if field in tags and tags[field]:
                    raw = tags[field][0]
                    parsed = _parse_flac_unsynced_lyrics(raw)
                    if parsed:
                        lyrics_data = parsed
                        source_name = "flac_unsynced"
                        break

    # ---- 同名外部歌词文件 ----
    if lyrics_data is None:
        audio_dir = os.path.dirname(audio_path)
        audio_name = os.path.splitext(filename)[0]
        for ext, parser in (
            (".lrc", parse_lrc_file),
            (".srt", parse_srt_file),
            (".txt", parse_txt_file),
        ):
            cand = os.path.join(audio_dir, audio_name + ext)
            if not os.path.exists(cand):
                continue
            try:
                if ext == ".txt":
                    lyrics_data = parser(cand, audio_path)
                else:
                    lyrics_data = parser(cand)
            except Exception as e:
                logger.warning(f"解析外部歌词失败 {cand}: {e}")
                lyrics_data = None
            if lyrics_data:
                source_name = f"external_{ext[1:]}"
                break

    if not lyrics_data:
        return None

    if not is_japanese_lyrics(lyrics_data, filename=filename):
        logger.info(f"未判定为日语歌词，跳过罗马音: {audio_path}")
        return None

    lyrics_data = add_romaji_to_lyrics_data(lyrics_data, filename=filename)

    segments = []
    for ts, text in lyrics_data:
        parts = (text or "").split("\n", 2)
        orig = parts[0].strip() if len(parts) >= 1 else ""
        romaji = parts[1].strip() if len(parts) >= 2 else ""
        trans = parts[2].strip() if len(parts) >= 3 else ""
        # 第二行含汉字 → 是译文（英文/罗马字原文 + 中文译文），而非罗马音。
        # 例："Are you still here?\n你还留于此地吗"。把它归位到 translated_text。
        if romaji and _KANJI_RE.search(romaji):
            trans = romaji if not trans else trans
            romaji = ""
        segments.append(
            {
                "start": ts / 1000.0,
                "end": ts / 1000.0 + 3.0,
                "original_text": orig,
                "romaji_text": romaji,
                "translated_text": trans,
            }
        )

    return {
        "segments": segments,
        "language": "ja",
        "is_bilingual": True,
        "is_trilingual": False,
        "is_romaji_only": True,
        "source": f"{source_name}_romaji_only",
    }


# ============================================================================
# 主处理入口
# ============================================================================


def process_audio_file(
    audio_path,
    whisper_model_size="large-v3",
    device=None,
    local_model_dir=None,
    vad_model_path=None,
    translation_mode="line_by_line",
    llm_api_config=None,
    force_reprocess=False,
    manual_language=None,
    manual_is_instrumental=None,
    romaji_only=False,
):
    """处理单个音频文件：先尝试现有歌词，否则检测语言 → 转录翻译。
    force_reprocess=True 时跳过已有歌词，强制走 Whisper 识别+翻译流程。
    manual_language: 手动指定语言 ("zh"/"ja"/"ko"/"en")，跳过自动检测。
    manual_is_instrumental: True=强制纯音乐, False=强制有歌词, None=自动。
    romaji_only: True 时仅对已有歌词补罗马音，不转录、不翻译。"""
    if device is None:
        device = get_device()

    if romaji_only:
        existing = process_existing_lyrics_romaji_only(audio_path)
        if existing:
            return existing
        logger.info(f"romaji_only 模式：无可用歌词或非日语，跳过: {audio_path}")
        return {"is_romaji_only_skip": True, "reason": "no_lyrics_or_not_japanese"}

    if not force_reprocess:
        existing = safe_check_and_process_existing_lyrics(
            audio_path,
            local_model_dir,
            translation_mode,
            llm_api_config,
            whisper_model_size=whisper_model_size,
        )
        if existing:
            return existing
    else:
        logger.info("force_reprocess=True，跳过已有歌词检查，强制重新识别")

    # ---- 手动纯音乐标记 ----
    if manual_is_instrumental is True:
        logger.info("手动标记为纯音乐，跳过语言检测和转录")
        audio_output_dir = os.path.join(
            os.path.dirname(audio_path), "audio_with_lyrics"
        )
        os.makedirs(audio_output_dir, exist_ok=True)
        base_name = os.path.basename(audio_path)
        name, ext = os.path.splitext(base_name)
        output_path = os.path.join(audio_output_dir, f"{name}{ext}")
        shutil.copy2(audio_path, output_path)
        embed_instrumental_tags(output_path)
        logger.info(f"纯音乐文件已复制并添加标签: {output_path}")
        return {
            "original_text": "",
            "translated_text": "",
            "segments": [],
            "language": "nn",
            "is_bilingual": False,
            "source": "instrumental",
        }

    # ---- 手动指定语言：跳过语言检测 ----
    vocal_for_detect = None
    if manual_language:
        logger.info(f"手动指定语言: {manual_language}，跳过自动检测")
        detected_lang = manual_language
    else:
        # ---- Demucs 人声分离后再检测语言（更精准） ----
        if DEMUCS_CONFIG.get("enabled", True):
            vocal_for_detect = separate_vocals_with_demucs(audio_path)

        try:
            detected_lang = detect_language(
                audio_path,
                whisper_model_size,
                device,
                vad_model_path,
                vocal_audio_path=vocal_for_detect,
                manual_language=None,
            )
        finally:
            # 不在此处删除 vocal_for_detect —— 转录步骤会复用
            pass

    if detected_lang == "nn":
        logger.info("检测到纯音乐文件，跳过所有处理步骤")
        # 清理 Demucs 临时人声文件
        if vocal_for_detect and os.path.exists(vocal_for_detect):
            vocal_temp_dir = os.path.dirname(vocal_for_detect)
            if vocal_temp_dir.startswith(tempfile.gettempdir()):
                shutil.rmtree(vocal_temp_dir, ignore_errors=True)
        audio_output_dir = os.path.join(
            os.path.dirname(audio_path), "audio_with_lyrics"
        )
        os.makedirs(audio_output_dir, exist_ok=True)
        base_name = os.path.basename(audio_path)
        name, ext = os.path.splitext(base_name)
        output_path = os.path.join(audio_output_dir, f"{name}{ext}")
        shutil.copy2(audio_path, output_path)
        embed_instrumental_tags(output_path)
        logger.info(f"纯音乐文件已复制并添加标签: {output_path}")
        return {
            "original_text": "",
            "translated_text": "",
            "segments": [],
            "language": "nn",
            "is_bilingual": False,
            "source": "instrumental",
        }

    logger.info("没有检测到有效歌词，使用 Whisper 进行转录...")
    return transcribe_and_translate_with_lang(
        audio_path,
        whisper_model_size,
        device,
        local_model_dir,
        vad_model_path,
        translation_mode,
        llm_api_config,
        detected_lang,
        vocal_audio_path=vocal_for_detect,
    )


def transcribe_and_translate_with_lang(
    audio_path,
    whisper_model_size="large-v3",
    device=None,
    local_model_dir=None,
    vad_model_path=None,
    translation_mode="line_by_line",
    llm_api_config=None,
    detected_lang=None,
    vocal_audio_path=None,
):
    """转录并翻译（复用语言检测结果），集成 Demucs 两步走与 VAD 智能分段。
    vocal_audio_path: 语言检测阶段已分离的人声文件路径，传入后可复用免重复分离。"""
    if device is None:
        device = get_device()
    start_time = time.time()

    try:
        logger.info(f"开始处理音频，使用设备: {device}")
        if detected_lang:
            logger.info(f"使用已检测的语言: {detected_lang}")
        else:
            detected_lang = detect_language_multi_gpu(
                audio_path, whisper_model_size, device, vad_model_path
            )

        if detected_lang == "nn":
            logger.info("检测到纯音乐文件，跳过转录和翻译")
            return {
                "original_text": "",
                "translated_text": "",
                "segments": [],
                "language": "nn",
                "is_bilingual": False,
                "source": "instrumental",
                "duration": time.time() - start_time,
            }

        # ---- Demucs 人声分离 ----
        vocal_audio = audio_path
        if vocal_audio_path and os.path.exists(vocal_audio_path):
            vocal_audio = vocal_audio_path
            logger.info("复用语言检测阶段分离的 Demucs 人声")
        elif DEMUCS_CONFIG.get("enabled", True):
            vocal_audio = separate_vocals_with_demucs(audio_path) or audio_path
        else:
            logger.info("Demucs 未启用，直接使用原始音频识别")

        # 人声归一化（解决 Demucs 输出偏弱导致 Whisper VAD 漏检）
        if vocal_audio != audio_path:
            try:
                wav, sr = torchaudio.load(vocal_audio)
                peak = wav.abs().max().item()
                if 0 < peak < 0.1:
                    gain = 0.9 / peak
                    torchaudio.save(vocal_audio, wav * gain, sr)
                    logger.info(
                        f"人声归一化: 峰值 {peak:.4f} → 0.9（增益 {gain:.1f}x）"
                    )
                else:
                    logger.info(f"人声电平正常（峰值 {peak:.3f}），跳过归一化")
            except Exception as e:
                logger.debug(f"人声归一化跳过: {e}")

        # ---- Whisper 转录 ----
        logger.info("第二步：Whisper 歌词识别")

        # 综合判别是否为日语（歌词文字 / whisper 语言 / 歌手 / 歌名等）
        from mutagen import File as _FileForMeta

        _filename = os.path.basename(audio_path)
        _artist = None
        try:
            _m = _FileForMeta(audio_path)
            if _m is not None and getattr(_m, "tags", None):
                _raw = _m.tags.get("artist") or _m.tags.get("TPE1")
                if _raw is not None:
                    # ID3 frame -> .text; FLAC -> list of str
                    if hasattr(_raw, "text"):
                        _raw = _raw.text
                    if isinstance(_raw, (list, tuple)):
                        _raw = _raw[0] if _raw else None
                    _artist = str(_raw) if _raw else None
        except Exception:
            _artist = None

        _is_jp = is_japanese_lyrics(
            lyrics_data=None,
            detected_lang=detected_lang,
            filename=_filename,
            artist=_artist,
        )

        _whisper_cfg = WHISPER_API_CONFIG
        _use_groq = bool(_whisper_cfg.get("enabled", False))
        _compare_q = bool(_whisper_cfg.get("compare_quality", False))

        transcription = None
        _qinfo = None
        if _use_groq:
            # Groq 启用：双线程并行（本地 GPU + Groq API），至多两线程。
            # 覆盖所有语言（不再限定日语），融合纠错由 LLM 处理。
            logger.info("Groq Whisper 启用：启动双线程转录（本地+API）")
            transcription, _qinfo = transcribe_dual_thread(
                vocal_audio,
                whisper_model_size,
                device,
                vad_model_path,
                detected_lang,
                whisper_api_config=_whisper_cfg,
                compare_quality=_compare_q,
                dump_audio_path=audio_path,
                llm_api_config=llm_api_config,
                filename=_filename,
                artist=_artist,
            )
            if _qinfo:
                logger.info(
                    "双线程转录质量对比: "
                    f"winner={_qinfo.get('winner')}, "
                    f"local_chars={_qinfo.get('local_chars')}, "
                    f"groq_chars={_qinfo.get('groq_chars')}, "
                    f"local_quality={_qinfo.get('local_quality')}, "
                    f"groq_quality={_qinfo.get('groq_quality')}, "
                    f"groq_error={_qinfo.get('groq_error')}"
                )
        else:
            logger.info(f"VAD 智能分段转录（本地 Whisper）: {vocal_audio}")
            transcription = transcribe_local_vad_guided(
                vocal_audio,
                whisper_model_size,
                device,
                vad_model_path,
                detected_lang,
            )

        # 清理 Demucs 临时文件
        if (
            vocal_audio != audio_path
            and DEMUCS_CONFIG.get("cleanup_temp", True)
            and os.path.exists(vocal_audio)
        ):
            vocal_dir = os.path.dirname(vocal_audio)
            if vocal_dir.startswith(tempfile.gettempdir()):
                shutil.rmtree(vocal_dir, ignore_errors=True)

        # ---- 翻译 ----
        if detected_lang != "zh":
            raw_segments = transcription["segments"]
            if translation_mode == "llm" and llm_api_config:
                lyrics_data = [
                    (int(seg["start"] * 1000), seg["text"]) for seg in raw_segments
                ]
                result = translate_with_llm_api(
                    lyrics_data, llm_api_config, audio_path, local_model_dir
                )
            else:
                result = translate_with_local_model_multi_gpu(
                    transcription, detected_lang, local_model_dir, device
                )

            # 日语三语增强：在日文原文与中文译文之间插入罗马音
            if _is_jp and result and PROCESSING_CONFIG.get("enable_trilingual", True):
                result = _apply_romaji_to_segments(
                    result, detected_lang, _filename, _artist
                )
            return result
        else:
            segments = [
                {
                    "start": seg["start"],
                    "end": seg["end"],
                    "original_text": seg["text"],
                    "translated_text": seg["text"],
                }
                for seg in transcription["segments"]
            ]
            return {
                "original_text": transcription["text"],
                "translated_text": transcription["text"],
                "segments": segments,
                "language": detected_lang,
                "duration": time.time() - start_time,
            }
    except Exception as e:
        logger.error(f"处理出错: {e}")
        logger.error(traceback.format_exc())
        return None
    finally:
        cleanup_gpu()
        _release_vad_pipeline()


def transcribe_and_translate(
    audio_path,
    whisper_model_size="large-v3",
    device=None,
    local_model_dir=None,
    vad_model_path=None,
    translation_mode="line_by_line",
    llm_api_config=None,
):
    """转录并翻译（整段一次转录版本，不经过 Demucs / VAD 分段）。"""
    if device is None:
        device = get_device()
    start_time = time.time()
    try:
        logger.info(f"开始处理音频，使用设备: {device}")
        detected_lang = detect_language_multi_gpu(
            audio_path, whisper_model_size, device, vad_model_path
        )
        if detected_lang == "nn":
            return {
                "original_text": "",
                "translated_text": "",
                "segments": [],
                "language": "nn",
                "is_bilingual": False,
                "source": "instrumental",
                "duration": time.time() - start_time,
            }

        whisper_model = load_whisper_model(whisper_model_size, device)
        whisper_options = {
            "language": detected_lang,
            "task": "transcribe",
            "fp16": True,
            "verbose": False,
            "temperature": [0.0, 0.2, 0.4, 0.6, 0.8],
            "best_of": 5,
            "beam_size": 5,
            "patience": 1.0,
            "condition_on_previous_text": False,
            "compression_ratio_threshold": 5.0,
            "logprob_threshold": None,
            "no_speech_threshold": 0.2,
            "suppress_tokens": "",
            "initial_prompt": "歌詞",
        }
        logger.info(f"转录音频: {audio_path}")
        transcription = whisper_model.transcribe(audio_path, **whisper_options)
        del whisper_model
        cleanup_gpu()

        if detected_lang != "zh":
            if translation_mode == "llm" and llm_api_config:
                lyrics_data = [
                    (int(seg["start"] * 1000), seg["text"])
                    for seg in transcription["segments"]
                ]
                return translate_with_llm_api(
                    lyrics_data, llm_api_config, audio_path, local_model_dir
                )
            return translate_with_local_model_multi_gpu(
                transcription, detected_lang, local_model_dir, device
            )
        else:
            segments = [
                {
                    "start": seg["start"],
                    "end": seg["end"],
                    "original_text": seg["text"],
                    "translated_text": seg["text"],
                }
                for seg in transcription["segments"]
            ]
            return {
                "original_text": transcription["text"],
                "translated_text": transcription["text"],
                "segments": segments,
                "language": detected_lang,
                "duration": time.time() - start_time,
            }
    except Exception as e:
        logger.error(f"处理出错: {e}")
        logger.error(traceback.format_exc())
        return None
    finally:
        cleanup_gpu()


# ============================================================================
# LRC 生成 / 保存
# ============================================================================


def format_time(seconds):
    """秒 → LRC 时间戳 (分:秒.百分秒)。"""
    minutes = int(seconds // 60)
    seconds = seconds % 60
    return f"{minutes:02d}:{seconds:06.3f}".replace(".", ":")


def create_lrc_content(segments, bilingual=False, original_lang="ja"):
    """根据 segments 生成 LRC 内容（双语时原文+译文，三语时原文+罗马音+译文）。"""
    lrc_lines = []
    for segment in segments:
        start_time = format_time(segment["start"])
        if bilingual and "original_text" in segment:
            if segment.get("romaji_text"):
                trilingual_text = (
                    f"{segment['original_text']}\n"
                    f"{segment['romaji_text']}\n"
                    f"{segment['translated_text']}"
                )
                lrc_lines.append(f"[{start_time}]{trilingual_text}")
            else:
                bilingual_text = (
                    f"{segment['original_text']}\n{segment['translated_text']}"
                )
                lrc_lines.append(f"[{start_time}]{bilingual_text}")
        else:
            lrc_lines.append(f"[{start_time}]{segment['translated_text']}")
    return "\n".join(lrc_lines)


def save_lrc_file(audio_path, segments, bilingual=False, original_lang="ja"):
    """保存 LRC 文件到音频目录下的 lrc_output 文件夹。"""
    try:
        base_name = os.path.basename(audio_path)
        name, _ = os.path.splitext(base_name)
        lrc_output_dir = os.path.join(os.path.dirname(audio_path), "lrc_output")
        os.makedirs(lrc_output_dir, exist_ok=True)
        lrc_output_path = os.path.join(lrc_output_dir, f"{name}.lrc")
        lrc_content = create_lrc_content(segments, bilingual, original_lang)
        fd, temp_lrc = tempfile.mkstemp(
            prefix=f".{name}.", suffix=".lrc", dir=lrc_output_dir
        )
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as f:
                f.write(lrc_content)
                f.flush()
                os.fsync(f.fileno())
            os.replace(temp_lrc, lrc_output_path)
        except Exception:
            if os.path.exists(temp_lrc):
                os.remove(temp_lrc)
            raise
        logger.info(f"LRC 文件已保存至（原子替换）: {lrc_output_path}")
        return lrc_output_path
    except Exception as e:
        logger.error(f"保存 LRC 文件时出错: {e}")
        logger.error(traceback.format_exc())
        return None


# ============================================================================
# 歌词标签检查 / 调试输出
# ============================================================================


def check_embedded_lyrics(audio_path):
    """检查音频文件是否已嵌入歌词，返回 (是否有歌词, 类型, 详细信息)。"""
    audio = File(audio_path)
    if audio is None:
        return False, "无法识别的音频文件", {}

    lyrics_info = {}
    if audio.tags and isinstance(audio.tags, ID3):
        sylt_frames = audio.tags.getall("SYLT")
        if sylt_frames:
            lyrics_info["SYLT"] = {
                "type": "SYLT (同步歌词)",
                "count": len(sylt_frames),
                "content": sylt_frames[0].text if sylt_frames[0].text else None,
                "description": getattr(sylt_frames[0], "desc", "N/A"),
                "language": getattr(sylt_frames[0], "lang", "N/A"),
            }
        uslt_frames = audio.tags.getall("USLT")
        if uslt_frames:
            lyrics_info["USLT"] = {
                "type": "USLT (非同步文本歌词)",
                "count": len(uslt_frames),
                "content": (
                    uslt_frames[0].text if hasattr(uslt_frames[0], "text") else None
                ),
                "description": getattr(uslt_frames[0], "desc", "N/A"),
                "language": getattr(uslt_frames[0], "lang", "N/A"),
            }
        for frame in audio.tags.getall("TXXX"):
            if hasattr(frame, "desc") and "lyric" in frame.desc.lower():
                key = f"TXXX:{frame.desc}"
                lyrics_info[key] = {
                    "type": f"TXXX (自定义歌词标签: {frame.desc})",
                    "count": 1,
                    "content": getattr(frame, "text", None),
                    "description": frame.desc,
                    "language": "N/A",
                }
    elif isinstance(audio, FLAC) and audio.tags:
        lyric_fields = [
            "LYRICS",
            "lyrics",
            "LYRIC",
            "lyric",
            "SYNCED LYRICS",
            "SYNCED_LYRICS",
            "slyrics",
            "SLYRICS",
        ]
        for field in lyric_fields:
            if field in audio.tags:
                lyrics_info[field] = {
                    "type": f"{field} (Vorbis注释)",
                    "count": len(audio.tags[field]),
                    "content": (
                        "\n".join(audio.tags[field]) if audio.tags[field] else None
                    ),
                    "description": field,
                    "language": "N/A",
                }

    has = len(lyrics_info) > 0
    if has:
        if len(lyrics_info) > 1:
            lyric_type = "多种歌词标签"
        else:
            lyric_type = next(iter(lyrics_info.values()))["type"]
    else:
        lyric_type = "无歌词"
    return has, lyric_type, lyrics_info


def print_sylt_details(sylt_data):
    """打印 SYLT 详细内容（前 10 行）。"""
    if not sylt_data:
        print("无SYLT数据")
        return
    print(f"共 {len(sylt_data)} 行同步歌词:")
    for i, (text, timestamp) in enumerate(sylt_data[:10]):
        minutes = timestamp // 60000
        seconds = (timestamp % 60000) // 1000
        milliseconds = timestamp % 1000
        display_text = repr(text) if "\n" in text else text
        print(f"  [{minutes:02d}:{seconds:02d}.{milliseconds:03d}] {display_text}")
    if len(sylt_data) > 10:
        print(f"  ... 还有 {len(sylt_data) - 10} 行")


def print_lyrics_details(lyrics_info):
    """打印所有歌词标签的详细信息。"""
    if not lyrics_info:
        print("未找到任何歌词标签")
        return
    print(f"找到 {len(lyrics_info)} 种歌词标签:")
    print("=" * 50)
    for tag_key, info in lyrics_info.items():
        print(f"标签类型: {info['type']}")
        print(f"  标签数量: {info['count']}")
        print(f"  描述: {info['description']}")
        print(f"  语言: {info['language']}")
        if info["content"]:
            if tag_key == "SYLT":
                print("  内容预览:")
                print_sylt_details(info["content"])
            else:
                content = info["content"]
                if isinstance(content, list):
                    content = "\n".join(content)
                lines = content.split("\n") if content else []
                print(f"  内容行数: {len(lines)}")
                print("  内容预览 (前5行):")
                for i, line in enumerate(lines[:5]):
                    if line.startswith("[") and "]" in line:
                        print(f"    {line}")
                    else:
                        if len(line) > 50:
                            print(f"    {line[:50]}...")
                        else:
                            print(f"    {line}")
                if len(lines) > 5:
                    print(f"    ... 还有 {len(lines) - 5} 行")
        else:
            print("  内容: 无")
        print("-" * 30)


def parse_lrc(lrc_path):
    """解析 LRC 文件，返回 (时间戳ms, 歌词) 列表。"""
    pattern1 = _TIMESTAMP_PATTERN_DOT
    pattern2 = _TIMESTAMP_PATTERN_COLON
    lyrics = []
    with open(lrc_path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            m1 = pattern1.match(line)
            m2 = pattern2.match(line)
            if m1:
                mins, secs, ms, text = m1.groups()
                ms_value = int(ms)
                if len(ms) == 2:
                    ms_value *= 10
                ts = (int(mins) * 60 + int(secs)) * 1000 + ms_value
                if (
                    text.strip()
                    and not text.strip().startswith("作詞")
                    and len(text.strip()) > 1
                ):
                    lyrics.append((ts, text.strip()))
            elif m2:
                mins, secs, ms, text = m2.groups()
                ts = (int(mins) * 60 + int(secs)) * 1000 + int(ms)
                if (
                    text.strip()
                    and not text.strip().startswith("作詞")
                    and len(text.strip()) > 1
                ):
                    lyrics.append((ts, text.strip()))
    sorted_lyrics = sorted(lyrics, key=lambda x: x[0])
    print(f"解析详情：共读取 {len(sorted_lyrics)} 行有效歌词")
    return sorted_lyrics


# ============================================================================
# 歌词嵌入 (MP3 / FLAC)
# ============================================================================


def embed_sylt_and_uslt(
    audio_path, lrc_path, output_dir, is_bilingual=False, segments=None
):
    """将歌词以 SYLT + USLT 形式嵌入音频，输出到 output_dir。"""
    if not os.path.exists(audio_path):
        raise FileNotFoundError(f"音频文件不存在: {audio_path}")
    if not os.path.exists(lrc_path):
        raise FileNotFoundError(f"歌词文件不存在: {lrc_path}")
    os.makedirs(output_dir, exist_ok=True)

    base_name = os.path.basename(audio_path)
    name, ext = os.path.splitext(base_name)
    output_path = os.path.join(output_dir, f"{name}{ext}")
    fd, temp_output = tempfile.mkstemp(prefix=f".{name}.", suffix=ext, dir=output_dir)
    os.close(fd)
    shutil.copy2(audio_path, temp_output)

    try:
        return _finalize_embedded_output(
            temp_output,
            output_path,
            lrc_path,
            is_bilingual,
            segments,
        )
    except Exception:
        if os.path.exists(temp_output):
            os.remove(temp_output)
        raise


def _finalize_embedded_output(
    temp_output, output_path, lrc_path, is_bilingual, segments
):
    """在临时文件上完成嵌入，再原子替换到目标路径。"""
    if is_bilingual and segments:
        logger.info("使用双语 segments 数据")
        lyrics_data = []
        for segment in segments:
            ts = int(segment["start"] * 1000)
            if "original_text" in segment and "translated_text" in segment:
                if segment.get("romaji_text"):
                    lyrics_data.append(
                        (
                            ts,
                            f"{segment['original_text']}\n"
                            f"{segment['romaji_text']}\n"
                            f"{segment['translated_text']}",
                        )
                    )
                else:
                    lyrics_data.append(
                        (
                            ts,
                            f"{segment['original_text']}\n{segment['translated_text']}",
                        )
                    )
            else:
                lyrics_data.append((ts, segment["translated_text"]))
    else:
        lyrics_data = parse_lrc(lrc_path)
        logger.info(f"成功解析歌词，共 {len(lyrics_data)} 行")
        if len(lyrics_data) == 0:
            logger.warning("未解析到任何歌词，检查 LRC 文件格式是否正确")
            os.replace(temp_output, output_path)
            return output_path

    time_groups = {}
    for ts, text in lyrics_data:
        time_groups.setdefault(ts, []).append(text)
    duplicates = {k: v for k, v in time_groups.items() if len(v) > 1}
    logger.info(
        f"歌词信息: 总行数 {len(lyrics_data)}, 时间点 {len(time_groups)}, 重复时间点 {len(duplicates)}"
    )

    if temp_output.lower().endswith(".mp3"):
        embed_sylt_and_uslt_mp3(temp_output, lyrics_data, is_bilingual)
    elif temp_output.lower().endswith(".flac"):
        embed_sylt_and_uslt_flac(temp_output, lyrics_data, is_bilingual)
    else:
        raise ValueError("不支持的文件格式，仅支持MP3/FLAC")

    os.replace(temp_output, output_path)
    logger.info(f"歌词嵌入完成（原子替换）: {output_path}")
    return output_path


def embed_sylt_and_uslt_mp3(mp3_path, lyrics_data, is_bilingual=False):
    """同时嵌入 SYLT 和 USLT 到 MP3（含自动修复文件头）。"""
    from mutagen.id3._util import ID3NoHeaderError

    repair_attempted = False
    while True:
        try:
            audio = ID3(mp3_path)
            break
        except ID3NoHeaderError:
            if not repair_attempted:
                logger.info(f"检测到 MP3 文件头错误，尝试修复: {mp3_path}")
                ok, _, err = repair_mp3_file(mp3_path)
                if ok:
                    repair_attempted = True
                    continue
                logger.error(f"修复失败: {err}")
                raise
            logger.error("已尝试修复但问题仍然存在，放弃处理")
            raise
        except Exception as e:
            logger.error(f"读取 MP3 文件时发生未知错误: {e}")
            raise

    # 按时间戳分组合并同一时刻的多行
    timestamp_groups = {}
    for ts, text in lyrics_data:
        if text.strip():
            timestamp_groups.setdefault(ts, []).append(text.strip())

    sylt_data = []
    for ts in sorted(timestamp_groups.keys()):
        combined = "\n".join(timestamp_groups[ts])
        sylt_data.append((combined, ts))

    # 修正非严格递增的时间戳
    for i in range(1, len(sylt_data)):
        if sylt_data[i][1] <= sylt_data[i - 1][1]:
            sylt_data[i] = (sylt_data[i][0], sylt_data[i - 1][1] + 100)

    sylt = SYLT(
        encoding=Encoding.UTF8,
        format=2,
        type=1,
        desc="Synced Lyrics",
        lang="eng",
        text=sylt_data,
    )

    full_lyrics = []
    for ts, text in sorted(lyrics_data, key=lambda x: x[0]):
        full_lyrics.append(f"{_format_timestamp(ts)} {text}")
    uslt = USLT(
        encoding=Encoding.UTF8,
        lang="eng",
        desc="Unsynchronized Lyrics",
        text="\n".join(full_lyrics),
    )

    audio.delall("SYLT")
    audio.delall("USLT")
    audio.add(sylt)
    audio.add(uslt)
    audio.save(v2_version=3)
    logger.info("MP3 歌词嵌入成功（同时嵌入 SYLT 和 USLT）")


def embed_sylt_and_uslt_flac(flac_path, lyrics_data, is_bilingual=False):
    """同时嵌入同步和非同步歌词到 FLAC。"""
    audio = FLAC(flac_path)

    timestamp_groups = {}
    for ts, text in lyrics_data:
        if text.strip():
            timestamp_groups.setdefault(ts, []).append(text.strip())

    processed_lyrics = {
        ts: "\n".join(timestamp_groups[ts]) for ts in sorted(timestamp_groups.keys())
    }

    synced_lyrics = []
    for ts in sorted(processed_lyrics.keys()):
        text = processed_lyrics[ts]
        if text.strip():
            synced_lyrics.append(f"{_format_timestamp(ts)}{text}")

    full_lyrics = []
    for ts, text in sorted(lyrics_data, key=lambda x: x[0]):
        full_lyrics.append(f"{_format_timestamp(ts)} {text}")
    unsynced_lyrics = "\n".join(full_lyrics)

    if synced_lyrics:
        audio["SYNCED_LYRICS"] = "\n".join(synced_lyrics)
        logger.info(f"已添加同步歌词到 FLAC ({len(synced_lyrics)} 行)")
    if unsynced_lyrics:
        audio["LYRICS"] = unsynced_lyrics
        logger.info("已添加非同步歌词到 FLAC")

    logger.info("添加章节导航...")
    add_flac_chapters(audio, list(processed_lyrics.items()))
    audio.save()
    logger.info("FLAC 歌词嵌入成功（同时嵌入同步和非同步歌词）")


def add_flac_chapters(flac_audio, lyrics):
    """为 FLAC 添加章节导航。"""
    chapters = []
    sorted_lyrics = sorted(lyrics, key=lambda x: x[0])
    for i, (ts, text) in enumerate(sorted_lyrics):
        start_time = ts / 1000.0
        if i < len(sorted_lyrics) - 1:
            end_time = sorted_lyrics[i + 1][0] / 1000.0
        else:
            end_time = start_time + 10.0
        chapters.append({"title": text, "start_time": start_time, "end_time": end_time})
    if chapters:
        flac_audio["CHAPTERS"] = json.dumps(chapters, ensure_ascii=False)
        logger.info(f"已添加 {len(chapters)} 个 FLAC 章节")
    else:
        logger.info("未添加章节，因为没有找到有效的章节数据")


def add_chapter_navigation(audio, lyrics):
    """为 MP3 添加章节导航 (CTOC)。"""
    unique_lyrics = []
    seen_timestamps = set()
    for ts, text in lyrics:
        if ts not in seen_timestamps:
            unique_lyrics.append((ts, text))
            seen_timestamps.add(ts)

    chapter_ids = []
    for i, (ts, text) in enumerate(unique_lyrics):
        chap_id = f"chp{i}"
        chapter_ids.append(chap_id)
        if i < len(unique_lyrics) - 1:
            end_time = unique_lyrics[i + 1][0]
        else:
            end_time = ts + 10000
        if end_time <= ts:
            end_time = ts + 5000
        try:
            chap = CHAP(element_id=chap_id, start_time=ts, end_time=end_time)
            chap.sub_frames["TIT2"] = TIT2(encoding=Encoding.UTF8, text=text)
            audio.add(chap)
        except Exception as e:
            logger.info(f"创建章节时出错: {e}")
            continue

    if chapter_ids:
        try:
            ctoc = CTOC(
                element_id="toc1",
                flags=CTOCFlags.TOP_LEVEL | CTOCFlags.ORDERED,
                child_element_ids=chapter_ids,
                description="Lyrics Chapters",
            )
            audio.add(ctoc)
            logger.info(f"已添加 {len(chapter_ids)} 个章节")
        except Exception as e:
            logger.info(f"创建章节目录时出错: {e}")
    else:
        logger.info("未添加章节，因为没有找到有效的章节数据")


def save_results(audio_path, result):
    """保存处理结果：纯音乐直接返回输出路径，否则保存 LRC 并嵌入歌词。"""
    try:
        if result.get("language") == "nn" and result.get("source") == "instrumental":
            audio_output_dir = os.path.join(
                os.path.dirname(audio_path), "audio_with_lyrics"
            )
            base_name = os.path.basename(audio_path)
            name, ext = os.path.splitext(base_name)
            output_path = os.path.join(audio_output_dir, f"{name}{ext}")
            logger.info(f"纯音乐文件已存在于: {output_path}")
            return None, output_path

        audio_output_dir = os.path.join(
            os.path.dirname(audio_path), "audio_with_lyrics"
        )
        os.makedirs(audio_output_dir, exist_ok=True)
        is_bilingual = result.get("language", "zh") != "zh" or result.get(
            "is_bilingual", False
        )

        lrc_path = save_lrc_file(
            audio_path,
            result["segments"],
            bilingual=is_bilingual,
            original_lang=result.get("language", "unknown"),
        )
        if not lrc_path:
            logger.error("保存 LRC 文件失败")
            return None, None

        logger.info("使用嵌入歌词方法嵌入歌词...")
        audio_output = embed_sylt_and_uslt(
            audio_path, lrc_path, audio_output_dir, is_bilingual, result["segments"]
        )
        if not audio_output or not os.path.exists(audio_output):
            logger.error("嵌入歌词失败")
            return lrc_path, None

        has_lyrics, lyric_type, _ = check_embedded_lyrics(audio_output)
        if has_lyrics:
            logger.info(f"验证成功: 找到内嵌歌词！类型：{lyric_type}")
        else:
            logger.warning("验证失败: 未找到内嵌歌词")

        return lrc_path, audio_output
    except Exception as e:
        logger.error(f"保存结果时出错: {e}")
        logger.error(traceback.format_exc())
        return None, None


# ============================================================================
# 上下文感知翻译 (整首合并翻译 + 行号标记)
# ============================================================================


def process_lyrics_with_translation_context(
    lyrics_data,
    audio_path,
    local_model_dir=None,
    translation_mode="line_by_line",
    llm_api_config=None,
    detected_lang=None,
    whisper_model_size="large-v3",
):
    """上下文感知翻译：整首歌词合并一次性翻译，再按行号标记拆分回原文行。"""
    if detected_lang is None:
        detected_lang = detect_language(audio_path, whisper_model_size)
    logger.info(f"检测到歌词语言: {detected_lang}")

    if detected_lang == "zh":
        segments = [
            {
                "start": ts / 1000.0,
                "end": ts / 1000.0 + 3.0,
                "original_text": text,
                "translated_text": text,
            }
            for ts, text in lyrics_data
        ]
        return {
            "segments": segments,
            "language": detected_lang,
            "is_bilingual": False,
            "source": "existing_chinese",
        }

    logger.info("正在翻译歌词（上下文模式）...")
    device = get_device()
    tokenizer, model, model_config = _load_translation_model_for_processing(
        local_model_dir, device
    )
    _, tgt_lang = _configure_tokenizer_lang(tokenizer, model_config, detected_lang)
    forced_bos_id = _get_forced_bos_id(tokenizer, tgt_lang, model_config["is_nllb"])

    # 为每行加唯一标记，便于翻译后按行号还原
    original_texts = [text for _, text in lyrics_data]
    marked_lines = [f"[LINE_{i:03d}]{text}" for i, text in enumerate(original_texts)]
    combined_text = "\n".join(marked_lines)

    translated_parts = []
    try:
        encoded = tokenizer(combined_text, return_tensors="pt", padding=True).to(device)
        generated = _generate_translation(
            model,
            encoded,
            forced_bos_id,
            max_length=4096,
            length_penalty=1.0,
            no_repeat_ngram_size=3,
        )
        translated_combined = tokenizer.batch_decode(
            generated, skip_special_tokens=True
        )[0]

        line_pattern = re.compile(r"\[LINE_(\d+)\](.*?)(?=\[LINE_\d+\]|$)", re.DOTALL)
        matches = line_pattern.findall(translated_combined)
        if matches:
            matches.sort(key=lambda x: int(x[0]))
            translated_parts = [m[1].strip() for m in matches]
            if len(translated_parts) != len(original_texts):
                logger.warning(
                    f"标记翻译行数不匹配: {len(translated_parts)} vs {len(original_texts)}"
                )
                translated_parts = []
        else:
            logger.warning("未找到标记，尝试按行拆分...")
            translated_parts = [
                line.strip() for line in translated_combined.split("\n") if line.strip()
            ]
            if len(translated_parts) != len(original_texts):
                translated_parts = smart_split_text(
                    translated_combined, len(original_texts)
                )
    except Exception as e:
        logger.error(f"合并翻译失败: {e}")
        logger.info("回退到逐行翻译模式...")
        translated_parts = []

    segments = []
    for i, (ts, original_text) in enumerate(lyrics_data):
        is_metadata = (
            original_text.strip().startswith(("作词", "作曲", "編曲", "歌手"))
            or len(original_text.strip()) <= 3
        )
        if is_metadata:
            translated_text = original_text
        elif translated_parts and i < len(translated_parts):
            translated_text = translated_parts[i]
        else:
            translated_text = translate_single_line(
                original_text, tokenizer, model, tgt_lang, model_config
            )
        segments.append(
            {
                "start": ts / 1000.0,
                "end": ts / 1000.0 + 3.0,
                "original_text": original_text,
                "translated_text": translated_text,
            }
        )

    _convert_traditional_to_simplified(segments)
    del model
    cleanup_gpu()
    return {
        "segments": segments,
        "language": detected_lang,
        "is_bilingual": True,
        "source": "translated_context",
    }


def translate_single_line(text, tokenizer, model, tgt_lang, model_config):
    """单行翻译（上下文模式的行级回退）。"""
    try:
        device = next(model.parameters()).device
        encoded = tokenizer(text, return_tensors="pt", padding=True).to(device)
        forced_bos_id = _get_forced_bos_id(tokenizer, tgt_lang, model_config["is_nllb"])
        generated = _generate_translation(model, encoded, forced_bos_id, num_beams=3)
        return tokenizer.batch_decode(generated, skip_special_tokens=True)[0]
    except Exception as e:
        logger.warning(f"单行翻译失败: {text}, 错误: {e}")
        return text


def smart_split_text(translated_text, num_parts):
    """智能地将翻译文本拆分为指定数量的部分。"""
    if num_parts <= 1:
        return [translated_text]
    sentences = re.split(r"[。！？.!?]+", translated_text)
    sentences = [s.strip() for s in sentences if s.strip()]
    if len(sentences) >= num_parts:
        per_part = len(sentences) // num_parts
        remainder = len(sentences) % num_parts
        parts = []
        idx = 0
        for i in range(num_parts):
            count = per_part + (1 if i < remainder else 0)
            parts.append("".join(sentences[idx : idx + count]))
            idx += count
        return parts
    total_chars = len(translated_text)
    chars_per_part = total_chars // num_parts
    parts = []
    for i in range(num_parts):
        start = i * chars_per_part
        end = total_chars if i == num_parts - 1 else (i + 1) * chars_per_part
        parts.append(translated_text[start:end].strip())
    return parts


# ============================================================================
# 批量处理入口 (mode 2)
# ============================================================================


def process_files_and_folders(
    input_paths,
    whisper_model_size="large-v3",
    local_model_dir=None,
    translation_mode="line_by_line",
    vad_model_path=None,
    llm_api_config=None,
    cover_config=None,
    force_reprocess=False,
    manual_language=None,
    manual_is_instrumental=None,
    romaji_only=False,
):
    """处理文件/文件夹列表中的音频文件（跳过已处理与输出目录）。
    force_reprocess=True 时跳过已处理检查，强制重新识别+翻译。
    romaji_only=True 时仅补罗马音，不转录/翻译，且不跳过已处理文件。"""
    audio_files = []

    for path in input_paths:
        if os.path.isfile(path):
            if path.lower().endswith(SUPPORTED_AUDIO_EXTENSIONS):
                if (
                    not romaji_only
                    and not force_reprocess
                    and check_output_file_complete(path)
                ):
                    logger.info(f"跳过已处理文件: {path}")
                else:
                    audio_files.append(path)
            else:
                logger.warning(f"跳过非音频文件: {path}")
        elif os.path.isdir(path):
            for root, dirs, files in os.walk(path):
                if "audio_with_lyrics" in dirs:
                    dirs.remove("audio_with_lyrics")
                dirs[:] = [d for d in dirs if "audio_with_lyrics" not in d]
                for file in files:
                    if file.lower().endswith(SUPPORTED_AUDIO_EXTENSIONS):
                        full_path = os.path.join(root, file)
                        if (
                            not romaji_only
                            and not force_reprocess
                            and check_output_file_complete(full_path)
                        ):
                            logger.info(f"跳过已处理文件: {full_path}")
                        else:
                            audio_files.append(full_path)
        else:
            logger.warning(f"路径不存在: {path}")

    if not audio_files:
        logger.error("未找到任何需要处理的音频文件")
        return

    logger.info(f"总共找到 {len(audio_files)} 个需要处理的音频文件")
    if not romaji_only:
        logger.info("检查并处理 M4A 文件转换...")
        audio_files = process_m4a_files(audio_files)
        logger.info(f"M4A 处理后，剩余 {len(audio_files)} 个音频文件")

    # context 模式：临时替换逐行翻译为上下文翻译
    original_process_func = None
    if translation_mode == "context":
        original_process_func = globals()["process_lyrics_with_translation"]
        globals()[
            "process_lyrics_with_translation"
        ] = process_lyrics_with_translation_context

    results = []
    try:
        for i, audio_file in enumerate(audio_files, 1):
            logger.info(f"开始处理第 {i}/{len(audio_files)} 个文件: {audio_file}")
            try:
                result = process_audio_file(
                    audio_file,
                    whisper_model_size=whisper_model_size,
                    local_model_dir=local_model_dir,
                    vad_model_path=vad_model_path,
                    translation_mode=translation_mode,
                    llm_api_config=llm_api_config,
                    force_reprocess=force_reprocess,
                    manual_language=manual_language,
                    manual_is_instrumental=manual_is_instrumental,
                    romaji_only=romaji_only,
                )
                if result:
                    if result.get("is_romaji_only_skip"):
                        logger.info(f"跳过（无歌词或非日语）: {audio_file}")
                        results.append(
                            {
                                "file": audio_file,
                                "lrc_path": None,
                                "audio_path": None,
                                "success": True,
                                "skipped": True,
                            }
                        )
                        continue
                    lrc_path, audio_path = save_results(audio_file, result)
                    if (
                        audio_path
                        and cover_config
                        and cover_config.get("enabled", True)
                    ):
                        cover_image_path = find_cover_image(audio_file, cover_config)
                        if cover_image_path:
                            set_audio_cover(audio_path, cover_image_path, cover_config)
                        else:
                            logger.info("未找到封面图片，跳过封面设置")
                    results.append(
                        {
                            "file": audio_file,
                            "lrc_path": lrc_path,
                            "audio_path": audio_path,
                            "success": True,
                        }
                    )
                    logger.info(f"文件处理完成: {audio_file}")
                else:
                    logger.error(f"文件处理失败: {audio_file}")
                    results.append(
                        {
                            "file": audio_file,
                            "lrc_path": None,
                            "audio_path": None,
                            "success": False,
                        }
                    )
            except Exception as e:
                logger.error(f"处理文件 {audio_file} 时出错: {e}")
                logger.error(traceback.format_exc())
                results.append(
                    {
                        "file": audio_file,
                        "lrc_path": None,
                        "audio_path": None,
                        "success": False,
                    }
                )
    finally:
        if translation_mode == "context" and original_process_func:
            globals()["process_lyrics_with_translation"] = original_process_func

    successful = sum(1 for r in results if r["success"])
    failed = len(results) - successful
    logger.info("=" * 60)
    logger.info("处理完成总结:")
    logger.info(f"  总文件数: {len(results)}")
    logger.info(f"  成功处理: {successful}")
    logger.info(f"  处理失败: {failed}")
    logger.info("=" * 60)
    if failed > 0:
        logger.info("失败的文件:")
        for result in results:
            if not result["success"]:
                logger.info(f"  - {result['file']}")
    return results


# ============================================================================
# VAD 人声提取
# ============================================================================


def extract_vocal_with_webrtcvad(audio_path, output_path=None):
    """使用 webrtcvad 提取人声（纯 CPU 本地回退方案）。"""
    try:
        logger.info("正在使用 webrtcvad 提取人声...")
        waveform, sample_rate = torchaudio.load(audio_path)
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)
        if sample_rate != 16000:
            waveform = torchaudio.transforms.Resample(
                orig_freq=sample_rate, new_freq=16000
            )(waveform)
            sample_rate = 16000
        audio_data = (waveform.numpy() * 32767).astype(np.int16)

        vad = webrtcvad.Vad()
        vad.set_mode(3)
        frame_duration = 30
        frame_size = int(sample_rate * frame_duration / 1000)

        vocal_audio = np.zeros_like(audio_data)
        for i in range(0, len(audio_data[0]), frame_size):
            frame = audio_data[0, i : i + frame_size]
            if len(frame) < frame_size:
                continue
            if vad.is_speech(frame.tobytes(), sample_rate):
                vocal_audio[0, i : i + frame_size] = frame

        if output_path:
            vocal_audio_float = vocal_audio.astype(np.float32) / 32767.0
            torchaudio.save(
                output_path, torch.from_numpy(vocal_audio_float), sample_rate
            )
            logger.info(f"人声提取完成，已保存至: {output_path}")
            return output_path
        return vocal_audio.astype(np.float32) / 32767.0
    except Exception as e:
        logger.warning(f"webrtcvad 处理失败: {e}，将使用原始音频")
        return audio_path


def extract_vocal_with_vad(audio_path, output_path=None, vad_model_path=None):
    """VAD 提取人声：优先 pyannote，失败回退 webrtcvad。"""
    try:
        logger.info("正在加载 VAD 模型...")
        os.environ["HF_ENDPOINT"] = VAD_MODEL_CONFIG["hf_mirror"]
        model_dir = vad_model_path or VAD_MODEL_CONFIG["local_path"]
        model_name = VAD_MODEL_CONFIG["model_name"]
        vad_pipeline = None

        local_bin = os.path.join(model_dir, "pytorch_model.bin")
        if os.path.isfile(local_bin):
            try:
                from pyannote.audio import Model

                vad_model = Model.from_pretrained(local_bin, strict=False)
                vad_pipeline = VoiceActivityDetection(segmentation=vad_model)
                vad_pipeline.instantiate(
                    {
                        "onset": 0.5,
                        "offset": 0.5,
                        "min_duration_on": 0.0,
                        "min_duration_off": 0.0,
                    }
                )
                logger.info("本地 VAD 模型加载成功")
            except Exception as local_e:
                logger.warning(f"本地 VAD 加载失败: {local_e}")

        if vad_pipeline is None:
            try:
                from pyannote.audio import Pipeline

                vad_pipeline = Pipeline.from_pretrained(
                    model_name, use_auth_token=False
                )
                logger.info("在线 VAD 模型加载成功")
            except Exception as online_e:
                logger.warning(f"在线 VAD 加载失败: {online_e}")

        if vad_pipeline is None:
            logger.warning("pyannote VAD 不可用，回退到 webrtcvad")
            return extract_vocal_with_webrtcvad(audio_path, output_path)

        logger.info("正在分析音频中的语音活动...")
        vad_result = vad_pipeline(audio_path)
        waveform, sample_rate = torchaudio.load(audio_path)
        vocal_audio = torch.zeros_like(waveform)
        for region in vad_result.get_timeline().support():
            start_sample = int(region.start * sample_rate)
            end_sample = int(region.end * sample_rate)
            vocal_audio[:, start_sample:end_sample] = waveform[
                :, start_sample:end_sample
            ]

        if output_path:
            torchaudio.save(output_path, vocal_audio, sample_rate)
            logger.info(f"人声提取完成，已保存至: {output_path}")
            return output_path
        return vocal_audio.numpy()
    except Exception as e:
        logger.warning(f"VAD 处理失败: {e}，回退 webrtcvad")
        return extract_vocal_with_webrtcvad(audio_path, output_path)


# ============================================================================
# 封面处理
# ============================================================================


def find_cover_image(audio_path, cover_config):
    """查找同目录同名的封面图片（含通用封面名）。"""
    if not cover_config.get("enabled", True):
        return None
    try:
        audio_dir = os.path.dirname(audio_path)
        base_name = os.path.splitext(os.path.basename(audio_path))[0]
        formats = cover_config.get(
            "supported_formats", [".jpg", ".jpeg", ".png", ".bmp", ".webp"]
        )
        for img_ext in formats:
            cover_path = os.path.join(audio_dir, base_name + img_ext)
            if os.path.exists(cover_path):
                logger.info(f"找到封面图片: {cover_path}")
                return cover_path
        for name in ["cover", "folder", "front", "album"]:
            for img_ext in formats:
                cover_path = os.path.join(audio_dir, name + img_ext)
                if os.path.exists(cover_path):
                    logger.info(f"找到通用封面图片: {cover_path}")
                    return cover_path
        logger.info("未找到封面图片")
        return None
    except Exception as e:
        logger.warning(f"查找封面图片时出错: {e}")
        return None


def has_existing_cover(audio_path):
    """检查音频文件是否已有封面。"""
    try:
        if audio_path.lower().endswith(".flac"):
            audio = FLAC(audio_path)
            return len(audio.pictures) > 0
        elif audio_path.lower().endswith(".mp3"):
            audio = File(audio_path)
            if audio.tags and isinstance(audio.tags, ID3):
                return any(frame for frame in audio.tags if frame.FrameID == "APIC")
        return False
    except Exception as e:
        logger.warning(f"检查现有封面时出错: {e}")
        return False


def set_audio_cover(audio_path, cover_path, cover_config):
    """为音频文件设置封面（按格式分发，原子替换）。"""
    try:
        if has_existing_cover(audio_path) and not cover_config.get(
            "replace_existing", False
        ):
            logger.info("文件已有封面且配置为不替换，跳过封面设置")
            return True
        logger.info(f"正在设置封面: {cover_path} -> {audio_path}")
        ext = os.path.splitext(audio_path)[1]
        fd, temp_path = tempfile.mkstemp(
            prefix=".cover_", suffix=ext, dir=os.path.dirname(audio_path)
        )
        os.close(fd)
        shutil.copy2(audio_path, temp_path)
        try:
            if temp_path.lower().endswith(".flac"):
                ok = set_flac_cover(temp_path, cover_path)
            elif temp_path.lower().endswith(".mp3"):
                ok = set_mp3_cover(temp_path, cover_path)
            else:
                logger.warning(f"不支持为 {audio_path} 设置封面")
                os.remove(temp_path)
                return False
            if ok:
                os.replace(temp_path, audio_path)
            else:
                os.remove(temp_path)
            return ok
        except Exception:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise
    except Exception as e:
        logger.error(f"设置封面时出错: {e}")
        return False


def set_flac_cover(flac_path, cover_path):
    """为 FLAC 文件设置封面。"""
    try:
        audio = FLAC(flac_path)
        audio.clear_pictures()
        picture = Picture()
        picture.type = 3
        picture.desc = "Cover"
        picture.mime = "image/jpeg"
        with open(cover_path, "rb") as f:
            picture.data = f.read()
        try:
            from PIL import Image

            with Image.open(cover_path) as img:
                picture.width, picture.height = img.size
        except ImportError:
            logger.warning("未安装 PIL，无法获取图片尺寸")
        audio.add_picture(picture)
        audio.save()
        logger.info("FLAC 封面设置成功")
        return True
    except Exception as e:
        logger.error(f"FLAC 封面设置失败: {e}")
        return False


def set_mp3_cover(mp3_path, cover_path):
    """为 MP3 文件设置封面 (APIC)。"""
    try:
        audio = File(mp3_path)
        if audio.tags is None:
            audio.add_tags()
        with open(cover_path, "rb") as f:
            cover_data = f.read()
        audio.tags.add(
            APIC(
                encoding=3,
                mime="image/jpeg",
                type=3,
                desc="Cover",
                data=cover_data,
            )
        )
        audio.save()
        logger.info("MP3 封面设置成功")
        return True
    except Exception as e:
        logger.error(f"MP3 封面设置失败: {e}")
        return False


def embed_instrumental_tags(audio_path):
    """为纯音乐文件嵌入特殊标签，避免重复处理（原子替换）。"""
    try:
        ext = os.path.splitext(audio_path)[1]
        fd, temp_path = tempfile.mkstemp(
            prefix=".inst_", suffix=ext, dir=os.path.dirname(audio_path)
        )
        os.close(fd)
        shutil.copy2(audio_path, temp_path)
        try:
            audio = File(temp_path)
            if audio is None:
                os.remove(temp_path)
                return
            instrumental_text = "纯音乐 (Instrumental)"
            if audio.tags and isinstance(audio.tags, ID3):
                uslt = USLT(
                    encoding=Encoding.UTF8,
                    lang="eng",
                    desc="Instrumental Track",
                    text=instrumental_text,
                )
                sylt = SYLT(
                    encoding=Encoding.UTF8,
                    format=2,
                    type=1,
                    desc="Instrumental Track",
                    lang="eng",
                    text=[(instrumental_text, 0)],
                )
                audio.tags.delall("USLT")
                audio.tags.delall("SYLT")
                audio.tags.add(uslt)
                audio.tags.add(sylt)
                audio.save()
            elif isinstance(audio, FLAC) and audio.tags:
                audio["LYRICS"] = instrumental_text
                audio["SYNCED_LYRICS"] = f"[00:00.000]{instrumental_text}"
                audio.save()
            os.replace(temp_path, audio_path)
        except Exception:
            if os.path.exists(temp_path):
                os.remove(temp_path)
            raise
        logger.info(f"已为纯音乐文件添加特殊标签（原子替换）: {audio_path}")
    except Exception as e:
        logger.warning(f"为纯音乐文件添加标签时出错: {e}")


# ============================================================================
# mode 1/3/4: 视频/音频工具
# ============================================================================


def mp4_to_mp3(diction, file):
    """ffmpeg 将 mp4 转 mp3（mode 1）。"""
    command = f'ffmpeg -i "{file}.mp4" -vn -c:a libmp3lame "{file}.mp3"'
    proc = subprocess.Popen(
        command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=diction
    )
    stdout, stderr = proc.communicate()
    print("Return code:", proc.returncode)
    if stderr:
        print("Error:", stderr.decode("utf-8"))


def verify_file(diction, file, format):
    """ffmpeg 校验音频文件完整性（mode 3）。"""
    command = f"ffmpeg -v error -i {file}.{format} -f null - /d && ffmpeg -v error -crc -err_detect explode -i {file}.{format} -f null -"
    proc = subprocess.Popen(
        command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=diction
    )
    stdout, stderr = proc.communicate()
    print("Return code:", proc.returncode)
    if stderr:
        print("Error:", stderr.decode("utf-8"))


def add_sound_and_view(diction, file):
    """合并 mp3 音轨与 mp4 画面（mode 4）。"""
    command = f"ffmpeg -i {file}.mp3 -i {file}.mp4 -c:v copy -c:a copy {file}（1）.mp4"
    proc = subprocess.Popen(
        command, shell=True, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=diction
    )
    stdout, stderr = proc.communicate()
    print("Return code:", proc.returncode)
    if stderr:
        print("Error:", stderr.decode("utf-8"))


# ============================================================================
# mode 5: 目录比较 / 非ASCII诊断
# ============================================================================


def analyze_filename(filename):
    """分析文件名中的非 ASCII 字符问题。"""
    issues = []
    for char in filename:
        if ord(char) > 127:
            issues.append(
                {
                    "char": char,
                    "hex": hex(ord(char)),
                    "name": unicodedata.name(char, "UNKNOWN CHARACTER"),
                    "category": unicodedata.category(char),
                }
            )
    return issues


def compare_directories(dir1, dir2):
    """比较两个目录的文件名（大小写不敏感）并分析缺失文件。"""
    files_dir1 = [f for f in os.listdir(dir1) if os.path.isfile(os.path.join(dir1, f))]
    files_dir2 = [f for f in os.listdir(dir2) if os.path.isfile(os.path.join(dir2, f))]
    lower_map1 = {f.lower(): f for f in files_dir1}
    lower_map2 = {f.lower(): f for f in files_dir2}
    missing_lower = set(lower_map1.keys()) - set(lower_map2.keys())
    missing_files = [lower_map1[f] for f in missing_lower]

    detailed_missing = []
    for filename in missing_files:
        issues = analyze_filename(filename)
        detailed_missing.append(
            {
                "filename": filename,
                "issues": issues,
                "exists_in_dir2": any(
                    filename.lower() == name.lower() for name in files_dir2
                ),
            }
        )
    return detailed_missing, len(missing_files)


def compare_directories_and_analyze(dir1, dir2):
    """比较两目录并打印非 ASCII 字符诊断报告（mode 5）。"""
    missing_files, count = compare_directories(dir1, dir2)
    print(f"缺失文件数量: {count}")
    if count > 0:
        print("=" * 50)
        print("详细分析报告:")
        print("=" * 50)
        for file_info in missing_files:
            filename = file_info["filename"]
            issues = file_info["issues"]
            exists_variant = file_info["exists_in_dir2"]
            status = "可能存在大小写变体" if exists_variant else "完全不存在"
            print(f"\n文件名: {filename} {status}")
            if issues:
                print(f"  - 包含 {len(issues)} 个非ASCII字符:")
                for issue in issues:
                    print(f"    - 字符: '{issue['char']}'")
                    print(f"      十六进制: {issue['hex']}")
                    print(f"      Unicode名称: {issue['name']}")
                    print(f"      字符类别: {issue['category']}")
                    if issue["category"] in ["So", "Sm", "Sc"]:
                        print("      → 可能问题: 特殊符号可能导致文件系统兼容性问题")
                    elif issue["category"] in ["Mn", "Mc", "Me"]:
                        print("      → 可能问题: 组合字符可能导致显示或排序问题")
                    elif issue["category"] == "Zs":
                        print("      → 可能问题: 非常规空格可能导致解析问题")
            else:
                print("  - 文件名仅包含ASCII字符")
            if exists_variant:
                actual_names = [
                    name
                    for name in os.listdir(dir2)
                    if name.lower() == filename.lower()
                ]
                print(f"  - 目录中存在大小写变体: {', '.join(actual_names)}")
            src_path = os.path.join(dir1, filename)
            if os.path.exists(src_path):
                is_hidden = bool(os.stat(src_path).st_file_attributes & 2)
                if is_hidden:
                    print("  - 文件在源目录中标记为隐藏")
            print("-" * 50)

    print("\n" + "=" * 50)
    print("系统编码信息:")
    print(f"文件系统编码: {sys.getfilesystemencoding()}")
    print(f"系统默认编码: {sys.getdefaultencoding()}")
    print(f"区域设置: {locale.getlocale()}")
    print("=" * 50)


# ============================================================================
# mode 6: 音乐文件完整性检测
# ============================================================================


def check_music_files_comprehensive(directory):
    """检测目录中音乐文件的嵌入图片与元数据完整性（mode 6）。"""
    print("=== 综合检测音乐文件完整性 ===")
    audio_extensions = (".mp3", ".flac", ".m4a", ".aac", ".ogg", ".wma", ".wav")
    files_without_images = []
    files_without_metadata = []

    for root, dirs, files in os.walk(directory):
        for file in files:
            if not file.lower().endswith(audio_extensions):
                continue
            file_path = os.path.join(root, file)
            try:
                audio = File(file_path)
                if audio is None:
                    continue

                has_image = False
                if isinstance(audio, MP4):
                    if "covr" in audio.tags:
                        has_image = True
                elif hasattr(audio, "tags") and audio.tags:
                    if isinstance(audio.tags, ID3):
                        if audio.tags.getall("APIC"):
                            has_image = True
                    elif isinstance(audio, FLAC):
                        if audio.pictures:
                            has_image = True
                if not has_image:
                    files_without_images.append(file_path)

                has_title = has_artist = has_album = False
                if hasattr(audio, "tags") and audio.tags:
                    if isinstance(audio.tags, ID3):
                        has_title = bool(audio.tags.get("TIT2"))
                        has_artist = bool(audio.tags.get("TPE1"))
                        has_album = bool(audio.tags.get("TALB"))
                    elif isinstance(audio, FLAC):
                        has_title = bool(audio.get("title"))
                        has_artist = bool(audio.get("artist"))
                        has_album = bool(audio.get("album"))
                    elif isinstance(audio, MP4):
                        has_title = bool(audio.get("\xa9nam"))
                        has_artist = bool(audio.get("\xa9ART"))
                        has_album = bool(audio.get("\xa9alb"))
                if not (has_title and has_artist and has_album):
                    missing_items = []
                    if not has_title:
                        missing_items.append("歌名")
                    if not has_artist:
                        missing_items.append("歌手")
                    if not has_album:
                        missing_items.append("专辑")
                    files_without_metadata.append(
                        {"path": file_path, "missing": missing_items}
                    )
            except Exception as e:
                print(f"处理文件 {file_path} 时出错: {e}")

    print("=== 嵌入图片检测结果 ===")
    if files_without_images:
        print(f"找到 {len(files_without_images)} 个没有嵌入图片的音乐文件:")
        for file_path in files_without_images:
            print(f"  - {file_path}")
    else:
        print("所有音乐文件都包含嵌入图片")

    print("\n=== 元数据检测结果 ===")
    if files_without_metadata:
        print(f"找到 {len(files_without_metadata)} 个缺少元数据的音乐文件:")
        for item in files_without_metadata:
            missing_str = "、".join(item["missing"])
            print(f"  - {item['path']} (缺少: {missing_str})")
    else:
        print("所有音乐文件都包含完整的元数据（歌名、歌手、专辑）")


# ============================================================================
# 罗马音处理 (基于 1.py 逻辑)
# ============================================================================


def read_flac_lyrics(file_path):
    """读取 FLAC 文件的 lyrics 字段并按行拆分。"""
    audio_file_lyrics = FLAC(file_path)["lyrics"]
    list_audio_file_lyrics = audio_file_lyrics[0].split("\n")
    return list_audio_file_lyrics


def chek_japanese(text):
    """检查文本是否包含日文字符。"""
    text_check = re.compile(r"[\u3040-\u309f\u30a0-\u30ff]")
    return text_check.search(text)


_HIRAGANA_RE = re.compile(r"[\u3040-\u309f]")
_KATAKANA_RE = re.compile(r"[\u30a0-\u30ff\u31f0-\u31ff]")
_KANJI_RE = re.compile(r"[\u4e00-\u9fff]")
_KANA_RE = re.compile(r"[\u3040-\u309f\u30a0-\u30ff\u31f0-\u31ff]")
_LATIN_RE = re.compile(r"[a-zA-Z]")


def _looks_like_romaji(text):
    """判断一行文本是否为罗马音：以拉丁字母为主，且不含 CJK 文字。"""
    t = (text or "").strip()
    if not t:
        return False
    if _KANA_RE.search(t) or _KANJI_RE.search(t):
        return False
    latin = len(_LATIN_RE.findall(t))
    if latin == 0:
        return False
    # 拉丁字母占比需占优（排除纯英文翻译行误判——但英文翻译本就是罗马音语系，保留即可）
    return latin >= max(2, len(t) * 0.3)


def count_kana(text):
    """统计日文假名（平假名+片假名）字符数。"""
    return len(_KANA_RE.findall(text or ""))


def detect_japanese_from_text(text):
    """综合判别一段歌词是否为日语，返回置信度 0.0-1.0。

    规则（可综合叠加，优先级由权重体现）：
      1. 假名占比/数量 —— 平假名出现是日语强信号
      2. 片假名 + 汉字 并存且假名比例适中 —— 日语典型形态
      3. 日文助词（は/を/が/に/で/と/も/へ/の/から 等）
      4. 常见日文歌词用语（君/心/僕/夢/愛/空/歌/夜 等）
    单独汉字会被判定为中文而非日语，避免误判。
    """
    text = text or ""
    if not text.strip():
        return 0.0

    score = 0.0
    hira = len(_HIRAGANA_RE.findall(text))
    kata = len(_KATAKANA_RE.findall(text))
    kanji = len(_KANJI_RE.findall(text))
    total = len(text)

    # 1. 平假名数量（强信号）
    if hira >= 2:
        score += 0.45
        if hira >= 5:
            score += 0.15
    # 2. 片假名（外来语/拟声，日语独有，中文几乎不用）
    if kata >= 1:
        score += 0.4
        if kata >= 3:
            score += 0.2
    # 3. 假名占文本比例
    kana_ratio = (hira + kata) / total if total else 0
    if hira >= 2 and kana_ratio >= 0.2:
        score += 0.15
    # 4. 日文助词
    particles = re.findall(r"は|を|が|に|で|と|も|へ|の|から|まで|より|だけ|しか", text)
    if len(particles) >= 2:
        score += 0.1

    # 无假名但存在汉字 → 很可能是中文，压低日语分
    if hira == 0 and kata == 0 and kanji > 0:
        score = 0.0

    return min(score, 1.0)


_JAPANESE_HINTS_RE = re.compile(
    r"君|僕|私|あなた|キミ|ボク|ワタシ|心|こころ|夢|ゆめ|愛|あい|恋|こい|"
    r"空|そら|海|うみ|星|ほし|夜|よる|月|つき|光|ひかり|風|かぜ|花|はな|"
    r"歌|うた|涙|なみだ|笑|えがお|時|とき|季節|きせつ|想い|おもい|"
    r"明日|あした|今日|きょう|未来|みらい|永遠|えいえん|世界|せかい"
)


def is_japanese_lyrics(lyrics_data, detected_lang=None, filename=None, artist=None):
    """综合判别歌曲是否为日语，返回布尔。

    依据（任一命中即视为日语，可多信号综合）：
      1. detected_lang == 'ja'（Whisper 或手动指定）
      2. 歌词文本综合打分 >= 0.6（detect_japanese_from_text）
      3. 文件名/歌手名含日文假名
      4. 歌词含明显日文用语 hint 且同时有假名
    """
    if detected_lang == "ja":
        return True

    # 歌词文本综合判别
    if lyrics_data:
        sample_texts = [txt for _, txt in lyrics_data[:30] if txt]
        if sample_texts:
            full = "\n".join(sample_texts)
            if detect_japanese_from_text(full) >= 0.6:
                return True
            # 日文歌词 hint + 假名
            if _KANA_RE.search(full) and len(_JAPANESE_HINTS_RE.findall(full)) >= 2:
                return True

    # 文件名 / 歌手名
    name_hint = " ".join(x or "" for x in (filename, artist))
    if name_hint and _KANA_RE.search(name_hint):
        return True

    return False


def add_romaji(list_audio_file_lyrics) -> list:
    """为日文歌词添加罗马音（自动跳过已含罗马音的文件）。"""
    pattern = r"\[\d{1,2}:\d{2}(?:\.\d{2,3})?\]|\[\d{1,2}:\d{2}:\d{2,3}\]"
    romaji = list_audio_file_lyrics[:]

    has_romaji = False
    has_romaji_conter = 0
    for line in list_audio_file_lyrics:
        if line and not chek_japanese(line):
            latin_pattern = re.compile(r"[a-zA-Z\s]+")
            if latin_pattern.search(line) and not re.search(r"[\u4e00-\u9fff]", line):
                has_romaji_conter += 1
                if has_romaji_conter > 12:
                    has_romaji = True
                    break
                continue

    if has_romaji:
        logger.info("检测到歌词已包含罗马音，跳过重复处理")
        return list_audio_file_lyrics

    romaji.append("\n【罗马音：】")
    for i in list_audio_file_lyrics:
        match = re.search(pattern, i)
        if match:
            timestamp = match.group(0)
        else:
            continue
        if chek_japanese(i):
            lyric_part = i[len(timestamp) :].strip()
            if lyric_part:
                romaji_line = f"{timestamp} {get_romaji(lyric_part)}"
                romaji.append(romaji_line)
    return romaji


def _strip_furigana(text):
    """把歌词里的振假名/当て字注音预处理，交给 pykakasi 转罗马音。

    歌词括号内注音分两类，处理方式不同：
      1. 单字注音（普通读法）：小(ちい)、肩(かた) —— 剥离注音，保留汉字，
         pykakasi 按汉字读音转，能保留与后接假名的词边界（ちいさな/かた）。
      2. 整词注音（当て字/义训，注音≠默认读法）：永遠(とわ)、未来(あした)、
         星海(せいかい)、青空(あおぞら) —— 用注音替换汉字，否则会读错。

    兼容半角/全角括号。
    """
    text = text or ""
    # 简体中文里混用的个别字，在日文里读法不同，pykakasi 可能读不出或读错，直接归一
    text = text.replace("爱", "愛").replace("叶", "葉").replace("梦", "夢")

    # 1) 整词注音（括号前 ≥2 个汉字）→ 用注音替换，保证特殊读法正确
    text = re.sub(
        r"([\u4e00-\u9fff]{2,})\(([\u3040-\u309f\u30a0-\u30ff\u31f0-\u31ff]+)\)",
        r"\2",
        text,
    )
    text = re.sub(
        r"([\u4e00-\u9fff]{2,})（([\u3040-\u309f\u30a0-\u30ff\u31f0-\u31ff]+)）",
        r"\2",
        text,
    )
    # 2) 单字注音（括号前 1 个汉字）→ 剥离注音，保留汉字以维持词边界
    text = re.sub(
        r"([\u4e00-\u9fff])\(([\u3040-\u309f\u30a0-\u30ff\u31f0-\u31ff]+)\)",
        r"\1",
        text,
    )
    text = re.sub(
        r"([\u4e00-\u9fff])（([\u3040-\u309f\u30a0-\u30ff\u31f0-\u31ff]+)）",
        r"\1",
        text,
    )
    return text


def get_romaji(text):
    """将日文文本转换为罗马音 (pykakasi hepburn)。

    先剥离振假名注音，并对常见日文读法做归一化，避免
    汉字误读、破音和「wo→o / ha→wa / he→e」等助词注音不准。
    """
    text = _strip_furigana(text or "")

    # 日文引号「」『』是引用标记，不发音，pykakasi 会把它们误转成 ( )，先移除。
    # 括号（）/() 则保留——注音已在 _strip_furigana 剥离，剩余的都是歌词本来的括号。
    text = text.replace("「", "").replace("」", "").replace("『", "").replace("』", "")

    # 助词读音归一化：は/へ 作助词读 wa/e，を 读 o
    text = re.sub(r"は([、。！？\s]|$)", r"わ\1", text)
    text = re.sub(r"を", "お", text)

    kks = kakasi()
    result = kks.convert(text)
    romaji_text = " ".join(
        item["hepburn"] for item in result if (item.get("hepburn") or "").strip()
    )
    # 标点归一化：？/！/・ 原样保留会破坏罗马音可读性
    romaji_text = re.sub(r"[？]", "?", romaji_text)
    romaji_text = re.sub(r"[！]", "!", romaji_text)
    romaji_text = re.sub(r"[・]", " ", romaji_text)
    # 助词读音归一化：は(ha)→wa、へ(he)→e（pykakasi 常把助词标成 ha/he）
    romaji_text = re.sub(r"(?<!\w)ha(?!\w)", "wa", romaji_text)
    romaji_text = re.sub(r"(?<!\w)he(?!\w)", "e", romaji_text)
    # 清理多余空格
    romaji_text = re.sub(r"\s+", " ", romaji_text).strip()
    return romaji_text


# ============================================================================
# Whisper 转录 API（OpenAI 兼容 /audio/transcriptions 端点，复用 llm.api_key）
# ============================================================================


def transcribe_with_groq_whisper(
    audio_path,
    whisper_api_config=None,
    api_key=None,
    language=None,
):
    """调用 Whisper 转录 API（multipart/form-data，OpenAI 兼容端点）。

    返回与本地 whisper.transcribe 类似的 dict:
      {"text": str, "segments": [{"start","end","text"}, ...], "language": str}
    失败时抛异常（由调用方回退本地）。
    """
    cfg = whisper_api_config or WHISPER_API_CONFIG
    endpoint = cfg.get("endpoint")
    model = cfg.get("model", "whisper-large-v3-turbo")
    timeout = cfg.get("timeout", 600)
    key = api_key or cfg.get("api_key") or LLM_API_CONFIG.get("api_key")

    if not key:
        raise ValueError("Groq Whisper 缺少 api_key")

    with open(audio_path, "rb") as f:
        files = {"file": (os.path.basename(audio_path), f, "audio/wav")}
        data = {"model": model}
        if language and language not in ("nn", "unknown"):
            data["language"] = language
        if cfg.get("response_format"):
            data["response_format"] = cfg["response_format"]
        if cfg.get("temperature") is not None:
            data["temperature"] = str(cfg["temperature"])
        if cfg.get("prompt"):
            data["prompt"] = cfg["prompt"]

        # 某些本地透传网关依赖显式 provider 提示来做路由，
        # 否则裸模型名会被 auto-route 误路由到其它 provider 导致 501。
        # 用 X-Provider header 传递 provider，网关据此走显式路由；
        # provider 为空（直连 OpenAI 等）时则不带该 header，避免污染 multipart 请求。
        provider_hint = cfg.get("provider", "")
        headers = {"Authorization": f"Bearer {key}"}
        if provider_hint:
            headers["X-Provider"] = provider_hint
        logger.info(f"调用 Whisper 转录 API ({model}): {audio_path}")
        resp = requests.post(
            endpoint,
            headers=headers,
            files=files,
            data=data,
            timeout=timeout,
        )

    if resp.status_code != 200:
        raise Exception(f"Whisper 转录请求失败: {resp.status_code} {resp.text[:300]}")

    result = resp.json()
    text = result.get("text", "")
    segments = []
    for seg in result.get("segments", []):
        segments.append(
            {
                "start": float(seg.get("start", 0)),
                "end": float(seg.get("end", 0)),
                "text": str(seg.get("text", "")).strip(),
            }
        )
    return {
        "text": text,
        "segments": segments,
        "language": result.get("language", language or "unknown"),
    }


def transcribe_local_vad_guided(
    audio_path,
    whisper_model_size,
    device,
    vad_model_path=None,
    detected_lang=None,
):
    """本地 Whisper + VAD 引导转录（从主流程抽离，供双线程/对比复用）。

    返回 {"text","segments","language"}。
    """
    from collections import namedtuple  # noqa: F401

    whisper_model = load_whisper_model(whisper_model_size, device)
    whisper_options = {
        "language": detected_lang,
        "task": "transcribe",
        "fp16": True,
        "verbose": False,
        "temperature": [0.0, 0.2, 0.4, 0.6, 0.8],
        "best_of": 5,
        "beam_size": 5,
        "patience": 1.0,
        "condition_on_previous_text": False,
        "compression_ratio_threshold": 5.0,
        "logprob_threshold": None,
        "no_speech_threshold": 0.2,
        "suppress_tokens": "",
        "initial_prompt": "歌詞",
    }
    vad_whisper_options = dict(whisper_options)
    vad_whisper_options["no_speech_threshold"] = 1
    vad_whisper_options.pop("initial_prompt", None)

    try:
        transcription = _transcribe_vad_guided(
            whisper_model,
            audio_path,
            vad_whisper_options,
            vad_pipeline=_get_vad_pipeline(),
        )
    finally:
        del whisper_model
        cleanup_gpu()
        _release_vad_pipeline()

    return {
        "text": transcription.get("text", ""),
        "segments": transcription.get("segments", []),
        "language": transcription.get("language", detected_lang or "unknown"),
    }


def transcribe_local_vad_guided_on_chunks(
    chunks, tmpdir, whisper_model_size, device, vad_model_path=None, detected_lang=None
):
    """基于已切好的 VAD 块做本地 Whisper 转录（供双线程复用）。

    chunks 为 [(block_start, block_end, chunk_path), ...]；返回值与
    transcribe_local_vad_guided 一致。
    """
    from collections import namedtuple  # noqa: F401

    whisper_model = load_whisper_model(whisper_model_size, device)
    whisper_options = {
        "language": detected_lang,
        "task": "transcribe",
        "fp16": True,
        "verbose": False,
        "temperature": [0.0, 0.2, 0.4, 0.6, 0.8],
        "best_of": 5,
        "beam_size": 5,
        "patience": 1.0,
        "condition_on_previous_text": False,
        "compression_ratio_threshold": 5.0,
        "logprob_threshold": None,
        "no_speech_threshold": 1,
        "suppress_tokens": "",
    }

    all_segments = []
    try:
        for block_start, block_end, chunk_path in chunks:
            block_duration = block_end - block_start
            segs, _ = _transcribe_single_block_with_fallback(
                whisper_model,
                chunk_path,
                whisper_options,
                block_duration,
            )
            for seg in segs:
                seg_start = seg.get("start", 0)
                seg_end = seg.get("end", 0)
                text = seg.get("text", "").strip()
                if not text or len(text) <= 1:
                    continue
                if text in (
                    "歌詞",
                    "歌词",
                    "lyrics",
                    "♪",
                    "ご視聴ありがとうございました",
                ):
                    continue
                all_segments.append(
                    {
                        "start": block_start + seg_start,
                        "end": block_start + seg_end,
                        "text": text,
                    }
                )
    finally:
        del whisper_model
        cleanup_gpu()
        _release_vad_pipeline()

    all_segments.sort(key=lambda s: s["start"])
    return {
        "text": " ".join(s["text"] for s in all_segments),
        "segments": all_segments,
        "language": detected_lang or "unknown",
    }


def transcribe_groq_whisper_on_chunks(
    chunks, tmpdir, whisper_api_config=None, api_key=None, language=None
):
    """基于已切好的 VAD 块逐块调用 Groq Whisper，返回与整段转录一致的 dict。

    每块单独请求，避免把整段长音频一次性发给 API 触发 413。
    时间戳同样锚定到块在原音频中的起点。

    幻觉词过滤与 transcribe_local_vad_guided_on_chunks 保持一致：
    whisper 对静音/短块会幻觉出固定短语（ご視聴ありがとうございました 等），
    若只本地过滤而 Groq 不过滤，两路对比的字数就不公平。
    """
    all_segments = []
    for block_start, block_end, chunk_path in chunks:
        partial = transcribe_with_groq_whisper(
            chunk_path, whisper_api_config, api_key, language
        )
        for seg in partial.get("segments", []):
            text = seg.get("text", "").strip()
            if not text or len(text) <= 1:
                continue
            if text in (
                "歌詞",
                "歌词",
                "lyrics",
                "♪",
                "ご視聴ありがとうございました",
            ):
                continue
            all_segments.append(
                {
                    "start": block_start + seg.get("start", 0),
                    "end": block_start + seg.get("end", 0),
                    "text": text,
                }
            )

    all_segments.sort(key=lambda s: s["start"])
    return {
        "text": " ".join(s["text"] for s in all_segments),
        "segments": all_segments,
        "language": language or "unknown",
    }


def _transcription_quality_score(t):
    """给一份转录打质量分（用于对比，非最终答案）。

    字符数只是「信息量」，无法衡量「准确性」。这里补充几个启发式信号：
      - 幻觉词（ご視聴ありがとうございました / 歌词 / ♪ 等）直接扣分
      - 单字符碎片段越多越可疑（whisper 幻觉常表现为碎段）
      - 段均字符数过低说明切得太碎，可能丢失连读语义
    返回 dict，其中 score 越大越好（仅供参考，不直接当判胜唯一依据）。
    """
    segs = t.get("segments", []) or []
    text = t.get("text", "").strip()
    n_seg = len(segs)
    chars = len(text)

    hallucination_terms = (
        "ご視聴ありがとうございました",
        "歌词",
        "歌詞",
        "lyrics",
        "♪",
    )
    halluc_segs = sum(
        1 for s in segs if any(h in (s.get("text") or "") for h in hallucination_terms)
    )
    tiny_segs = sum(1 for s in segs if len((s.get("text") or "").strip()) <= 1)

    avg_chars_per_seg = chars / n_seg if n_seg else 0

    return {
        "chars": chars,
        "n_seg": n_seg,
        "halluc_segs": halluc_segs,
        "tiny_segs": tiny_segs,
        "avg_chars_per_seg": round(avg_chars_per_seg, 1),
        # 幻觉词/碎段越多越低；段均字符过低也略降
        "score": chars
        - halluc_segs * 15
        - tiny_segs * 3
        - (0 if avg_chars_per_seg >= 3 else (3 - avg_chars_per_seg) * n_seg),
    }


def _dump_transcription_comparison(audio_path, local, remote, info):
    """把 local / groq 两份完整转录并排落盘，供人工 A/B 对比准确性。

    输出目录与歌词 LRC 同级（音频目录下 lrc_output），文件名带 .compare.txt。
    对比文件含逐段时间戳，便于定位「哪一段哪一路错了」。
    """
    try:
        audio_dir = os.path.dirname(audio_path)
        out_dir = os.path.join(audio_dir, "lrc_output")
        os.makedirs(out_dir, exist_ok=True)
        name = os.path.splitext(os.path.basename(audio_path))[0]
        path = os.path.join(out_dir, f"{name}.compare.txt")

        def _fmt_segs(t):
            lines = []
            for s in (t or {}).get("segments", []):
                st = s.get("start", 0)
                mm = int(st // 60)
                ss = st - mm * 60
                lines.append(f"[{mm:02d}:{ss:06.3f}] {s.get('text', '').strip()}")
            return lines

        local_segs = _fmt_segs(local)
        remote_segs = _fmt_segs(remote)
        max_len = max(len(local_segs), len(remote_segs))

        with open(path, "w", encoding="utf-8") as f:
            f.write("=" * 78 + "\n")
            f.write(f"转录对比: {name}\n")
            f.write(
                f"winner={info.get('winner')}  "
                f"local_chars={info.get('local_chars')}  "
                f"groq_chars={info.get('groq_chars')}\n"
            )
            f.write("=" * 78 + "\n")
            f.write(f"{'LOCAL (large-v3)':<38} | GROQ (large-v3-turbo)\n")
            f.write("-" * 78 + "\n")
            for i in range(max_len):
                l = local_segs[i] if i < len(local_segs) else ""
                r = remote_segs[i] if i < len(remote_segs) else ""
                f.write(f"{l:<38} | {r}\n")
        logger.info(f"双线程转录对比已落盘: {path}")
        return path
    except Exception as e:
        logger.warning(f"转录对比落盘失败: {e}")
        return None


def _merge_segments_by_time(segments, max_gap=3.0):
    """把两份转录按时间对齐成「并排候选」结构。

    返回 [(start, end, local_text, groq_text), ...]。
    以 local 的句读为主干（local 倾向合并完整歌词句），把 groq 中时间上
    重叠的段拼进来作为「另一种听法」的候选，供 LLM 选优纠错。
    """
    local_segs = sorted(
        [s for s in segments.get("local", []) if s.get("text", "").strip()],
        key=lambda s: s["start"],
    )
    groq_segs = sorted(
        [s for s in segments.get("groq", []) if s.get("text", "").strip()],
        key=lambda s: s["start"],
    )

    rows = []
    for lseg in local_segs:
        ls, le = lseg["start"], lseg["end"]
        # 收集「中心点落在 local 句区间内」的 groq 段，避免边界处一段被两行重复引用
        overlapping = [
            g["text"].strip()
            for g in groq_segs
            if ls <= (g["start"] + g["end"]) / 2 <= le
        ]
        # 若没有任何 groq 段中心落进来（如 local 句很短），退化为重叠并集
        if not overlapping:
            overlapping = [
                g["text"].strip()
                for g in groq_segs
                if g["end"] >= ls - 0.5 and g["start"] <= le + 0.5
            ]
        groq_text = " ".join(overlapping).strip()
        rows.append((ls, le, lseg["text"].strip(), groq_text))

    # 补齐只出现在 groq 中、完全无 local 对应的段（漏句保护）
    covered_until = -1.0
    for row in rows:
        covered_until = max(covered_until, row[1])
    for g in groq_segs:
        if g["start"] > covered_until + 0.3:
            rows.append((g["start"], g["end"], "", g["text"].strip()))
            covered_until = g["end"]

    rows.sort(key=lambda r: r[0])
    return rows


def _fuse_with_llm(
    local, remote, llm_api_config, detected_lang, filename=None, artist=None
):
    """用 LLM 融合 local 与 groq 两份转录，逐句选优并纠错。

    输出与本地 transcription 结构一致（含 start/end/text 的 segments），
    但 text 是 LLM 纠错后的最准原文。时间戳以 local 为主干保留，
    保证不丢失同步歌词的时间轴。

    filename/artist: 歌名/歌手上下文，帮助 LLM 判断专有名词（歌名梗、外来语等）。
    """
    endpoint = llm_api_config.get("endpoint")
    model_name = llm_api_config.get("model")
    api_key = llm_api_config.get("api_key")
    timeout = llm_api_config.get("timeout", 300)
    max_tokens = llm_api_config.get("max_tokens", 8000)

    if not model_name or not api_key:
        logger.warning("LLM 融合缺少 model/api_key，跳过融合")
        return local

    rows = _merge_segments_by_time(
        {"local": local["segments"], "groq": remote["segments"]}
    )

    # 构造给 LLM 的并排文本（带行号，便于逐行输出）
    lines = []
    for i, (ls, le, lt, gt) in enumerate(rows):
        lt = lt if lt else "（无）"
        gt = gt if gt else "（无）"
        lines.append(f"行{i + 1:03d} | A(local): {lt} | B(groq): {gt}")
    side_by_side = "\n".join(lines)

    # 歌名/歌手上下文（若可用），帮助 LLM 判断专有名词与歌名梗
    context_lines = []
    if filename:
        context_lines.append(f"歌曲文件名: {filename}")
    if artist:
        context_lines.append(f"歌手: {artist}")
    context_block = ("\n".join(context_lines) + "\n") if context_lines else ""

    prompt = (
        "你是歌词校对专家。下面是同一首歌的两份自动语音识别结果，"
        "A 与 B 逐行对应（可能措辞略有差异，其中一份可能含有识别错误）。\n"
        f"{context_block}"
        "请逐行输出「最准确的歌词原文」，规则：\n"
        "1. 逐行对照 A、B 两份，判断哪份正确，或综合两者纠正错词（如把错的片假名/错字改回正确假名、补回缺失助词、纠正误识别的外来语/专有名词）。\n"
        "2. 保持歌词原有的句读与语气，不意译、不增删歌词含义，只修正「识别错误」。\n"
        "3. 若提供了歌曲文件名/歌手，参考它们判断专有名词（歌名梗、角色名、品牌名等）的正确写法。\n"
        '4. 输出格式严格为 JSON 数组，每个元素 `{"line": <行号>, "text": <纠正后的原文>}`，行号与输入一一对应，绝不遗漏、绝不新增。\n'
        "5. 不要输出任何解释或额外文字，只输出 JSON。\n"
        f"语言: {detected_lang or 'auto'}\n"
        f"输入：\n{side_by_side}"
    )

    payload = {
        "model": model_name,
        "messages": [{"role": "user", "content": prompt}],
        "temperature": 0.2,  # 低温度，减少随机性，保证输出稳定
    }
    if max_tokens:
        payload["max_tokens"] = max_tokens

    try:
        logger.info(f"调用 LLM 融合并纠错转录（{len(rows)} 行）")
        resp = requests.post(
            endpoint,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
            },
            json=payload,
            timeout=timeout,
        )
        if resp.status_code != 200:
            logger.error(f"LLM 融合失败: {resp.status_code} {resp.text[:200]}")
            return local
        content = resp.json()["choices"][0]["message"]["content"]
        corrected = _parse_fusion_json(content, len(rows))
        if corrected is None:
            logger.warning("LLM 融合输出无法解析，回退 local")
            return local

        merged_segments = []
        for i, (ls, le, lt, gt) in enumerate(rows):
            text = corrected.get(i + 1) or lt or gt
            if not text.strip():
                continue
            merged_segments.append({"start": ls, "end": le, "text": text.strip()})
        return {
            "text": " ".join(s["text"] for s in merged_segments),
            "segments": merged_segments,
            "language": local.get("language", detected_lang),
        }
    except Exception as e:
        logger.error(f"LLM 融合异常: {e}")
        return local


def _parse_fusion_json(content, n_lines):
    """解析 LLM 融合返回的 JSON 数组，返回 {行号: 文本}；失败返回 None。"""
    text = content.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    try:
        data = json.loads(text)
    except Exception:
        # 尝试截取首个 [...] 段
        m = re.search(r"\[.*\]", text, re.S)
        if not m:
            return None
        try:
            data = json.loads(m.group(0))
        except Exception:
            return None

    if not isinstance(data, list):
        return None
    result = {}
    for it in data:
        if not isinstance(it, dict):
            continue
        ln = it.get("line") or it.get("行号") or it.get("index")
        txt = it.get("text") or it.get("原文") or it.get("corrected")
        if ln is None or txt is None:
            continue
        try:
            result[int(ln)] = str(txt).strip()
        except (ValueError, TypeError):
            continue
    return result or None


def _pick_best_transcription(local, remote):
    """对比本地与 Groq 转录质量，返回较优者及质量信息。

    打分：优先字符数（歌词信息量），辅以平均段时长合理性。
    简单启发式：Groq whisper-large-v3-turbo 通常更优，但若本地字符数显著
    更多（幻觉防护已由 VAD 处理），则取本地。

    注意：字符数无法衡量词级准确性（错词也可能字数相当），
    真正严谨的对比需人工 A/B —— 见 _dump_transcription_comparison。
    """
    local_chars = len(local.get("text", "").strip())
    remote_chars = len(remote.get("text", "").strip())

    local_q = _transcription_quality_score(local)
    remote_q = _transcription_quality_score(remote)

    info = {
        "local_chars": local_chars,
        "groq_chars": remote_chars,
        "local_quality": local_q,
        "groq_quality": remote_q,
        "winner": None,
    }

    if remote_chars == 0 and local_chars > 0:
        info["winner"] = "local"
        return local, info
    if local_chars == 0 and remote_chars > 0:
        info["winner"] = "groq"
        return remote, info

    # Groq 领先 15% 以上 → 用 Groq；否则本地领先 20% 以上 → 用本地
    if remote_chars >= local_chars * 1.15:
        info["winner"] = "groq"
        return remote, info
    if local_chars >= remote_chars * 1.20:
        info["winner"] = "local"
        return local, info
    # 相近时优先 Groq（更好模型），本地兜底
    info["winner"] = "groq" if remote_chars >= local_chars else "local"
    return (remote if remote_chars >= local_chars else local), info


def transcribe_dual_thread(
    audio_path,
    whisper_model_size,
    device,
    vad_model_path=None,
    detected_lang=None,
    whisper_api_config=None,
    api_key=None,
    compare_quality=False,
    dump_audio_path=None,
    llm_api_config=None,
    filename=None,
    artist=None,
):
    """双线程转录：本地 GPU Whisper + Groq Whisper API 并行。

    本地与 Groq 共用同一份 VAD 语音切片：先 VAD 切块，再两路并行处理，
    保证与纯本地工作流（Demucs → VAD 切片 → Whisper）行为一致，同时避免
    Groq 收到整段长音频触发 413 请求体超限。

    至多两条线程同时运行，符合「本地 GPU + API 并行」的双线程约束。
    当 compare_quality=True 时，两个结果都返回以便对比质量。

    dump_audio_path: 对比落盘所用的音频路径（通常为原始音频）。
    audio_path 在调用方常是 Demucs 分离出的 temp 人声文件（transcribe 用），
    若用 temp 路径落盘对比文件，会随 Demucs 临时目录一起被 shutil.rmtree 清理。
    故落盘改用 dump_audio_path（原始音频），转录仍用 audio_path（人声）。
    """
    if not whisper_api_config:
        whisper_api_config = WHISPER_API_CONFIG

    # 先做一次 VAD 切片，本地与 Groq 共用同一份块
    chunks, tmpdir = _split_speech_blocks(audio_path)

    local_result = [None]
    remote_result = [None]
    remote_error = [None]

    def run_local():
        try:
            local_result[0] = transcribe_local_vad_guided_on_chunks(
                chunks,
                tmpdir,
                whisper_model_size,
                device,
                vad_model_path,
                detected_lang,
            )
        except Exception as e:
            logger.error(f"本地 Whisper 转录失败: {e}")
            local_result[0] = None

    def run_remote():
        try:
            remote_result[0] = transcribe_groq_whisper_on_chunks(
                chunks,
                tmpdir,
                whisper_api_config,
                api_key,
                detected_lang,
            )
        except Exception as e:
            logger.error(f"Groq Whisper 转录失败: {e}")
            remote_error[0] = str(e)

    t1 = threading.Thread(target=run_local, daemon=True)
    t2 = threading.Thread(target=run_remote, daemon=True)
    t1.start()
    t2.start()
    t1.join()
    t2.join()

    # 两路都结束后再清理共享的块目录
    if tmpdir:
        shutil.rmtree(tmpdir, ignore_errors=True)

    local = local_result[0]
    remote = remote_result[0]

    if local is None and remote is None:
        raise Exception(f"本地与 Groq Whisper 均失败: {remote_error[0] or '未知错误'}")
    if local is None:
        return remote, {
            "winner": "groq",
            "local_error": None,
            "groq_chars": len(remote["text"]),
        }
    if remote is None:
        return local, {
            "winner": "local",
            "groq_error": remote_error[0],
            "local_chars": len(local["text"]),
        }

    # ★ LLM 融合纠错（主流程）：把 local 与 groq 两份转录逐句交给 LLM 选优+纠错，
    #   产出最准的日语原文，时间戳沿用 local（保证同步歌词时间轴）。
    #   这是最终目标（得到准确歌词），而非选边站；仅当 llm_api_config 可用时启用。
    enable_fusion = bool((whisper_api_config or {}).get("enable_fusion", False))
    if enable_fusion and llm_api_config:
        info = _pick_best_transcription(local, remote)[1]
        info["groq_error"] = None
        if compare_quality:
            _dump_transcription_comparison(
                dump_audio_path or audio_path, local, remote, info
            )
        fused = _fuse_with_llm(
            local, remote, llm_api_config, detected_lang, filename, artist
        )
        info["fused"] = True
        return fused, info

    if compare_quality:
        best, info = _pick_best_transcription(local, remote)
        info["groq_error"] = None
        # 落盘两份完整转录，供人工 A/B 对比准确性（字符数无法衡量错词）。
        # 用 dump_audio_path（原始音频）而非 audio_path（temp 人声），
        # 否则对比文件会随 Demucs 临时目录一起被清理。
        _dump_transcription_comparison(
            dump_audio_path or audio_path, local, remote, info
        )
        return best, info

    # 非对比模式：优先 Groq（更好模型），失败已回退本地
    return remote, {
        "winner": "groq",
        "local_chars": len(local["text"]),
        "groq_chars": len(remote["text"]),
    }


def generate_lrc_from_audio_romaji(audio_path):
    """从处理后的音频提取歌词并生成 LRC 内容（三语：日语+罗马音+中文）。"""
    try:
        audio = File(audio_path)
        if audio is None:
            return None

        lrc_lines = []
        if audio.tags and isinstance(audio.tags, ID3):
            sylt_frames = audio.tags.getall("SYLT")
            if sylt_frames and sylt_frames[0].text:
                for text, timestamp in sylt_frames[0].text:
                    lrc_lines.append(f"{_format_timestamp(timestamp)}{text}")
            elif audio.tags.getall("USLT"):
                uslt_content = audio.tags.getall("USLT")[0].text
                if uslt_content:
                    lrc_lines = uslt_content.strip().split("\n")
        elif isinstance(audio, FLAC) and audio.tags:
            for field in ["SYNCED_LYRICS", "SYNCED LYRICS", "slyrics", "SLYRICS"]:
                if field in audio.tags:
                    lrc_lines = audio.tags[field]
                    break
            else:
                for field in ["LYRICS", "lyrics"]:
                    if field in audio.tags and audio.tags[field]:
                        lrc_lines = audio.tags[field][0].strip().split("\n")
                        break

        if not lrc_lines:
            return None
        return "\n".join(lrc_lines)
    except Exception as e:
        logger.warning(f"生成 LRC 内容时出错: {e}")
        return None


def save_lrc_file_romaji(audio_path, output_base_dir=None):
    """保存三语 LRC 到输入目录下的 lrc_romaji 文件夹（mode 7）。"""
    try:
        if output_base_dir is None:
            output_base_dir = os.path.dirname(audio_path)
        lrc_output_dir = os.path.join(output_base_dir, "lrc_romaji")
        os.makedirs(lrc_output_dir, exist_ok=True)
        base_name = os.path.basename(audio_path)
        name, _ = os.path.splitext(base_name)
        lrc_content = generate_lrc_from_audio_romaji(audio_path)
        if not lrc_content:
            logger.warning(f"无法生成 LRC 内容: {audio_path}")
            return None
        lrc_output_path = os.path.join(lrc_output_dir, f"{name}.lrc")
        with open(lrc_output_path, "w", encoding="utf-8") as f:
            f.write(lrc_content)
        logger.info(f"LRC 文件已保存至: {lrc_output_path}")
        return lrc_output_path
    except Exception as e:
        logger.error(f"保存 LRC 文件时出错: {e}")
        logger.error(traceback.format_exc())
        return None


# ============================================================================
# mode 7: 罗马音批量处理
# ============================================================================


def process_audio_file_with_romaji(audio_path, output_dir):
    """为单个音频的双语歌词添加罗马音（mode 7 核心）。"""
    try:
        logger.info(f"处理音频文件: {audio_path}")
        audio = File(audio_path)
        if audio is None:
            return False, None, "无法识别音频文件"

        has_lyrics, lyrics_type, lyrics_info = check_embedded_lyrics(audio_path)
        if not has_lyrics:
            detailed_reason = diagnose_no_lyrics_reason(audio_path)
            error_msg = f"无嵌入歌词\n详细诊断:\n{detailed_reason}"
            logger.info(f"文件无嵌入歌词: {audio_path}")
            logger.info(f"详细诊断:\n{detailed_reason}")
            return False, None, error_msg

        os.makedirs(output_dir, exist_ok=True)
        base_name = os.path.basename(audio_path)
        name, ext = os.path.splitext(base_name)
        output_path = os.path.join(output_dir, f"{name}{ext}")
        shutil.copy2(audio_path, output_path)

        if ext.lower() == ".mp3":
            success, error = process_mp3_lyrics_with_romaji(output_path, lyrics_info)
        elif ext.lower() == ".flac":
            success, error = process_flac_lyrics_with_romaji(output_path, lyrics_info)
        else:
            logger.warning(f"不支持的格式: {ext}")
            return False, None, f"不支持的格式: {ext}"

        if success:
            logger.info(f"成功处理文件: {output_path}")
            lrc_path = save_lrc_file_romaji(output_path, os.path.dirname(audio_path))
            if lrc_path:
                logger.info(f"LRC 歌词文件已保存: {lrc_path}")
            return True, output_path, None
        else:
            logger.error(f"处理失败: {error}")
            if os.path.exists(output_path):
                os.remove(output_path)
            return False, None, error
    except Exception as e:
        logger.error(f"处理文件时出错: {e}")
        logger.error(traceback.format_exc())
        return False, None, str(e)


def process_mp3_lyrics_with_romaji(audio_path, lyrics_info):
    """处理 MP3 歌词标签，添加罗马音（保持 1.py 的简洁逻辑）。"""
    try:
        audio = File(audio_path)
        if audio is None or not audio.tags:
            return False, "无法读取MP3标签"

        processed_tags = []

        uslt_frames = audio.tags.getall("USLT")
        for i, frame in enumerate(uslt_frames):
            lyrics_lines = frame.text.split("\n")
            processed_lyrics = add_romaji(lyrics_lines)
            frame.text = "\n".join(processed_lyrics)
            processed_tags.append("USLT")

        sylt_frames = audio.tags.getall("SYLT")
        for i, frame in enumerate(sylt_frames):
            lyrics_lines = []
            for text, timestamp in frame.text:
                lyrics_lines.append(f"{_format_timestamp(timestamp)}{text}")
            processed_lyrics = add_romaji(lyrics_lines)
            new_sylt_data = []
            for line in processed_lyrics:
                m = re.match(r"\[(\d{1,2}):(\d{2})\.(\d{3})\](.*)", line)
                if m:
                    mins, secs, ms, text = m.groups()
                    timestamp = (int(mins) * 60 + int(secs)) * 1000 + int(ms)
                    new_sylt_data.append((text.strip(), timestamp))
            audio.tags.delall("SYLT")
            sylt_frame = SYLT(
                encoding=Encoding.UTF8,
                lang=frame.lang,
                format=1,
                type=1,
                text=new_sylt_data,
            )
            audio.tags.add(sylt_frame)
            processed_tags.append("SYLT")

        for tag in ["TXXX:LYRICS", "COMM:LYRICS", "WXXX:LYRICS"]:
            if tag in audio.tags:
                lyrics_content = (
                    audio.tags[tag].text[0]
                    if hasattr(audio.tags[tag], "text")
                    else str(audio.tags[tag])
                )
                processed_lyrics = add_romaji(lyrics_content.split("\n"))
                audio.tags[tag] = "\n".join(processed_lyrics)
                processed_tags.append(tag)

        if not processed_tags:
            return False, "未找到任何歌词标签"

        audio.save()
        logger.info(
            f"MP3 处理完成，共处理 {len(processed_tags)} 个歌词标签: {', '.join(processed_tags)}"
        )
        return True, None
    except Exception as e:
        logger.error(f"处理 MP3 歌词时出错: {e}")
        logger.error(traceback.format_exc())
        return False, str(e)


def process_flac_lyrics_with_romaji(audio_path, lyrics_info):
    """处理 FLAC 歌词标签，添加罗马音（保持 1.py 的简洁逻辑）。"""
    try:
        audio = FLAC(audio_path)
        if audio is None:
            return False, "无法读取FLAC文件"

        processed_tags = []
        synced_fields = ["SYNCED LYRICS", "SYNCED_LYRICS", "slyrics", "SLYRICS"]
        for field in synced_fields:
            if field in audio.tags:
                logger.info(f"处理 {field} 歌词...")
                lyrics_lines = audio.tags[field]
                text_lines = []
                for line in lyrics_lines:
                    parsed = _parse_timestamp_line(line)
                    if parsed:
                        ts, text = parsed
                        text_lines.append(f"{_format_timestamp(ts)}{text.strip()}")
                    else:
                        text_lines.append(line)
                processed_lyrics = add_romaji(text_lines)
                audio.tags[field] = processed_lyrics
                processed_tags.append(field)

        unsynced_fields = ["LYRICS", "lyrics", "UNSYNCED LYRICS", "UNSYNCED_LYRICS"]
        for field in unsynced_fields:
            if field in audio.tags:
                logger.info(f"处理 {field} 歌词...")
                lyrics_content = audio.tags[field][0] if audio.tags[field] else ""
                processed_lyrics = add_romaji(lyrics_content.split("\n"))
                audio.tags[field] = ["\n".join(processed_lyrics)]
                processed_tags.append(field)

        if not processed_tags:
            return False, "未找到任何歌词标签"

        audio.save()
        logger.info(
            f"FLAC 处理完成，共处理 {len(processed_tags)} 个歌词标签: {', '.join(processed_tags)}"
        )
        return True, None
    except Exception as e:
        logger.error(f"处理 FLAC 歌词时出错: {e}")
        logger.error(traceback.format_exc())
        return False, str(e)


def process_files_and_folders_romaji(input_paths):
    """批量处理文件/文件夹，为日语歌词添加罗马音（mode 7）。"""
    audio_files = []

    for path in input_paths:
        if os.path.isfile(path):
            if path.lower().endswith((".mp3", ".flac")):
                audio_files.append(path)
            else:
                logger.warning(f"跳过非音频文件: {path}")
        elif os.path.isdir(path):
            for root, dirs, files in os.walk(path):
                if "audio_with_romaji" in dirs:
                    dirs.remove("audio_with_romaji")
                dirs[:] = [d for d in dirs if "audio_with_romaji" not in d]
                for file in files:
                    if file.lower().endswith((".mp3", ".flac")):
                        audio_files.append(os.path.join(root, file))
        else:
            logger.warning(f"路径不存在: {path}")

    if not audio_files:
        logger.error("未找到任何需要处理的音频文件")
        return

    logger.info(f"总共找到 {len(audio_files)} 个需要处理的音频文件")
    results = []
    for i, audio_file in enumerate(audio_files, 1):
        logger.info(f"{'='*60}")
        logger.info(f"开始处理第 {i}/{len(audio_files)} 个文件: {audio_file}")
        output_dir = os.path.join(os.path.dirname(audio_file), "audio_with_romaji")
        success, output_path, error = process_audio_file_with_romaji(
            audio_file, output_dir
        )
        results.append(
            {
                "file": audio_file,
                "output_path": output_path,
                "success": success,
                "error": error,
            }
        )
        if success:
            logger.info(f"文件处理完成: {output_path}")
        else:
            logger.error(f"文件处理失败: {error}")

    successful = sum(1 for r in results if r["success"])
    failed = len(results) - successful
    logger.info("=" * 60)
    logger.info("处理完成总结:")
    logger.info(f"  总文件数: {len(results)}")
    logger.info(f"  成功处理: {successful}")
    logger.info(f"  处理失败: {failed}")
    logger.info("=" * 60)
    if failed > 0:
        logger.info("=" * 60)
        logger.info("失败的文件详情:")
        logger.info("=" * 60)
        for result in results:
            if not result["success"]:
                logger.info(f"\n文件: {result['file']}")
                logger.info(f"错误信息:\n{result['error']}")
                logger.info("-" * 60)
    return results


# ============================================================================
# mode 8: 歌词诊断 / 查看
# ============================================================================


def diagnose_no_lyrics_reason(audio_path):
    """诊断文件无嵌入歌词的具体原因。"""
    try:
        audio = File(audio_path)
        if audio is None:
            return "无法识别音频文件格式"

        diagnosis = []
        file_ext = os.path.splitext(audio_path)[1].lower()
        file_size = os.path.getsize(audio_path)
        diagnosis.append(
            f"文件格式: {file_ext}, 文件大小: {file_size / 1024 / 1024:.2f} MB"
        )

        if hasattr(audio, "info"):
            info = audio.info
            diagnosis.append(f"\n=== 音频文件属性 ===")
            if hasattr(info, "length"):
                minutes = int(info.length // 60)
                seconds = int(info.length % 60)
                diagnosis.append(
                    f"  时长: {minutes}:{seconds:02d} ({info.length:.2f}秒)"
                )
            if hasattr(info, "bitrate"):
                diagnosis.append(f"  比特率: {info.bitrate / 1000:.0f} kbps")
            if hasattr(info, "sample_rate"):
                diagnosis.append(f"  采样率: {info.sample_rate} Hz")
            if hasattr(info, "channels"):
                diagnosis.append(f"  声道数: {info.channels}")
            if hasattr(info, "bits_per_sample"):
                diagnosis.append(f"  位深度: {info.bits_per_sample} bit")
            diagnosis.append(f"  实际文件类型: {type(audio).__name__}")

        if audio.tags is None:
            diagnosis.append("文件没有任何元数据标签")
        else:
            if isinstance(audio.tags, ID3):
                all_frames = {}
                for frame in audio.tags:
                    frame_id = frame.FrameID
                    all_frames.setdefault(frame_id, [])
                    frame_desc = getattr(frame, "desc", "")
                    frame_text = getattr(frame, "text", "")
                    if frame_text:
                        preview = str(frame_text)[:50]
                        all_frames[frame_id].append(
                            f"desc='{frame_desc}', text='{preview}'"
                        )
                    else:
                        all_frames[frame_id].append(f"desc='{frame_desc}'")
                diagnosis.append(
                    f"\n=== 文件包含的所有ID3标签帧 ({len(all_frames)} 种) ==="
                )
                for frame_id, infos in sorted(all_frames.items()):
                    diagnosis.append(
                        f"  [{frame_id}] ({len(infos)}个): {'; '.join(infos[:2])}"
                    )

                sylt_frames = audio.tags.getall("SYLT")
                uslt_frames = audio.tags.getall("USLT")
                if sylt_frames:
                    diagnosis.append(
                        f"\n找到SYLT同步歌词标签，共 {len(sylt_frames)} 个"
                    )
                    if sylt_frames[0].text:
                        diagnosis.append(f"   SYLT内容行数: {len(sylt_frames[0].text)}")
                    else:
                        diagnosis.append("   SYLT标签存在但内容为空")
                else:
                    diagnosis.append("\n未找到SYLT同步歌词标签")
                if uslt_frames:
                    diagnosis.append(
                        f"找到USLT非同步歌词标签，共 {len(uslt_frames)} 个"
                    )
                    if hasattr(uslt_frames[0], "text") and uslt_frames[0].text:
                        content = uslt_frames[0].text
                        diagnosis.append(f"   USLT内容长度: {len(content)} 字符")
                        diagnosis.append(
                            f"   USLT内容预览: {content[:100].replace(chr(10), chr(92) + 'n')}..."
                        )
                    else:
                        diagnosis.append("   USLT标签存在但内容为空")
                else:
                    diagnosis.append("未找到USLT非同步歌词标签")

                txxx_frames = audio.tags.getall("TXXX")
                if txxx_frames:
                    diagnosis.append(
                        f"\n=== TXXX自定义标签 ({len(txxx_frames)} 个) ==="
                    )
                    for txxx in txxx_frames[:10]:
                        desc = getattr(txxx, "desc", "N/A")
                        text = getattr(txxx, "text", "")
                        preview = str(text)[:50]
                        diagnosis.append(f"  TXXX[{desc}]: {preview}")
                    lyric_related = [
                        f
                        for f in txxx_frames
                        if hasattr(f, "desc")
                        and ("lyric" in f.desc.lower() or "歌词" in f.desc)
                    ]
                    if lyric_related:
                        diagnosis.append(
                            f"  其中歌词相关的TXXX标签: {[f.desc for f in lyric_related]}"
                        )
            elif isinstance(audio, FLAC):
                if audio.tags:
                    all_keys = list(audio.tags.keys())
                    diagnosis.append(
                        f"\n=== 文件包含的所有Vorbis标签 ({len(all_keys)} 个) ==="
                    )
                    for key in sorted(all_keys):
                        value = audio.tags[key]
                        if isinstance(value, list):
                            value_str = "; ".join([str(v)[:50] for v in value[:3]])
                        else:
                            value_str = str(value)[:50]
                        diagnosis.append(f"  [{key}]: {value_str}")
                    lyric_fields = [
                        "LYRICS",
                        "lyrics",
                        "LYRIC",
                        "lyric",
                        "SYNCED LYRICS",
                        "SYNCED_LYRICS",
                        "slyrics",
                        "SLYRICS",
                    ]
                    found_lyric_fields = [f for f in lyric_fields if f in audio.tags]
                    if found_lyric_fields:
                        diagnosis.append(
                            f"\n找到歌词相关字段: {', '.join(found_lyric_fields)}"
                        )
                        for field in found_lyric_fields:
                            content = audio.tags[field]
                            if isinstance(content, list):
                                diagnosis.append(f"   {field}: {len(content)} 行")
                            else:
                                diagnosis.append(
                                    f"   {field}: {len(str(content))} 字符"
                                )
                    else:
                        diagnosis.append("\n未找到任何歌词相关字段")
                    potential_lyric_fields = [
                        k
                        for k in all_keys
                        if any(
                            keyword in k.lower()
                            for keyword in [
                                "lyric",
                                "text",
                                "comment",
                                "unsync",
                                "sync",
                                "lrc",
                            ]
                        )
                    ]
                    if potential_lyric_fields:
                        diagnosis.append(
                            f"\n发现可能包含歌词的其他字段: {potential_lyric_fields}"
                        )
                else:
                    diagnosis.append("FLAC文件没有任何Vorbis标签")
            else:
                diagnosis.append(f"未知的音频格式类型: {type(audio)}")

        audio_dir = os.path.dirname(audio_path)
        audio_name = os.path.splitext(os.path.basename(audio_path))[0]
        external_lyrics = []
        for ext in [".lrc", ".txt", ".srt", ".ass", ".ssa"]:
            exact_path = os.path.join(audio_dir, audio_name + ext)
            if os.path.exists(exact_path):
                external_lyrics.append(exact_path)
        if external_lyrics:
            diagnosis.append(f"\n找到外部歌词文件: {', '.join(external_lyrics)}")
            diagnosis.append(
                "   提示: 外部歌词文件不会被此功能处理，需要先嵌入到音频文件中"
            )
        else:
            diagnosis.append("\n未找到外部歌词文件 (.lrc, .txt, .srt等)")

        title = None
        artist = None
        if audio.tags:
            if isinstance(audio.tags, ID3):
                title = audio.tags.get("TIT2")
                artist = audio.tags.get("TPE1")
            elif isinstance(audio, FLAC):
                title = (
                    audio.tags.get("title", [None])[0]
                    if "title" in audio.tags
                    else None
                )
                artist = (
                    audio.tags.get("artist", [None])[0]
                    if "artist" in audio.tags
                    else None
                )
        if title:
            title_text = str(title)
            if (
                "instrumental" in title_text.lower()
                or "纯音乐" in title_text
                or "伴奏" in title_text
            ):
                diagnosis.append("\n文件名或标题暗示可能是纯音乐")

        return "\n".join(diagnosis)
    except Exception as e:
        return f"诊断过程中出错: {e}"


def extract_lyrics(file_path):
    """查看嵌入歌词（mode 8 入口）。"""
    if not os.path.isfile(file_path):
        print(f"错误：文件未找到 - {file_path}")
        return
    ext = os.path.splitext(file_path)[1].lower()
    try:
        if ext == ".mp3":
            extract_mp3_lyrics(file_path)
        elif ext == ".flac":
            extract_flac_lyrics(file_path)
        else:
            print(f"不支持的文件格式: {ext}（仅支持 .mp3 和 .flac）")
    except Exception as e:
        print(f"读取歌词时发生错误: {e}")


def extract_mp3_lyrics(file_path):
    """查看 MP3 内嵌歌词 (USLT / SYLT)。"""
    audio = MP3(file_path, ID3=ID3)
    if audio.tags is None:
        print("该 MP3 文件没有 ID3 标签。")
        return

    lyrics_found = False
    for tag in audio.tags.values():
        if isinstance(tag, USLT):
            print("找到嵌入的非同步歌词（USLT）：")
            print(str(tag.text))
            lyrics_found = True
    for tag in audio.tags.values():
        if isinstance(tag, SYLT):
            print("找到嵌入的同步歌词（SYLT）：")
            try:
                for text, timestamp in tag.text:
                    if isinstance(timestamp, str):
                        try:
                            timestamp = int(float(timestamp) * 1000)
                        except ValueError:
                            timestamp = 0
                    elif not isinstance(timestamp, int):
                        timestamp = 0
                    total_seconds = timestamp // 1000
                    millis = timestamp % 1000
                    minutes = total_seconds // 60
                    seconds = total_seconds % 60
                    centis = millis // 10
                    print(f"[{minutes:02d}:{seconds:02d}.{centis:02d}] {text}")
            except Exception as parse_err:
                print(f"  解析 SYLT 歌词时出错: {parse_err}")
                print(f"  原始 SYLT 内容: {tag.text}")
            lyrics_found = True

    if not lyrics_found:
        print("未找到嵌入的歌词（USLT 或 SYLT 帧）。")


def extract_flac_lyrics(file_path):
    """查看 FLAC 内嵌歌词与全部字段。"""
    audio = FLAC(file_path)
    if not audio:
        print("无法读取 FLAC 文件或文件为空。")
        return

    print("FLAC 文件包含的所有字段及其内容：")
    for key in sorted(audio.keys()):
        values = audio[key]
        if len(values) == 1:
            print(f"  '{key}': {repr(values[0])}")
        else:
            print(f"  '{key}': [")
            for v in values:
                print(f"    {repr(v)}")
            print("  ]")
    print()

    lyric_fields = [
        "LYRICS",
        "UNSYNCEDLYRICS",
        "SYNCHRONIZEDLYRICS",
        "TEXT",
        "COMMENT",
        "DESCRIPTION",
    ]
    lyrics_found = False
    for field in lyric_fields:
        if field in audio:
            values = audio[field]
            if values:
                print(f"找到 FLAC 歌词字段 '{field}'：")
                for line in values:
                    print(line)
                lyrics_found = True
            else:
                print(f"FLAC 中存在字段 '{field}'，但内容为空。")

    if not lyrics_found:
        print(
            "未在 FLAC 文件中找到有效的歌词内容（检查了字段：LYRICS, UNSYNCEDLYRICS, SYNCHRONIZEDLYRICS, TEXT, COMMENT, DESCRIPTION）。"
        )


# ============================================================================
# mode 9: MP3/FLAC 模糊匹配与迁移
# ============================================================================


def normalize_for_comparison(name: str) -> str:
    """归一化文件名用于比较（小写、下划线/连字符→空格）。"""
    name = name.lower().strip()
    name = re.sub(r"[_\-]+", " ", name)
    name = " ".join(name.split())
    return name


def extract_flac_title(flac_filename: str) -> str:
    """从 FLAC 文件名提取标题（去除 ` - [...` 部分）。"""
    stem = Path(flac_filename).stem
    match = re.split(r"\s*-\s*\[", stem, maxsplit=1)
    if len(match) >= 2:
        return match[0].strip()
    return stem.strip()


def find_matching_tracks(mp3_folder, flac_folder, similarity_threshold=0.85):
    """在 MP3 与 FLAC 目录间模糊匹配同名曲目。"""
    mp3_files = []
    flac_files = []

    for file in os.listdir(mp3_folder):
        if file.lower().endswith(".mp3"):
            norm_name = normalize_for_comparison(Path(file).stem)
            mp3_files.append((norm_name, os.path.join(mp3_folder, file)))
    for file in os.listdir(flac_folder):
        if file.lower().endswith(".flac"):
            title_part = extract_flac_title(file)
            norm_name = normalize_for_comparison(title_part)
            flac_files.append((norm_name, os.path.join(flac_folder, file)))

    matches = []
    used_flac = set()
    for mp3_norm, mp3_path in mp3_files:
        best_match = None
        best_ratio = 0.0
        for flac_norm, flac_path in flac_files:
            if flac_path in used_flac:
                continue
            ratio = difflib.SequenceMatcher(None, mp3_norm, flac_norm).ratio()
            if ratio > best_ratio and ratio >= similarity_threshold:
                best_ratio = ratio
                best_match = (flac_norm, flac_path)
        if best_match:
            used_flac.add(best_match[1])
            matches.append((mp3_path, best_match[1], best_ratio))
    return matches


def perform_file_operations(matched_pairs, target_flac_folder):
    """执行文件操作：MP3 → 回收站，FLAC → 目标文件夹。"""
    os.makedirs(target_flac_folder, exist_ok=True)
    success_count = 0
    for mp3_path, flac_path, score in matched_pairs:
        try:
            send2trash(mp3_path)
            print(f"已将 MP3 移至回收站: {os.path.basename(mp3_path)}")
            flac_filename = os.path.basename(flac_path)
            dest_path = os.path.join(target_flac_folder, flac_filename)
            counter = 1
            base, ext = os.path.splitext(dest_path)
            while os.path.exists(dest_path):
                dest_path = f"{base}_{counter}{ext}"
                counter += 1
            os.rename(flac_path, dest_path)
            print(f"已移动 FLAC 至: {dest_path}")
            success_count += 1
        except Exception as e:
            print(
                f"操作失败 ({os.path.basename(mp3_path)} / {os.path.basename(flac_path)}): {e}"
            )
    print(f"\n成功处理 {success_count} 对文件。")


def MP3_FOLDER_Moveto_del_and_FLAC_FOLDER_Moveto_TARGET_FLAC_OUTPUT_FOLDER(
    mp3_folder, flac_folder, target_flac_output_folder, similarity_threshold=0.5
):
    """mode 9 入口：模糊匹配后确认迁移。"""
    matched_pairs = find_matching_tracks(mp3_folder, flac_folder, similarity_threshold)
    print(
        f"共找到 {len(matched_pairs)} 对模糊匹配的音乐文件（相似度 ≥ {similarity_threshold}）：\n"
    )
    for mp3_file, flac_file, score in matched_pairs:
        print(f"MP3 : {mp3_file}")
        print(f"FLAC: {flac_file}")
        print(f"相似度: {score:.3f}")
        print("-" * 60)

    if not matched_pairs:
        print("没有匹配项，无需操作。")
        exit(0)

    print(f"\n即将执行以下操作：")
    print(f"  - 将 {len(matched_pairs)} 个 MP3 文件移至 Windows 回收站")
    print(f"  - 将对应的 FLAC 文件移动到：{target_flac_output_folder}")
    user_input = input("\n是否继续？(输入 y/Y 确认，其他键取消): ").strip().lower()
    if user_input == "y":
        print("\n开始执行文件操作...\n")
        perform_file_operations(matched_pairs, target_flac_output_folder)
    else:
        print("\n用户取消操作。")


# ============================================================================
# 主入口
# ============================================================================


def main():
    """模式分发主入口 —— 所有配置统一读取 CONFIG，不再在入口内重复定义。"""
    cfg = CONFIG
    mode = cfg["mode"]

    # ======================== 路径解析 ========================
    paths = cfg["paths"]
    base_dir = Path(paths["base_dir"])
    download_dir = Path(paths["download_dir"])
    models_dir = Path(paths["models_dir"])

    work_dir = Path(paths["work_dir"]) if paths["work_dir"] else download_dir
    work_filename = paths["work_filename"]
    work_audio_format = paths["work_audio_format"]

    input_paths = [str(p) for p in paths["input_paths"]]

    compare_dir1 = (
        Path(paths["compare_dir1"])
        if paths["compare_dir1"]
        else base_dir / "音乐无损版"
    )
    compare_dir2 = (
        Path(paths["compare_dir2"])
        if paths["compare_dir2"]
        else base_dir / "音乐无损版" / "audio_with_lyrics"
    )

    check_dir = (
        Path(paths["check_dir"])
        if paths["check_dir"]
        else base_dir / "音乐补充（非无损）"
    )

    lyrics_file = (
        Path(paths["lyrics_file"])
        if paths["lyrics_file"]
        else base_dir / "audio_with_romaji" / "梦与星海之间 - ['司南'].flac"
    )

    mp3_folder = (
        Path(paths["mp3_folder"])
        if paths["mp3_folder"]
        else base_dir / "音乐补充（非无损）"
    )
    flac_folder = (
        Path(paths["flac_folder"])
        if paths["flac_folder"]
        else base_dir / "音乐补充（非无损）_HQ"
    )
    flac_output_folder = (
        Path(paths["flac_output_folder"])
        if paths["flac_output_folder"]
        else base_dir / "已匹配的无损音乐"
    )
    match_similarity_threshold = paths["match_similarity_threshold"]

    # ======================== 模型配置 ========================
    # 仅 mode 1/2/7 会用到 GPU / torch；其余模式是纯文件操作，不初始化 GPU。
    if mode in (1, 2, 7):
        setup_multi_gpu(cfg["gpu"])

    processing = cfg["processing"]
    vad_model_path = processing["vad_model_path"]
    local_model_dir = processing["local_model_dir"]
    whisper_model_size = processing["whisper_model_size"]
    translation_mode = processing["translation_mode"]
    force_reprocess_lyrics = processing.get("force_reprocess_lyrics", False)
    manual_language = processing.get("manual_language", None)
    manual_is_instrumental = processing.get("manual_is_instrumental", None)
    romaji_only = processing.get("romaji_only", False)
    llm_api_config = cfg["api"]["llm"]
    cover_config = cfg["cover"]

    # ======================== 模式分发 ========================
    if mode == 1:
        mp4_to_mp3(diction=str(work_dir), file=work_filename)
    elif mode == 2:
        process_files_and_folders(
            input_paths=input_paths,
            whisper_model_size=whisper_model_size,
            local_model_dir=local_model_dir,
            translation_mode=translation_mode,
            vad_model_path=None,
            llm_api_config=llm_api_config,
            cover_config=cover_config,
            force_reprocess=force_reprocess_lyrics,
            manual_language=manual_language,
            manual_is_instrumental=manual_is_instrumental,
            romaji_only=romaji_only,
        )
    elif mode == 3:
        verify_file(diction=str(work_dir), file=work_filename, format=work_audio_format)
    elif mode == 4:
        add_sound_and_view(diction=str(work_dir), file=work_filename)
    elif mode == 5:
        compare_directories_and_analyze(dir1=str(compare_dir1), dir2=str(compare_dir2))
    elif mode == 6:
        check_music_files_comprehensive(str(check_dir))
    elif mode == 7:
        process_files_and_folders_romaji(input_paths=input_paths)
    elif mode == 8:
        extract_lyrics(str(lyrics_file))
    elif mode == 9:
        MP3_FOLDER_Moveto_del_and_FLAC_FOLDER_Moveto_TARGET_FLAC_OUTPUT_FOLDER(
            mp3_folder=str(mp3_folder),
            flac_folder=str(flac_folder),
            target_flac_output_folder=str(flac_output_folder),
            similarity_threshold=match_similarity_threshold,
        )


if __name__ == "__main__":
    main()
