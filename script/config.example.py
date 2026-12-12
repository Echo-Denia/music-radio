# -*- coding: utf-8 -*-
"""
music_processor.py 的脱敏配置模板（可安全提交到版本库）。

这是 config.py 的脱敏样板：所有敏感信息（本机绝对路径、真实 API Key、
个人信息）均已替换为占位符或空值，其余结构与真实 config.py 完全一致。

使用方式：
  1. 克隆/新建环境后，复制本模板为真实配置：
         copy config.example.py config.py
     （Windows PowerShell 也可用：Copy-Item config.example.py config.py）
  2. 打开 config.py，按自身环境填写占位符，例如：
         "api_key": 填入你本地代理的 LLM API Key；
         "base_dir": 填你的音乐根目录；
         "models_dir": 填你的模型目录。
  3. config.py 已被 .gitignore 排除，不会被 git 提交；本模板则始终提交。
  4. 只有 config.py 会被 music_processor.py 导入（`from config import CONFIG`），
     本模板文件本身不会被主脚本直接读取，仅作为复制来源与说明文档。
  5. 修改配置后重新运行 music_processor.py 即可生效，无需改动主脚本。
"""

# 所有可调参数统一收在此处：模式、路径、GPU、VAD、Demucs、翻译/Whisper 模型、
# API、封面等。main() 入口和各功能模块均从这里读取，不再在代码中重复定义。
CONFIG = {
    # ---- 模式选择 ----
    # 1: 视频转音频       2: 处理歌词       3: 验证文件完整性
    # 4: 合并音视频       5: 比较两目录差异 6: 音乐文件完整性检测
    # 7: 日语歌词转罗马音 8: 查看嵌入歌词
    # 9: 旧 MP3 匹配新 FLAC → MP3 回收站 / FLAC 迁移
    "mode": 2,
    # ---- 路径配置 ----
    "paths": {
        # 基础目录（占位符：请替换为你的真实目录）
        "base_dir": r"<你的音乐根目录>",  # TODO: 替换为你的音乐根目录
        "download_dir": r"<你的下载目录>",  # TODO: 替换为你的下载目录
        "models_dir": r"<你的模型目录>",  # TODO: 替换为你的模型目录
        # mode 1/3/4: 工作目录与文件名
        "work_dir": None,  # None 时回退到 download_dir
        "work_filename": "",
        "work_audio_format": "mp3",
        # mode 2/7: 输入路径列表（文件或文件夹）
        "input_paths": [
            r"<你的音乐输入目录>",  # TODO: 替换为你的输入目录
        ],
        # mode 5: 目录比较
        "compare_dir1": None,  # None 时回退到 base_dir/音乐无损版
        "compare_dir2": None,  # None 时回退到 base_dir/音乐无损版/audio_with_lyrics
        # mode 6: 音乐文件检测目录
        "check_dir": None,  # None 时回退到 base_dir/音乐补充（非无损）
        # mode 8: 查看歌词的文件路径
        "lyrics_file": None,  # None 时回退到 base_dir/audio_with_romaji/梦与星海之间 - ['司南'].flac；也可填具体文件绝对路径
        # mode 9: MP3/FLAC 匹配与迁移
        "mp3_folder": None,  # None 时回退到 base_dir/音乐补充（非无损）
        "flac_folder": None,  # None 时回退到 base_dir/音乐补充（非无损）_HQ
        "flac_output_folder": None,  # None 时回退到 base_dir/已匹配的无损音乐
        "match_similarity_threshold": 0.5,
    },
    # ---- 多 GPU ----
    "gpu": {
        "enabled": True,      # 是否启用多 GPU；无 GPU 环境会自动回退 CPU
        "strategy": "auto",   # "auto" / "data_parallel"
        "gpu_ids": "all",     # "all" 或具体列表，如 [0, 1]
        "chunk_size": 4,
    },
    # ---- VAD 模型 ----
    "vad": {
        "local_path": r"<你的 pyannote segmentation 模型目录>",  # TODO: 替换为真实目录
        "hf_mirror": "https://hf-mirror.com",
        "model_name": "pyannote/segmentation",
    },
    # ---- Demucs 人声分离 ----
    "demucs": {
        "enabled": True,
        "model": "htdemucs_ft",
        "device": "cuda",      # "cuda" / "cpu"
        "segment": None,
        "shifts": 5,
        "cleanup_temp": True,
        "local_repo": r"<你的 demucs 模型目录>",  # TODO: 替换为真实目录
        "hf_endpoint": "https://hf-mirror.com",
    },
    # ---- 翻译模型 ----
    "translation_models": {
        "NLLB-200-3.3B": {
            "is_nllb": True,
            "lang_mapping": {
                "ja": "jpn_Jpan",
                "en": "eng_Latn",
                "ko": "kor_Hang",
                "zh": "zho_Hans",
            },
            "tgt_lang": "zho_Hans",
            "chunk_size": 200,
        },
        "M2M100_418M": {
            "is_nllb": False,
            "lang_mapping": {"ja": "ja", "en": "en", "ko": "ko", "zh": "zh"},
            "tgt_lang": "zh",
            "chunk_size": 500,
        },
    },
    # ---- Whisper 模型 ----
    "whisper_models": {
        "tiny": "最快但精度最低",
        "base": "平衡速度和精度",
        "small": "较好的精度，速度适中",
        "medium": "高精度，速度较慢",
        "large": "最高精度但最慢",
        "large-v1": "Large模型的第一版",
        "large-v2": "Large模型的改进版",
        "large-v3": "Large模型的最新版",
    },
    # ---- 处理设置 ----
    "processing": {
        "vad_model_path": r"<你的 pyannote segmentation 模型目录>",  # TODO: 替换为真实目录
        "local_model_dir": r"<你的 NLLB-200-3.3B 翻译模型目录>",      # TODO: 替换为真实目录
        "whisper_model_size": "large-v3",
        "enable_vad": True,
        "translation_mode": "llm",  # "llm" / "line_by_line" / "context"
        "force_reprocess_lyrics": False,  # True 时强制重新识别+翻译，忽略已有歌词
        "manual_language": None,  # 手动指定语言 ("zh"/"ja"/"ko"/"en")，None=自动
        "manual_is_instrumental": None,  # True=纯音乐, False=有歌词, None=自动
        "enable_trilingual": True,  # 日语歌输出三语(日文/罗马音/中文)
        "romaji_only": True,  # True 时仅对已有歌词补罗马音，不转录、不翻译
    },
    # ---- LLM 翻译 API（OpenAI 兼容，endpoint 可自由替换）----
    "api": {
        "llm": {
            "api_key": "",  # TODO: 填入你的 LLM API Key（敏感信息，勿提交真实值）
            # 任意 OpenAI 兼容的 /v1/chat/completions 端点均可：
            # 例如 https://api.openai.com/v1/chat/completions，
            # 或你本地/自建网关的等效地址。脱敏版不再写死任何具体端点。
            "endpoint": "https://api.openai.com/v1/chat/completions",  # TODO: 替换为你的 OpenAI 兼容端点
            "provider": "",  # 仅本地透传网关需要，用于显式路由；直连 OpenAI 等时留空即可
            "model": "gpt-4o-mini",  # TODO: 替换为你所用模型名（如 gpt-4o-mini / 本地网关的模型名）
            "prompt": (
                "你是一个逐行歌词翻译器。你的唯一任务是把用户输入的歌词逐行翻译成简体中文。\n"
                "必须严格遵守以下规则：\n"
                "1. 输入每一行格式为 `[时间戳]日文歌词`，你就在输出中输出 `[相同时间戳]中文译文`，一一对应。\n"
                "2. 输入多少行，你必须输出多少行，一行对一行，绝不增加、删除、合并或拆分任何一行。\n"
                "3. 时间戳必须原样照抄，不许改动、丢失或打乱顺序。\n"
                "4. 联系整首歌的意境翻译，保持歌词的韵律感与情感，符合中文习惯，自然流畅。\n"
                "5. 只输出逐行译文，禁止输出任何解释、问候、提问或额外文字。\n"
            ),
            "response_format": None,
            "timeout": 300,
            "max_tokens": 8000,
            "temperature": 0.7,
        },
        # ---- Whisper 转录 API（OpenAI 兼容 /audio/transcriptions 端点，复用 llm.api_key）----
        "whisper": {
            "enabled": True,  # True 时用远端 Whisper 作为最终转录（失败回退本地）
            "compare_quality": True,  # True 时同时跑本地+API 对比质量（首次验证用）
            "enable_fusion": True,  # True 时用 LLM 融合 local+远端 两份转录并纠错，产出最准歌词
            "api_key": None,  # None 时复用 api.llm.api_key
            # 任意 OpenAI 兼容的 /v1/audio/transcriptions 端点均可：
            # 例如 https://api.openai.com/v1/audio/transcriptions（或 Groq 等兼容端点）。
            "endpoint": "https://api.openai.com/v1/audio/transcriptions",  # TODO: 替换为你的转录端点
            "provider": "",  # 仅本地透传网关需要；直连时留空
            "model": "whisper-1",  # TODO: 替换为你所用模型名（如 whisper-1 / whisper-large-v3-turbo）
            "response_format": "verbose_json",
            "temperature": 0.0,
            "timeout": 600,
            "prompt": "",
        },
    },
    # ---- 封面 ----
    "cover": {
        "enabled": True,
        "replace_existing": False,
        "supported_formats": [".jpg", ".jpeg", ".png", ".bmp", ".webp"],
    },
    # ---- 支持处理的音频扩展名 ----
    "audio_extensions": (".mp3", ".flac", ".wav", ".m4a", ".aac", ".ogg", ".wma"),
}
