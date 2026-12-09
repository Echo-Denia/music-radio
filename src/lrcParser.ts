import { Lyrics, LyricsLine } from './types';

function isLikelyRomaji(text: string): boolean {
    const t = text.trim();
    if (!t) { return false; }
    // 罗马音特征：以拉丁字母为主，允许少量假名注音，但不应以 CJK 文字为主体
    const cjk = /[\u4e00-\u9fff\uac00-\ud7af]/.test(t);   // 汉字/韩文 → 排除
    if (cjk) { return false; }
    const latinCount = (t.match(/[a-zA-Z]/g) || []).length;
    const kanaCount = (t.match(/[\u3040-\u309f\u30a0-\u30ff]/g) || []).length;
    // 拉丁字母明显多于假名（如 pykakasi 输出，或带少量假名注音的罗马音）
    return latinCount > 0 && latinCount >= kanaCount;
}

// 判断原文行是否为日语（含假名），只有日语原文才有罗马音
function isJapaneseOriginal(text: string): boolean {
    return /[\u3040-\u309f\u30a0-\u30ff]/.test(text);
}

export function parseLrc(lrcText: string): Lyrics {
    let text = lrcText;

    const prefixPatterns = ['原歌词:', '原歌词：', 'Original Lyrics:', 'Lyrics:'];
    for (const prefix of prefixPatterns) {
        if (text.startsWith(prefix)) {
            text = text.substring(prefix.length);
            break;
        }
    }
    text = text.trim();

    const lines: LyricsLine[] = [];
    const rawLines = text.split('\n');
    let lastTimestampedLine: LyricsLine | null = null;
    // 跟踪当前时间戳行下已挂接的无时间戳续行，用于识别三语结构
    let pendingContinuationCount = 0;

    for (const line of rawLines) {
        const timeRegex = /\[(\d{1,2}):(\d{2})([.:]\d{1,3})?\]/g;
        const times: number[] = [];
        let match: RegExpExecArray | null;

        while ((match = timeRegex.exec(line)) !== null) {
            const min = parseInt(match[1], 10);
            const sec = parseInt(match[2], 10);
            let ms = 0;
            if (match[3]) {
                const raw = match[3].slice(1);
                ms = parseInt(raw.padEnd(3, '0').slice(0, 3), 10);
            }
            times.push(min * 60 + sec + ms / 1000);
        }

        const textPart = line.replace(/\[\d{1,2}:\d{2}([.:]\d{1,3})?\]/g, '').trim();

        if (times.length > 0 && textPart.length > 0) {
            for (const time of times) {
                const newLine: LyricsLine = { time, text: textPart };
                lines.push(newLine);
                lastTimestampedLine = newLine;
            }
            pendingContinuationCount = 0;
        } else if (times.length === 0 && textPart.length > 0 && lastTimestampedLine) {
            // 无时间戳续行：三语结构为 原文 → 罗马音 → 译文
            // 仅当原文是日语（含假名）时才识别罗马音，避免英文翻译被误判为罗马音
            const isJp = isJapaneseOriginal(lastTimestampedLine.text);
            if (pendingContinuationCount === 0 && !lastTimestampedLine.romaji && !lastTimestampedLine.translation && isJp && isLikelyRomaji(textPart)) {
                lastTimestampedLine.romaji = textPart;
            } else if (pendingContinuationCount === 0 && !lastTimestampedLine.romaji && !lastTimestampedLine.translation) {
                lastTimestampedLine.translation = textPart;
            } else if (pendingContinuationCount === 0 && lastTimestampedLine.romaji && !lastTimestampedLine.translation) {
                lastTimestampedLine.translation = textPart;
            } else if (!lastTimestampedLine.translation) {
                lastTimestampedLine.translation = textPart;
            }
            pendingContinuationCount++;
        }
    }

    lines.sort((a, b) => a.time - b.time);

    return {
        type: lines.length > 0 ? 'synced' : 'unsynced',
        lines,
        rawText: lrcText,
    };
}

export function parseLrcWithTranslation(originalLrc: string, translationLrc: string): Lyrics {
    const original = parseLrc(originalLrc);
    const translation = parseLrc(translationLrc);

    if (original.type === 'synced' && translation.type === 'synced') {
        const transMap = new Map<number, string>();
        for (const line of translation.lines) {
            const key = Math.round(line.time * 10);
            transMap.set(key, line.text);
        }

        for (const line of original.lines) {
            const key = Math.round(line.time * 10);
            const trans = transMap.get(key);
            if (trans) {
                line.translation = trans;
            }
        }
    }

    return original;
}

export function mergeLyricsWithTranslation(lyrics: Lyrics, translationLrc: string): Lyrics {
    const translation = parseLrc(translationLrc);
    if (translation.type !== 'synced') {
        if (lyrics.type === 'unsynced' && translation.type === 'unsynced') {
            const mergedLines = lyrics.lines.map((line, i) => {
                if (i < translation.lines.length) {
                    return { ...line, translation: translation.lines[i].text };
                }
                return line;
            });
            return { ...lyrics, lines: mergedLines };
        }
        return lyrics;
    }

    const transMap = new Map<number, string>();
    for (const line of translation.lines) {
        const key = Math.round(line.time * 10);
        transMap.set(key, line.text);
    }

    const mergedLines = lyrics.lines.map(line => {
        const key = Math.round(line.time * 10);
        const trans = transMap.get(key);
        return trans ? { ...line, translation: trans } : line;
    });

    return { ...lyrics, lines: mergedLines };
}