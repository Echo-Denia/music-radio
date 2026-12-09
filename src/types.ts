export interface Track {
    id: string;
    filePath: string;
    title: string;
    artist: string;
    album: string;
    duration: number;
    albumArt?: string;
    fileName: string;
    format?: string;
    sampleRate?: number;
    bitDepth?: number;
    bitrate?: number;
    fileSize?: number;
    dateAdded?: number;
    dateModified?: number;
}

export interface LyricsLine {
    time: number;
    text: string;
    romaji?: string;
    translation?: string;
}

export interface Lyrics {
    type: 'synced' | 'unsynced';
    lines: LyricsLine[];
    rawText?: string;
}

export type RepeatMode = 'none' | 'all' | 'one';

export type RandomMode = 'uniform' | 'weighted';

export type PlayPreferenceLevel =
    | 'minimal'
    | 'veryLow'
    | 'low'
    | 'slightlyLow'
    | 'normal'
    | 'slightlyHigh'
    | 'high'
    | 'veryHigh'
    | 'extremeHigh'
    | 'custom';

export interface PlayPreferenceRule {
    filePath: string;
    level: PlayPreferenceLevel;
    multiplier: number;
    manualLocked: boolean;
    createdAt: number;
    updatedAt: number;
}

export interface PlaybackSignals {
    playCount: number;
    completeCount: number;
    skipCount: number;
    lastPlayedAt: number;
    updatedAt: number;
}

export interface TrackWeightView {
    level: PlayPreferenceLevel;
    multiplier: number;
    effectiveWeight: number;
    probability: number;
    recommendationFactor: number;
    manual: boolean;
    filePath: string;
}

export interface PlayPreferenceSnapshot {
    revision: number;
    randomMode: RandomMode;
    recommendationsEnabled: boolean;
    totalWeight: number;
    current: TrackWeightView | null;
    tracks: Record<string, TrackWeightView>;
    orphans: PlayPreferenceRule[];
    levels: Array<{ level: PlayPreferenceLevel; label: string; multiplier: number }>;
}

export interface PlayerState {
    currentTrack: Track | null;
    isPlaying: boolean;
    currentTime: number;
    duration: number;
    volume: number;
    shuffle: boolean;
    repeat: RepeatMode;
    playlist: Track[];
    queue: Track[];
    history: Track[];
    randomMode?: RandomMode;
    recommendationsEnabled?: boolean;
    preferences?: PlayPreferenceSnapshot;
}

export interface MusicFolder {
    name: string;
    path: string;
}

export const SUPPORTED_EXTENSIONS = ['mp3', 'flac', 'wav', 'ogg', 'm4a', 'aac', 'wma', 'opus', 'mp4'];