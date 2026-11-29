import * as path from 'path';
import * as vscode from 'vscode';
import {
    PlaybackSignals,
    PlayPreferenceLevel,
    PlayPreferenceRule,
    PlayPreferenceSnapshot,
    RandomMode,
    Track,
    TrackWeightView,
} from './types';

const RULE_STORAGE_KEY = 'music-radio.playPreferences.v1';
const SIGNAL_STORAGE_KEY = 'music-radio.playSignals.v1';

interface LevelDefinition {
    level: PlayPreferenceLevel;
    label: string;
    multiplier: number;
}

const LEVEL_DEFINITIONS: LevelDefinition[] = [
    { level: 'minimal', label: 'Minimal (tiny chance)', multiplier: 0.0001 },
    { level: 'veryLow', label: 'Very low', multiplier: 0.05 },
    { level: 'low', label: 'Low', multiplier: 0.2 },
    { level: 'slightlyLow', label: 'Slightly low', multiplier: 0.5 },
    { level: 'normal', label: 'Normal (same)', multiplier: 1 },
    { level: 'slightlyHigh', label: 'Slightly high', multiplier: 2 },
    { level: 'high', label: 'High', multiplier: 4 },
    { level: 'veryHigh', label: 'Very high', multiplier: 8 },
    { level: 'extremeHigh', label: 'Extreme high', multiplier: 16 },
    { level: 'custom', label: 'Custom multiplier', multiplier: 1 },
];

const LEVEL_MAP = new Map(LEVEL_DEFINITIONS.map(d => [d.level, d]));
const STEP_LEVELS: PlayPreferenceLevel[] = LEVEL_DEFINITIONS
    .filter(d => d.level !== 'custom')
    .map(d => d.level);

export function normalizeTrackKey(filePath: string): string {
    const resolved = path.resolve(filePath).replace(/\\/g, '/');
    return process.platform === 'win32' ? resolved.toLowerCase() : resolved;
}

export function getPreferenceLevels(): Array<{ level: PlayPreferenceLevel; label: string; multiplier: number }> {
    return LEVEL_DEFINITIONS.map(d => ({ level: d.level, label: d.label, multiplier: d.multiplier }));
}

export function stepPreferenceLevel(level: PlayPreferenceLevel, direction: 1 | -1): PlayPreferenceLevel {
    if (level === 'custom') {
        return direction > 0 ? 'slightlyHigh' : 'slightlyLow';
    }
    const idx = STEP_LEVELS.indexOf(level);
    if (idx < 0) { return 'normal'; }
    const next = idx + direction;
    if (next < 0) { return STEP_LEVELS[0]; }
    if (next >= STEP_LEVELS.length) { return STEP_LEVELS[STEP_LEVELS.length - 1]; }
    return STEP_LEVELS[next];
}

interface StoredRuleData {
    version: 1;
    rules: PlayPreferenceRule[];
}

interface StoredSignalData {
    version: 1;
    signals: Record<string, PlaybackSignals>;
}

export class PlayPreferenceStore {
    private _rules = new Map<string, PlayPreferenceRule>();
    private _signals = new Map<string, PlaybackSignals>();
    private _revision = 1;
    private _loaded = false;
    private _ruleSaveTimer: ReturnType<typeof setTimeout> | null = null;
    private _signalSaveTimer: ReturnType<typeof setTimeout> | null = null;

    constructor(private context: vscode.ExtensionContext) {
        this.load();
    }

    get revision(): number { return this._revision; }

    private load(): void {
        if (this._loaded) { return; }
        this._loaded = true;

        const storedRules = this.context.globalState.get<StoredRuleData>(RULE_STORAGE_KEY);
        if (storedRules && Array.isArray(storedRules.rules)) {
            for (const rule of storedRules.rules) {
                if (!rule || !rule.filePath) { continue; }
                const level = LEVEL_MAP.has(rule.level) ? rule.level : 'normal';
                const definition = LEVEL_MAP.get(level)!;
                const multiplier = level === 'custom' && rule.multiplier > 0
                    ? rule.multiplier
                    : definition.multiplier;
                this._rules.set(normalizeTrackKey(rule.filePath), {
                    ...rule,
                    level,
                    multiplier,
                    manualLocked: rule.manualLocked !== false,
                });
            }
        }

        const storedSignals = this.context.globalState.get<StoredSignalData>(SIGNAL_STORAGE_KEY);
        if (storedSignals && storedSignals.signals) {
            for (const [key, signal] of Object.entries(storedSignals.signals)) {
                if (!signal) { continue; }
                this._signals.set(key, {
                    playCount: Math.max(0, signal.playCount || 0),
                    completeCount: Math.max(0, signal.completeCount || 0),
                    skipCount: Math.max(0, signal.skipCount || 0),
                    lastPlayedAt: Math.max(0, signal.lastPlayedAt || 0),
                    updatedAt: Math.max(0, signal.updatedAt || 0),
                });
            }
        }
    }

    private _bumpRevision(): void {
        this._revision++;
        if (this._revision > 1_000_000_000) { this._revision = 1; }
    }

    private _scheduleRuleSave(): void {
        if (this._ruleSaveTimer) { clearTimeout(this._ruleSaveTimer); }
        this._ruleSaveTimer = setTimeout(() => {
            this._ruleSaveTimer = null;
            this._saveRules();
        }, 150);
    }

    private _scheduleSignalSave(): void {
        if (this._signalSaveTimer) { clearTimeout(this._signalSaveTimer); }
        this._signalSaveTimer = setTimeout(() => {
            this._signalSaveTimer = null;
            this._saveSignals();
        }, 300);
    }

    private _saveRules(): void {
        const data: StoredRuleData = { version: 1, rules: [...this._rules.values()] };
        void this.context.globalState.update(RULE_STORAGE_KEY, data);
    }

    private _saveSignals(): void {
        const signals: Record<string, PlaybackSignals> = {};
        for (const [key, value] of this._signals) { signals[key] = value; }
        const data: StoredSignalData = { version: 1, signals };
        void this.context.globalState.update(SIGNAL_STORAGE_KEY, data);
    }

    getRule(filePath: string): PlayPreferenceRule | undefined {
        return this._rules.get(normalizeTrackKey(filePath));
    }

    getAllRules(): PlayPreferenceRule[] {
        return [...this._rules.values()];
    }

    setLevel(filePath: string, level: PlayPreferenceLevel, customMultiplier?: number): PlayPreferenceRule {
        const key = normalizeTrackKey(filePath);
        const definition = LEVEL_MAP.get(level) || LEVEL_MAP.get('normal')!;
        let multiplier = definition.multiplier;
        if (level === 'custom') {
            const requested = Number(customMultiplier);
            multiplier = Number.isFinite(requested) && requested > 0 ? requested : 1;
        }
        const now = Date.now();
        const existing = this._rules.get(key);
        const rule: PlayPreferenceRule = {
            filePath,
            level,
            multiplier,
            manualLocked: existing ? existing.manualLocked : true,
            createdAt: existing?.createdAt || now,
            updatedAt: now,
        };
        this._rules.set(key, rule);
        this._bumpRevision();
        this._scheduleRuleSave();
        return rule;
    }

    setLevels(filePaths: string[], level: PlayPreferenceLevel, customMultiplier?: number): void {
        for (const filePath of filePaths) {
            this.setLevel(filePath, level, customMultiplier);
        }
    }

    reset(filePath: string): boolean {
        const removed = this._rules.delete(normalizeTrackKey(filePath));
        if (removed) {
            this._bumpRevision();
            this._scheduleRuleSave();
        }
        return removed;
    }

    setManualLock(filePath: string, locked: boolean): void {
        const rule = this._rules.get(normalizeTrackKey(filePath));
        if (!rule || rule.manualLocked === locked) { return; }
        rule.manualLocked = locked;
        rule.updatedAt = Date.now();
        this._bumpRevision();
        this._scheduleRuleSave();
    }

    clearAll(): void {
        if (this._rules.size === 0) { return; }
        this._rules.clear();
        this._bumpRevision();
        this._scheduleRuleSave();
    }

    clearSignals(): void {
        if (this._signals.size === 0) { return; }
        this._signals.clear();
        this._bumpRevision();
        this._scheduleSignalSave();
    }

    recordSignal(filePath: string, event: 'play' | 'complete' | 'skip'): void {
        const key = normalizeTrackKey(filePath);
        const now = Date.now();
        const signal: PlaybackSignals = this._signals.get(key) || {
            playCount: 0,
            completeCount: 0,
            skipCount: 0,
            lastPlayedAt: 0,
            updatedAt: now,
        };

        if (event === 'play') {
            signal.playCount++;
            signal.lastPlayedAt = now;
        } else if (event === 'complete') {
            signal.completeCount++;
        } else {
            signal.skipCount++;
        }
        signal.updatedAt = now;
        this._signals.set(key, signal);
        this._bumpRevision();
        this._scheduleSignalSave();
    }

    private _recommendationFactor(key: string): number {
        const signal = this._signals.get(key);
        if (!signal || signal.playCount === 0) {
            return 1.1;
        }

        const plays = Math.max(1, signal.playCount);
        const completeRate = signal.completeCount / plays;
        const skipRate = signal.skipCount / plays;
        let factor = 1 + 0.25 * (completeRate - 0.5) - 0.4 * Math.max(0, skipRate - 0.3);

        const age = Date.now() - signal.lastPlayedAt;
        if (age > 0 && age < 30 * 60 * 1000) {
            factor *= 0.7;
        }
        if (plays >= 10) {
            factor *= 0.95;
        }

        return Math.max(0.5, Math.min(1.5, factor));
    }

    getManualMultiplier(filePath: string): number {
        const rule = this.getRule(filePath);
        if (!rule) { return 1; }
        return rule.multiplier > 0 ? rule.multiplier : 1;
    }

    private _buildTrackView(
        track: Track,
        currentKey: string,
        randomMode: RandomMode,
        recommendationsEnabled: boolean,
        totalWeight: number,
    ): TrackWeightView {
        const key = normalizeTrackKey(track.filePath);
        const rule = this._rules.get(key);
        const multiplier = rule ? rule.multiplier : 1;
        const allowRecommendation = recommendationsEnabled && (!rule || !rule.manualLocked);
        const recommendationFactor = allowRecommendation ? this._recommendationFactor(key) : 1;
        const effectiveWeight = randomMode === 'uniform'
            ? 1
            : Math.max(0, multiplier * recommendationFactor);
        const probability = currentKey === key || totalWeight <= 0
            ? 0
            : effectiveWeight / totalWeight;

        return {
            level: rule?.level || 'normal',
            multiplier,
            effectiveWeight,
            probability,
            recommendationFactor,
            manual: !!rule,
            filePath: track.filePath,
        };
    }

    buildSnapshot(
        tracks: Track[],
        currentFilePath: string | undefined,
        randomMode: RandomMode,
        recommendationsEnabled: boolean,
    ): PlayPreferenceSnapshot {
        const currentKey = currentFilePath ? normalizeTrackKey(currentFilePath) : '';
        const candidates = tracks.filter(t => normalizeTrackKey(t.filePath) !== currentKey);
        let totalWeight = 0;

        if (randomMode === 'uniform') {
            totalWeight = candidates.length;
        } else {
            for (const track of candidates) {
                const key = normalizeTrackKey(track.filePath);
                const rule = this._rules.get(key);
                const multiplier = rule ? rule.multiplier : 1;
                const allowRecommendation = recommendationsEnabled && (!rule || !rule.manualLocked);
                const recFactor = allowRecommendation ? this._recommendationFactor(key) : 1;
                totalWeight += Math.max(0, multiplier * recFactor);
            }
        }

        const views: Record<string, TrackWeightView> = {};
        let current: TrackWeightView | null = null;
        for (const track of tracks) {
            const view = this._buildTrackView(
                track,
                currentKey,
                randomMode,
                recommendationsEnabled,
                totalWeight,
            );
            views[track.id] = view;
            if (currentKey && normalizeTrackKey(track.filePath) === currentKey) {
                current = view;
            }
        }

        const playlistKeys = new Set(tracks.map(t => normalizeTrackKey(t.filePath)));
        const orphans = [...this._rules.values()]
            .filter(rule => !playlistKeys.has(normalizeTrackKey(rule.filePath)))
            .sort((a, b) => b.updatedAt - a.updatedAt);

        return {
            revision: this._revision,
            randomMode,
            recommendationsEnabled,
            totalWeight,
            current,
            tracks: views,
            orphans,
            levels: getPreferenceLevels(),
        };
    }

    pickWeightedIndex(
        tracks: Track[],
        currentFilePath: string | undefined,
        randomMode: RandomMode,
        recommendationsEnabled: boolean,
    ): number {
        if (tracks.length === 0) { return -1; }
        if (tracks.length === 1) { return 0; }

        const currentKey = currentFilePath ? normalizeTrackKey(currentFilePath) : '';
        const candidates: Array<{ index: number; weight: number }> = [];
        let total = 0;

        tracks.forEach((track, index) => {
            const key = normalizeTrackKey(track.filePath);
            if (key === currentKey) { return; }

            let weight = 1;
            if (randomMode === 'weighted') {
                const rule = this._rules.get(key);
                const multiplier = rule ? rule.multiplier : 1;
                const allowRecommendation = recommendationsEnabled && (!rule || !rule.manualLocked);
                const recFactor = allowRecommendation ? this._recommendationFactor(key) : 1;
                weight = Math.max(0, multiplier * recFactor);
            }
            candidates.push({ index, weight });
            total += weight;
        });

        if (candidates.length === 0) { return 0; }

        if (randomMode === 'uniform' || total <= 0) {
            return candidates[Math.floor(Math.random() * candidates.length)].index;
        }

        let r = Math.random() * total;
        for (const candidate of candidates) {
            r -= candidate.weight;
            if (r < 0) { return candidate.index; }
        }
        return candidates[candidates.length - 1].index;
    }

    purgeStale(tracks: Track[]): number {
        const validKeys = new Set(tracks.map(t => normalizeTrackKey(t.filePath)));
        let removed = 0;
        for (const key of [...this._rules.keys()]) {
            if (!validKeys.has(key)) {
                this._rules.delete(key);
                removed++;
            }
        }
        for (const key of [...this._signals.keys()]) {
            if (!validKeys.has(key)) {
                this._signals.delete(key);
            }
        }
        if (removed > 0) {
            this._bumpRevision();
            this._scheduleRuleSave();
            this._scheduleSignalSave();
        }
        return removed;
    }

    exportJson(): string {
        return JSON.stringify({
            schemaVersion: 1,
            exportedAt: new Date().toISOString(),
            rules: [...this._rules.values()],
        }, null, 2);
    }

    importJson(json: string): number {
        const parsed = JSON.parse(json);
        const rules = parsed && Array.isArray(parsed.rules) ? parsed.rules : [];
        let imported = 0;
        for (const raw of rules) {
            if (!raw || typeof raw.filePath !== 'string' || !raw.filePath) { continue; }
            const level: PlayPreferenceLevel = LEVEL_MAP.has(raw.level) ? raw.level : 'normal';
            const definition = LEVEL_MAP.get(level)!;
            const multiplier = level === 'custom' && Number(raw.multiplier) > 0
                ? Number(raw.multiplier)
                : definition.multiplier;
            this._rules.set(normalizeTrackKey(raw.filePath), {
                filePath: raw.filePath,
                level,
                multiplier,
                manualLocked: raw.manualLocked !== false,
                createdAt: Number(raw.createdAt) || Date.now(),
                updatedAt: Number(raw.updatedAt) || Date.now(),
            });
            imported++;
        }
        if (imported > 0) {
            this._bumpRevision();
            this._scheduleRuleSave();
        }
        return imported;
    }

    dispose(): void {
        if (this._ruleSaveTimer) {
            clearTimeout(this._ruleSaveTimer);
            this._ruleSaveTimer = null;
        }
        if (this._signalSaveTimer) {
            clearTimeout(this._signalSaveTimer);
            this._signalSaveTimer = null;
        }
        this._saveRules();
        this._saveSignals();
    }
}
