'use strict';

/**
 * Music Radio — MCP server (standard Model Context Protocol, stdio transport).
 *
 * This is a self-contained Node.js script with no external dependencies. It is
 * spawned by VS Code (via an McpServerDefinition) and bridges the MCP protocol
 * to the Music Radio extension's local HTTP audio server, so any MCP-compatible
 * client (VS Code Copilot, Copilot CLI, etc.) can control playback and query the
 * music library.
 *
 * Transport framing: supports both newline-delimited JSON (JSONL) and the legacy
 * `Content-Length: N` header framing, so it works across MCP client versions.
 */

const http = require('http');
const fs = require('fs');
const os = require('os');
const path = require('path');

const SERVER_NAME = 'music-radio';
const SERVER_VERSION = '0.6.0';

// ---------------------------------------------------------------------------
// Audio server discovery (the extension writes its port to <tmp>/music-radio-port)
// ---------------------------------------------------------------------------

function getPortFilePath() {
    return path.join(os.tmpdir(), 'music-radio-port');
}

function getAudioPort() {
    try {
        const content = fs.readFileSync(getPortFilePath(), 'utf8').trim();
        const port = parseInt(content, 10);
        if (!Number.isInteger(port) || port <= 0 || port > 65535) {
            return null;
        }
        return port;
    } catch {
        return null;
    }
}

// ---------------------------------------------------------------------------
// HTTP helpers
// ---------------------------------------------------------------------------

function requestJson(method, urlPath, body) {
    return new Promise((resolve, reject) => {
        const port = getAudioPort();
        if (port === null) {
            reject(new Error('Music Radio audio server is not running. Open a local VS Code window with Music Radio active.'));
            return;
        }

        const payload = body === undefined ? null : JSON.stringify(body);
        const headers = payload === null ? {} : {
            'Content-Type': 'application/json',
            'Content-Length': Buffer.byteLength(payload),
        };

        const req = http.request({
            hostname: '127.0.0.1',
            port,
            path: urlPath,
            method,
            headers,
        }, (res) => {
            let data = '';
            res.on('data', (c) => { data += c; });
            res.on('end', () => {
                if (res.statusCode !== 200) {
                    reject(new Error(`Audio server responded ${res.statusCode}: ${data}`));
                    return;
                }
                try {
                    resolve(JSON.parse(data));
                } catch (e) {
                    reject(new Error('Invalid JSON from audio server: ' + e.message));
                }
            });
        });

        req.on('error', (err) => reject(new Error('Cannot reach audio server: ' + err.message)));
        req.setTimeout(5000, () => { req.destroy(); reject(new Error('Timeout contacting audio server')); });
        if (payload !== null) { req.write(payload); }
        req.end();
    });
}

function getStateRaw() {
    return requestJson('GET', '/api/state');
}

function sendCommand(command, params = {}) {
    return requestJson('POST', '/api/command', { command, ...params });
}

// ---------------------------------------------------------------------------
// Data sanitization (strip heavy base64 cover art so tool results stay small)
// ---------------------------------------------------------------------------

function cleanTrack(t) {
    if (!t) { return t; }
    const out = {};
    for (const key of ['id', 'filePath', 'title', 'artist', 'album', 'duration', 'fileName', 'format', 'sampleRate', 'bitDepth', 'bitrate', 'fileSize']) {
        if (t[key] !== undefined) { out[key] = t[key]; }
    }
    return out;
}

function cleanState(state) {
    if (!state) { return state; }
    return {
        currentTrack: cleanTrack(state.currentTrack),
        isPlaying: state.isPlaying,
        currentTime: state.currentTime,
        duration: state.duration,
        volume: state.volume,
        shuffle: state.shuffle,
        repeat: state.repeat,
        randomMode: state.randomMode,
        recommendationsEnabled: state.recommendationsEnabled,
        playlist: Array.isArray(state.playlist) ? state.playlist.map(cleanTrack) : state.playlist,
        queue: Array.isArray(state.queue) ? state.queue.map(cleanTrack) : state.queue,
        history: Array.isArray(state.history) ? state.history.map(cleanTrack) : state.history,
        currentTrackIndex: state.currentTrackIndex,
        musicFolders: state.musicFolders,
        preferences: state.preferences,
    };
}

function json(data) {
    return JSON.stringify(data, null, 2);
}

function requireTrackRef(args) {
    if (typeof args.filePath === 'string' && args.filePath.trim().length > 0) {
        return { filePath: args.filePath.trim() };
    }
    if (typeof args.index === 'number') {
        return { index: args.index };
    }
    throw new Error('Provide either "filePath" or "index".');
}

// ---------------------------------------------------------------------------
// Tool registry
// ---------------------------------------------------------------------------

const TOOLS = [
    // -- Playback ------------------------------------------------------------
    {
        name: 'music_play_pause',
        description: 'Toggle play/pause for the current track in the Music Radio player.',
        inputSchema: { type: 'object', properties: {} },
        handler: async () => { await sendCommand('playPause'); return 'Playback toggled.'; },
    },
    {
        name: 'music_play_track',
        description: 'Play a specific track from the playlist, selected by playlist index or absolute file path.',
        inputSchema: {
            type: 'object',
            properties: {
                index: { type: 'integer', description: '0-based playlist index of the track to play.' },
                filePath: { type: 'string', description: 'Absolute file path of the track to play.' },
            },
        },
        handler: async (args) => { await sendCommand('playTrack', requireTrackRef(args)); return 'Track requested.'; },
    },
    {
        name: 'music_next',
        description: 'Skip to the next track.',
        inputSchema: { type: 'object', properties: {} },
        handler: async () => { await sendCommand('next'); return 'Skipped to next track.'; },
    },
    {
        name: 'music_previous',
        description: 'Go to the previous track (or restart the current track if played past 3 seconds).',
        inputSchema: { type: 'object', properties: {} },
        handler: async () => { await sendCommand('previous'); return 'Went to previous track.'; },
    },
    {
        name: 'music_pause',
        description: 'Pause playback.',
        inputSchema: { type: 'object', properties: {} },
        handler: async () => { await sendCommand('pause'); return 'Paused.'; },
    },
    {
        name: 'music_resume',
        description: 'Resume playback.',
        inputSchema: { type: 'object', properties: {} },
        handler: async () => { await sendCommand('resume'); return 'Resumed.'; },
    },
    {
        name: 'music_seek',
        description: 'Seek to a position in the current track, in seconds.',
        inputSchema: {
            type: 'object',
            properties: { time: { type: 'number', description: 'Position in seconds.' } },
            required: ['time'],
        },
        handler: async (args) => { await sendCommand('seek', { time: args.time }); return `Seeked to ${args.time}s.`; },
    },
    {
        name: 'music_set_volume',
        description: 'Set the playback volume (0 to 100).',
        inputSchema: {
            type: 'object',
            properties: { volume: { type: 'number', minimum: 0, maximum: 100, description: 'Volume 0-100.' } },
            required: ['volume'],
        },
        handler: async (args) => { await sendCommand('setVolume', { volume: args.volume }); return `Volume set to ${args.volume}.`; },
    },
    {
        name: 'music_toggle_shuffle',
        description: 'Toggle shuffle mode on/off.',
        inputSchema: { type: 'object', properties: {} },
        handler: async () => { await sendCommand('toggleShuffle'); return 'Shuffle toggled.'; },
    },
    {
        name: 'music_toggle_repeat',
        description: 'Cycle repeat mode (none → all → one).',
        inputSchema: { type: 'object', properties: {} },
        handler: async () => { await sendCommand('toggleRepeat'); return 'Repeat mode cycled.'; },
    },

    // -- Library / query -----------------------------------------------------
    {
        name: 'music_get_state',
        description: 'Get the full Music Radio player state: current track, playlist, queue, history, music folders, and preference snapshot.',
        inputSchema: { type: 'object', properties: {} },
        handler: async () => json(cleanState(await getStateRaw())),
    },
    {
        name: 'music_get_current_track',
        description: 'Get the currently playing track.',
        inputSchema: { type: 'object', properties: {} },
        handler: async () => json(cleanTrack((await getStateRaw()).currentTrack) || null),
    },
    {
        name: 'music_list_playlist',
        description: 'List tracks in the playlist. Optionally filter to a single music folder.',
        inputSchema: {
            type: 'object',
            properties: { folder: { type: 'string', description: 'Optional absolute folder path to filter by.' } },
        },
        handler: async (args) => {
            const state = await getStateRaw();
            let tracks = state.playlist || [];
            if (typeof args.folder === 'string' && args.folder.trim().length > 0) {
                tracks = tracks.filter((t) => t.filePath.startsWith(args.folder));
            }
            return json({ count: tracks.length, tracks: tracks.map(cleanTrack) });
        },
    },
    {
        name: 'music_list_folders',
        description: 'List the configured music folder paths.',
        inputSchema: { type: 'object', properties: {} },
        handler: async () => json({ musicFolders: (await getStateRaw()).musicFolders || [] }),
    },
    {
        name: 'music_list_queue',
        description: 'List tracks currently in the play queue.',
        inputSchema: { type: 'object', properties: {} },
        handler: async () => json({ queue: ((await getStateRaw()).queue || []).map(cleanTrack) }),
    },
    {
        name: 'music_list_history',
        description: 'List recently played tracks (history).',
        inputSchema: { type: 'object', properties: {} },
        handler: async () => json({ history: ((await getStateRaw()).history || []).map(cleanTrack) }),
    },
    {
        name: 'music_search_tracks',
        description: 'Search the library by title, artist, album, or file name.',
        inputSchema: {
            type: 'object',
            properties: { query: { type: 'string', description: 'Search query.' } },
            required: ['query'],
        },
        handler: async (args) => {
            const result = await requestJson('GET', '/api/search?q=' + encodeURIComponent(args.query));
            const tracks = (result.tracks || []).map(cleanTrack);
            return json({ count: tracks.length, tracks });
        },
    },
    {
        name: 'music_get_track_metadata',
        description: 'Read metadata (title, artist, album, technical info) and lyrics for a track by absolute file path.',
        inputSchema: {
            type: 'object',
            properties: { filePath: { type: 'string', description: 'Absolute file path of the track.' } },
            required: ['filePath'],
        },
        handler: async (args) => {
            const result = await requestJson('GET', '/api/track?filePath=' + encodeURIComponent(args.filePath));
            return json({ track: cleanTrack(result.track), lyrics: result.lyrics || null });
        },
    },
    {
        name: 'music_get_lyrics',
        description: 'Get lyrics (synced or unsynced) for a track by absolute file path.',
        inputSchema: {
            type: 'object',
            properties: { filePath: { type: 'string', description: 'Absolute file path of the track.' } },
            required: ['filePath'],
        },
        handler: async (args) => {
            const result = await requestJson('GET', '/api/track?filePath=' + encodeURIComponent(args.filePath));
            return json(result.lyrics || null);
        },
    },

    // -- Queue management ----------------------------------------------------
    {
        name: 'music_add_to_queue',
        description: 'Append a track to the play queue by absolute file path.',
        inputSchema: {
            type: 'object',
            properties: { filePath: { type: 'string', description: 'Absolute file path of the track.' } },
            required: ['filePath'],
        },
        handler: async (args) => { await sendCommand('addToQueue', { filePath: args.filePath }); return 'Added to queue.'; },
    },
    {
        name: 'music_play_next',
        description: 'Insert a track at the front of the queue (play next) by absolute file path.',
        inputSchema: {
            type: 'object',
            properties: { filePath: { type: 'string', description: 'Absolute file path of the track.' } },
            required: ['filePath'],
        },
        handler: async (args) => { await sendCommand('playNext', { filePath: args.filePath }); return 'Track queued to play next.'; },
    },
    {
        name: 'music_remove_from_queue',
        description: 'Remove a track from the queue by index.',
        inputSchema: {
            type: 'object',
            properties: { index: { type: 'integer', description: '0-based queue index.' } },
            required: ['index'],
        },
        handler: async (args) => { await sendCommand('removeFromQueue', { index: args.index }); return 'Removed from queue.'; },
    },
    {
        name: 'music_clear_queue',
        description: 'Clear the entire play queue.',
        inputSchema: { type: 'object', properties: {} },
        handler: async () => { await sendCommand('clearQueue'); return 'Queue cleared.'; },
    },
    {
        name: 'music_clear_history',
        description: 'Clear the playback history.',
        inputSchema: { type: 'object', properties: {} },
        handler: async () => { await sendCommand('clearHistory'); return 'History cleared.'; },
    },

    // -- Metadata writing ----------------------------------------------------
    {
        name: 'music_write_metadata',
        description: 'Write metadata tags (title, artist, album, genre, year, track number, comment, lyrics) to an audio file.',
        inputSchema: {
            type: 'object',
            properties: {
                filePath: { type: 'string', description: 'Absolute file path of the track.' },
                title: { type: 'string' },
                artist: { type: 'string' },
                album: { type: 'string' },
                genre: { type: 'string' },
                year: { type: 'string' },
                track: { type: 'string' },
                comment: { type: 'string' },
                lyrics: { type: 'string' },
            },
            required: ['filePath'],
        },
        handler: async (args) => {
            const result = await sendCommand('writeMetadata', args);
            return result.success ? 'Metadata written.' : 'Metadata write failed: ' + (result.error || 'unknown error');
        },
    },

    // -- Library management --------------------------------------------------
    {
        name: 'music_add_folder',
        description: 'Add a music folder to the library and rescan.',
        inputSchema: {
            type: 'object',
            properties: { folderPath: { type: 'string', description: 'Absolute folder path.' } },
            required: ['folderPath'],
        },
        handler: async (args) => { await sendCommand('addMusicFolder', { folderPath: args.folderPath }); return 'Folder added.'; },
    },
    {
        name: 'music_remove_folder',
        description: 'Remove a music folder from the library.',
        inputSchema: {
            type: 'object',
            properties: { folderPath: { type: 'string', description: 'Absolute folder path.' } },
            required: ['folderPath'],
        },
        handler: async (args) => { await sendCommand('removeMusicFolder', { folderPath: args.folderPath }); return 'Folder removed.'; },
    },
    {
        name: 'music_reload_folder',
        description: 'Reload (rescan) a music folder.',
        inputSchema: {
            type: 'object',
            properties: { folderPath: { type: 'string', description: 'Absolute folder path.' } },
            required: ['folderPath'],
        },
        handler: async (args) => { await sendCommand('reloadMusicFolder', { folderPath: args.folderPath }); return 'Folder reloaded.'; },
    },
    {
        name: 'music_scan_folders',
        description: 'Rescan all configured music folders.',
        inputSchema: { type: 'object', properties: {} },
        handler: async () => { await sendCommand('scanAllFolders'); return 'Folders rescanned.'; },
    },

    // -- Preferences / weights ----------------------------------------------
    {
        name: 'music_get_preferences',
        description: 'Get the random playback preference snapshot (weights, probabilities, recommendations).',
        inputSchema: { type: 'object', properties: {} },
        handler: async () => json((await getStateRaw()).preferences || null),
    },
    {
        name: 'music_set_track_weight',
        description: 'Set the random weight/preference level for a track.',
        inputSchema: {
            type: 'object',
            properties: {
                filePath: { type: 'string', description: 'Absolute file path of the track.' },
                level: {
                    type: 'string',
                    description: 'Preference level.',
                    enum: ['minimal', 'veryLow', 'low', 'slightlyLow', 'normal', 'slightlyHigh', 'high', 'veryHigh', 'extremeHigh', 'custom'],
                },
                customMultiplier: { type: 'number', description: 'Optional multiplier when level is "custom".' },
            },
            required: ['filePath', 'level'],
        },
        handler: async (args) => { await sendCommand('setTrackPreference', args); return 'Track weight set.'; },
    },
    {
        name: 'music_reset_track_weight',
        description: 'Reset the random weight for a track to default.',
        inputSchema: {
            type: 'object',
            properties: { filePath: { type: 'string', description: 'Absolute file path of the track.' } },
            required: ['filePath'],
        },
        handler: async (args) => { await sendCommand('resetTrackPreference', { filePath: args.filePath }); return 'Track weight reset.'; },
    },
    {
        name: 'music_clear_all_weights',
        description: 'Clear all random weight preferences.',
        inputSchema: { type: 'object', properties: {} },
        handler: async () => { await sendCommand('clearAllPreferences'); return 'All weights cleared.'; },
    },
    {
        name: 'music_set_random_mode',
        description: 'Set the random playback mode to weighted or uniform (pure random).',
        inputSchema: {
            type: 'object',
            properties: { mode: { type: 'string', enum: ['weighted', 'uniform'] } },
            required: ['mode'],
        },
        handler: async (args) => { await sendCommand('setRandomMode', { mode: args.mode }); return `Random mode set to ${args.mode}.`; },
    },
    {
        name: 'music_set_recommendations',
        description: 'Enable or disable smart recommendation weighting.',
        inputSchema: {
            type: 'object',
            properties: { enabled: { type: 'boolean' } },
            required: ['enabled'],
        },
        handler: async (args) => { await sendCommand('setRecommendationsEnabled', { enabled: !!args.enabled }); return `Recommendations ${args.enabled ? 'enabled' : 'disabled'}.`; },
    },
];

const TOOL_MAP = new Map(TOOLS.map((t) => [t.name, t]));

// ---------------------------------------------------------------------------
// MCP protocol (JSON-RPC 2.0 over stdio)
// ---------------------------------------------------------------------------

const PROTOCOL_VERSIONS = ['2024-11-05', '2025-03-26', '2025-06-18', '2025-11-25', '2026-07-28'];
const DEFAULT_PROTOCOL_VERSION = '2025-11-25';

function negotiateProtocolVersion(requested) {
    if (typeof requested === 'string' && PROTOCOL_VERSIONS.includes(requested)) {
        return requested;
    }
    return DEFAULT_PROTOCOL_VERSION;
}

function buildResult(id, result) {
    return { jsonrpc: '2.0', id, result };
}

function buildError(id, code, message) {
    return { jsonrpc: '2.0', id, error: { code, message } };
}

function toolResult(text, isError = false) {
    return {
        content: [{ type: 'text', text }],
        isError,
    };
}

async function handleRequest(msg) {
    const id = msg.id;

    switch (msg.method) {
        case 'initialize': {
            const requested = msg.params && msg.params.protocolVersion;
            return buildResult(id, {
                protocolVersion: negotiateProtocolVersion(requested),
                capabilities: { tools: {} },
                serverInfo: { name: SERVER_NAME, version: SERVER_VERSION },
            });
        }

        case 'tools/list': {
            const tools = TOOLS.map((t) => ({
                name: t.name,
                description: t.description,
                inputSchema: t.inputSchema,
            }));
            return buildResult(id, { tools });
        }

        case 'tools/call': {
            const name = msg.params && msg.params.name;
            const args = (msg.params && msg.params.arguments) || {};
            const tool = TOOL_MAP.get(name);
            if (!tool) {
                return buildResult(id, toolResult(`Unknown tool: ${name}`, true));
            }
            try {
                const text = await tool.handler(args);
                return buildResult(id, toolResult(typeof text === 'string' ? text : json(text)));
            } catch (e) {
                return buildResult(id, toolResult(e && e.message ? e.message : String(e), true));
            }
        }

        case 'ping': {
            return buildResult(id, {});
        }

        default: {
            return buildError(id, -32601, `Method not found: ${msg.method}`);
        }
    }
}

// ---------------------------------------------------------------------------
// Stdio transport (JSONL + legacy Content-Length framing)
// ---------------------------------------------------------------------------

let buffer = '';

function extractMessage() {
    // Legacy Content-Length framing
    const headerMatch = buffer.match(/^Content-Length:\s*(\d+)\r?\n\r?\n/);
    if (headerMatch) {
        const length = parseInt(headerMatch[1], 10);
        const headerLen = headerMatch[0].length;
        if (buffer.length >= headerLen + length) {
            const body = buffer.slice(headerLen, headerLen + length);
            buffer = buffer.slice(headerLen + length);
            return body;
        }
        return null;
    }

    // JSONL framing
    const newline = buffer.indexOf('\n');
    if (newline === -1) {
        return null;
    }
    const line = buffer.slice(0, newline);
    buffer = buffer.slice(newline + 1);
    return line.trim();
}

function send(msg) {
    process.stdout.write(JSON.stringify(msg) + '\n');
}

function dispatch(raw) {
    if (!raw) { return; }
    let msg;
    try {
        msg = JSON.parse(raw);
    } catch {
        // Non-fatal: ignore malformed frames to keep the transport alive.
        return;
    }

    if ((msg && msg.method && msg.method.startsWith('notifications/')) || (msg && typeof msg.id === 'undefined')) {
        // Notifications require no response.
        return;
    }

    Promise.resolve()
        .then(() => handleRequest(msg))
        .then((response) => send(response))
        .catch((e) => send(buildError(msg.id, -32603, e && e.message ? e.message : 'Internal error')));
}

process.stdin.setEncoding('utf8');
process.stdin.on('data', (chunk) => {
    buffer += chunk;
    for (;;) {
        const raw = extractMessage();
        if (raw === null) { break; }
        if (raw.length > 0) { dispatch(raw); }
    }
});

process.stdin.on('end', () => {
    for (;;) {
        const raw = extractMessage();
        if (raw === null) { break; }
        if (raw.length > 0) { dispatch(raw); }
    }
});

process.stdin.on('error', () => { /* ignore */ });
process.stdout.on('error', () => { /* ignore */ });
