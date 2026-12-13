import * as http from 'http';
import * as fs from 'fs';
import * as path from 'path';
import * as os from 'os';
import * as crypto from 'crypto';
import { PlayerManager } from './playerManager';
import { readMetadataAndLyrics, writeMetadata } from './metadataReader';
import { searchTracks } from './musicLibrary';
import { Track, PlayPreferenceLevel, RandomMode } from './types';

const ALLOWED_EXTENSIONS = new Set(['.mp3', '.flac', '.wav', '.ogg', '.m4a', '.aac', '.wma', '.opus']);

let server: http.Server | null = null;
let serverPort = 0;
const tokenMap = new Map<string, string>();
let playerManager: PlayerManager | null = null;

function getPortFilePath(): string {
    return path.join(os.tmpdir(), 'music-radio-port');
}

function writePortFile(port: number): void {
    try {
        fs.writeFileSync(getPortFilePath(), String(port), 'utf8');
    } catch { /* ignore */ }
}

function readPortFile(): number | null {
    try {
        const content = fs.readFileSync(getPortFilePath(), 'utf8').trim();
        const port = parseInt(content, 10);
        return isNaN(port) ? null : port;
    } catch {
        return null;
    }
}

function removePortFile(): void {
    try {
        fs.unlinkSync(getPortFilePath());
    } catch { /* ignore */ }
}

export function registerPlayerManager(pm: PlayerManager): void {
    playerManager = pm;
}

export function getServerPort(): number {
    return serverPort;
}

export async function getHostPort(): Promise<number | null> {
    const port = readPortFile();
    if (!port) { return null; }
    try {
        const ok = await new Promise<boolean>((resolve) => {
            const req = http.get(`http://127.0.0.1:${port}/api/ping`, (res) => {
                resolve(res.statusCode === 200);
                res.resume();
            });
            req.on('error', () => resolve(false));
            req.setTimeout(2000, () => { req.destroy(); resolve(false); });
        });
        return ok ? port : null;
    } catch {
        return null;
    }
}

export function startServer(): Promise<number> {
    return new Promise((resolve, reject) => {
        if (server) {
            resolve(serverPort);
            return;
        }

        server = http.createServer((req, res) => {
            try {
                if (!req.url) {
                    res.writeHead(400);
                    res.end();
                    return;
                }

                const url = new URL(req.url, `http://localhost:${serverPort}`);

                if (req.method === 'OPTIONS') {
                    res.writeHead(204, {
                        'Access-Control-Allow-Origin': '*',
                        'Access-Control-Allow-Methods': 'GET, POST, OPTIONS',
                        'Access-Control-Allow-Headers': 'Range, Content-Type',
                        'Access-Control-Max-Age': '86400',
                    });
                    res.end();
                    return;
                }

                if (url.pathname === '/api/ping') {
                    res.writeHead(200, { 'Content-Type': 'application/json' });
                    res.end(JSON.stringify({ ok: true }));
                    return;
                }

                if (url.pathname === '/api/state') {
                    handleStateRequest(res);
                    return;
                }

                if (url.pathname === '/api/search') {
                    handleSearchRequest(url, res);
                    return;
                }

                if (url.pathname === '/api/track') {
                    handleTrackRequest(url, res);
                    return;
                }

                if (url.pathname === '/api/command' && req.method === 'POST') {
                    handleCommandRequest(req, res);
                    return;
                }

                const token = url.searchParams.get('token');
                const filePath = tokenMap.get(token || '');

                if (!filePath || !fs.existsSync(filePath)) {
                    res.writeHead(404);
                    res.end('Not found');
                    return;
                }

                const ext = path.extname(filePath).toLowerCase();
                if (!ALLOWED_EXTENSIONS.has(ext)) {
                    res.writeHead(403);
                    res.end('Forbidden');
                    return;
                }

                const stat = fs.statSync(filePath);
                const range = req.headers.range;

                let contentType = 'audio/mpeg';
                if (ext === '.flac') { contentType = 'audio/flac'; }
                else if (ext === '.wav') { contentType = 'audio/wav'; }
                else if (ext === '.ogg') { contentType = 'audio/ogg'; }
                else if (ext === '.m4a') { contentType = 'audio/mp4'; }
                else if (ext === '.aac') { contentType = 'audio/aac'; }
                else if (ext === '.wma') { contentType = 'audio/x-ms-wma'; }
                else if (ext === '.opus') { contentType = 'audio/opus'; }

                if (range) {
                    const parts = range.replace(/bytes=/, '').split('-');
                    const start = parseInt(parts[0], 10);
                    const end = parts[1] ? parseInt(parts[1], 10) : stat.size - 1;
                    const chunkSize = end - start + 1;

                    res.writeHead(206, {
                        'Content-Range': `bytes ${start}-${end}/${stat.size}`,
                        'Accept-Ranges': 'bytes',
                        'Content-Length': chunkSize,
                        'Content-Type': contentType,
                        'Cache-Control': 'no-cache',
                        'Access-Control-Allow-Origin': '*',
                    });

                    const stream = fs.createReadStream(filePath, { start, end });
                    stream.on('error', () => { try { res.destroy(); } catch { /* ignore */ } });
                    res.on('close', () => stream.destroy());
                    stream.pipe(res);
                } else {
                    res.writeHead(200, {
                        'Content-Length': stat.size,
                        'Content-Type': contentType,
                        'Accept-Ranges': 'bytes',
                        'Cache-Control': 'no-cache',
                        'Access-Control-Allow-Origin': '*',
                    });

                    const stream = fs.createReadStream(filePath);
                    stream.on('error', () => { try { res.destroy(); } catch { /* ignore */ } });
                    res.on('close', () => stream.destroy());
                    stream.pipe(res);
                }
            } catch {
                res.writeHead(500);
                res.end('Internal error');
            }
        });

        server.listen(0, '127.0.0.1', () => {
            const addr = server!.address();
            if (typeof addr === 'object' && addr) {
                serverPort = addr.port;
                writePortFile(serverPort);
            }
            resolve(serverPort);
        });

        server.on('error', (err) => {
            reject(err);
        });
    });
}

function handleStateRequest(res: http.ServerResponse): void {
    res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-cache' });
    if (!playerManager) {
        res.end(JSON.stringify({ error: 'no player' }));
        return;
    }
    const state = playerManager.getState();
    state.currentTime = playerManager.getEstimatedCurrentTime();
    res.end(JSON.stringify(state));
}

function handleSearchRequest(url: URL, res: http.ServerResponse): void {
    res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-cache' });
    if (!playerManager) {
        res.end(JSON.stringify({ error: 'no player', tracks: [] }));
        return;
    }
    const query = url.searchParams.get('q') || '';
    const tracks = searchTracks(playerManager, query);
    res.end(JSON.stringify({ query, tracks }));
}

function handleTrackRequest(url: URL, res: http.ServerResponse): void {
    res.writeHead(200, { 'Content-Type': 'application/json', 'Cache-Control': 'no-cache' });
    if (!playerManager) {
        res.end(JSON.stringify({ error: 'no player' }));
        return;
    }
    const filePath = url.searchParams.get('filePath') || '';
    if (!filePath) {
        res.end(JSON.stringify({ error: 'missing filePath' }));
        return;
    }
    const track = playerManager.GetPlaylist.find(t => t.filePath === filePath)
        || playerManager.GetQueue.find(t => t.filePath === filePath)
        || playerManager.GetHistory.find(t => t.filePath === filePath);
    readMetadataAndLyrics(track || {
        id: 'external',
        filePath,
        title: path.basename(filePath, path.extname(filePath)),
        artist: 'Unknown',
        album: 'Unknown',
        duration: 0,
        fileName: path.basename(filePath, path.extname(filePath)),
    }).then(({ track: t, lyrics }) => {
        res.end(JSON.stringify({ track: t, lyrics }));
    }).catch((e) => {
        res.end(JSON.stringify({ error: e && e.message ? e.message : String(e) }));
    });
}

function findTrackByRef(pm: PlayerManager, ref: { index?: number; filePath?: string }): Track | undefined {
    if (typeof ref.index === 'number') {
        return pm.GetPlaylist[ref.index];
    }
    if (typeof ref.filePath === 'string') {
        const fp = ref.filePath;
        return pm.GetPlaylist.find(t => t.filePath === fp)
            || pm.GetQueue.find(t => t.filePath === fp)
            || pm.GetHistory.find(t => t.filePath === fp);
    }
    return undefined;
}

async function executeCommand(pm: PlayerManager, msg: any): Promise<any> {
    switch (msg.command) {
        case 'playPause':
            pm.togglePlayPause();
            return { success: true };
        case 'pause':
            pm.pause();
            return { success: true };
        case 'resume':
            pm.resume();
            return { success: true };
        case 'next':
            await pm.next();
            return { success: true };
        case 'previous':
            await pm.previous();
            return { success: true };
        case 'seek':
            if (typeof msg.time === 'number') { pm.seekTo(msg.time); }
            return { success: true };
        case 'setVolume':
            if (typeof msg.volume === 'number') { pm.setVolume(msg.volume); }
            return { success: true };
        case 'toggleShuffle':
            pm.toggleShuffle();
            return { success: true };
        case 'toggleRepeat':
            pm.toggleRepeat();
            return { success: true };
        case 'playTrack': {
            const track = findTrackByRef(pm, msg);
            if (!track) { return { success: false, error: 'track not found' }; }
            await pm.playTrack(track);
            return { success: true };
        }
        case 'addToQueue': {
            const track = findTrackByRef(pm, msg);
            if (!track) { return { success: false, error: 'track not found' }; }
            pm.addToQueue(track);
            return { success: true };
        }
        case 'playNext': {
            const track = findTrackByRef(pm, msg);
            if (!track) { return { success: false, error: 'track not found' }; }
            pm.playNext(track);
            return { success: true };
        }
        case 'removeFromQueue':
            if (typeof msg.index === 'number') { pm.removeFromQueue(msg.index); }
            return { success: true };
        case 'removeFromHistory':
            if (typeof msg.index === 'number') { pm.removeFromHistory(msg.index); }
            return { success: true };
        case 'clearHistory':
            pm.clearHistory();
            return { success: true };
        case 'clearQueue':
            pm.clearQueue();
            return { success: true };
        case 'clearPlaylist':
            pm.clearPlaylist();
            return { success: true };
        case 'addMusicFolder':
            if (typeof msg.folderPath === 'string') { await pm.addMusicFolder(msg.folderPath); }
            return { success: true };
        case 'removeMusicFolder':
            if (typeof msg.folderPath === 'string') { await pm.removeMusicFolder(msg.folderPath); }
            return { success: true };
        case 'reloadMusicFolder':
            if (typeof msg.folderPath === 'string') { await pm.reloadMusicFolder(msg.folderPath); }
            return { success: true };
        case 'scanAllFolders':
            await pm.scanAllFolders();
            return { success: true };
        case 'setTrackPreference':
            if (typeof msg.filePath === 'string' && typeof msg.level === 'string') {
                pm.setTrackPreference(msg.filePath, msg.level as PlayPreferenceLevel, msg.customMultiplier);
            }
            return { success: true };
        case 'setTrackPreferences':
            if (Array.isArray(msg.filePaths) && typeof msg.level === 'string') {
                pm.setTrackPreferences(msg.filePaths, msg.level as PlayPreferenceLevel, msg.customMultiplier);
            }
            return { success: true };
        case 'stepTrackPreference':
            if (typeof msg.filePath === 'string') {
                pm.stepTrackPreference(msg.filePath, msg.direction === -1 ? -1 : 1);
            }
            return { success: true };
        case 'resetTrackPreference':
            if (typeof msg.filePath === 'string') { pm.resetTrackPreference(msg.filePath); }
            return { success: true };
        case 'clearAllPreferences':
            pm.clearAllPreferences();
            return { success: true };
        case 'purgeStalePreferences': {
            const removed = pm.purgeStalePreferences();
            return { success: true, removed };
        }
        case 'setRandomMode':
            if (msg.mode === 'weighted' || msg.mode === 'uniform') { await pm.setRandomMode(msg.mode as RandomMode); }
            return { success: true };
        case 'setRecommendationsEnabled':
            await pm.setRecommendationsEnabled(!!msg.enabled);
            return { success: true };
        case 'exportPreferences':
            return { success: true, data: pm.exportPreferences() };
        case 'importPreferences':
            if (typeof msg.json === 'string') {
                const count = pm.importPreferences(msg.json);
                return { success: true, imported: count };
            }
            return { success: false, error: 'missing json' };
        case 'writeMetadata': {
            if (typeof msg.filePath !== 'string') { return { success: false, error: 'missing filePath' }; }
            const result = await writeMetadata(msg.filePath, {
                title: msg.title,
                artist: msg.artist,
                album: msg.album,
                genre: msg.genre,
                year: msg.year,
                track: msg.track,
                comment: msg.comment,
                lyrics: msg.lyrics,
            });
            if (result.success) {
                pm.invalidateMetadata(msg.filePath);
            }
            return { success: result.success, error: result.success ? undefined : 'ffmpeg write failed' };
        }
        default:
            return { success: false, error: 'unknown command' };
    }
}

function handleCommandRequest(req: http.IncomingMessage, res: http.ServerResponse): void {
    let body = '';
    req.on('data', (chunk: Buffer | string) => { body += chunk; });
    req.on('end', () => {
        let msg: any;
        try {
            msg = JSON.parse(body);
        } catch {
            res.writeHead(400, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ success: false, error: 'invalid json' }));
            return;
        }

        if (!playerManager) {
            res.writeHead(500, { 'Content-Type': 'application/json' });
            res.end(JSON.stringify({ success: false, error: 'no player' }));
            return;
        }

        executeCommand(playerManager, msg)
            .then((result) => {
                res.writeHead(200, { 'Content-Type': 'application/json' });
                res.end(JSON.stringify(result));
            })
            .catch((e) => {
                res.writeHead(500, { 'Content-Type': 'application/json' });
                res.end(JSON.stringify({ success: false, error: e && e.message ? e.message : String(e) }));
            });
    });
}

export function stopServer(): Promise<void> {
    return new Promise((resolve) => {
        if (server) {
            removePortFile();
            server.close(() => {
                server = null;
                serverPort = 0;
                tokenMap.clear();
                playerManager = null;
                resolve();
            });
        } else {
            resolve();
        }
    });
}

export function createAudioUrl(filePath: string): string {
    const token = crypto.randomBytes(16).toString('hex');
    tokenMap.set(token, filePath);
    return `http://127.0.0.1:${serverPort}/audio?token=${token}`;
}

export function cleanupTokens(): void {
    if (tokenMap.size > 1000) {
        tokenMap.clear();
    }
}

export function sendRemoteCommand(port: number, command: string, params?: Record<string, any>): Promise<void> {
    return new Promise((resolve, reject) => {
        const body = JSON.stringify({ command, ...params });
        const req = http.request({
            hostname: '127.0.0.1',
            port,
            path: '/api/command',
            method: 'POST',
            headers: {
                'Content-Type': 'application/json',
                'Content-Length': Buffer.byteLength(body),
            },
        }, (res) => {
            res.resume();
            if (res.statusCode === 200) {
                resolve();
            } else {
                reject(new Error(`Command failed: ${res.statusCode}`));
            }
        });
        req.on('error', reject);
        req.setTimeout(3000, () => { req.destroy(); reject(new Error('timeout')); });
        req.write(body);
        req.end();
    });
}

export function fetchRemoteState(port: number): Promise<any> {
    return new Promise((resolve, reject) => {
        const req = http.get(`http://127.0.0.1:${port}/api/state`, (res) => {
            let data = '';
            res.on('data', (chunk: Buffer | string) => { data += chunk; });
            res.on('end', () => {
                try {
                    resolve(JSON.parse(data));
                } catch (e) {
                    reject(e);
                }
            });
        });
        req.on('error', reject);
        req.setTimeout(3000, () => { req.destroy(); reject(new Error('timeout')); });
    });
}