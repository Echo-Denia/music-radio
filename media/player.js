(function () {
    const vscode = acquireVsCodeApi();
    let state = initialState || {};
    let currentTab = 'all';
    let searchQuery = '';
    let sortField = 'random';
    let sortAscending = true;
    let randomSortKeys = {};
    let lastPreferenceRevision = -1;
    let selectedWeightTrackIds = {};
    let focusWeightTrackId = '';
    let weightBulkLevel = 'normal';
    let lastWeightSignature = '';
    let isSeeking = false;
    let isVolumeSeeking = false;
    let lastRenderedTrackCount = 0;
    let lastRenderedTab = '';
    let lastPlayingTrackId = '';
    let lastPlayingState = false;
    let pendingStateUpdate = null;
    let stateUpdateTimer = null;
    let activeContextMenu = null;
    let activeSubMenu = null;
    let expectedStartTime = 0;

    let lastAudioUrl = '';
    let isTransitioning = false;
    let needsUserGesture = false;
    let userInitiatedPlay = false;
    let isInternalPause = false;
    let isBackgroundPaused = false;
    let isResumingFromBackground = false;

    let lyricsActiveLineIndex = -1;
    let currentLyrics = null;
    let expandedFolders = {};
    let audioJustEnded = false;
    let isTrackEnding = false;
    let currentTrackGeneration = 0;
    let metadataEditorTrackId = null;
    let metadataEditorFieldsDirty = false;

    let serverPlayStartTime = 0;
    let serverPlayStartOffset = 0;
    let lastServerTimeSync = 0;
    let clockDrift = 0;
    let rafId = null;
    let lastRafTime = 0;
    let lastTimeReportToServer = 0;
    let audioPlayAttempted = false;
    let audioReadyToPlay = false;
    let suppressAudioEvents = false;
    let lastSeekTime = 0;
    let seekCooldown = false;

    const TIME_REPORT_INTERVAL = 3000;
    const PROGRESS_SYNC_INTERVAL = 1000;
    const SEEK_COOLDOWN_MS = 2000;
    const AUDIO_SEEK_THRESHOLD = 5;
    const TIME_REPORT_THRESHOLD = 5;

    var audioCtx = null;
    var sourceNode = null;
    var analyserNode = null;
    var audioPipelineConnected = false;

    var EQ_BANDS_CONFIG = [
        { freq: 31, label: '31', type: 'peaking' },
        { freq: 62, label: '62', type: 'peaking' },
        { freq: 125, label: '125', type: 'peaking' },
        { freq: 250, label: '250', type: 'peaking' },
        { freq: 500, label: '500', type: 'peaking' },
        { freq: 1000, label: '1k', type: 'peaking' },
        { freq: 2000, label: '2k', type: 'peaking' },
        { freq: 4000, label: '4k', type: 'peaking' },
        { freq: 8000, label: '8k', type: 'peaking' },
        { freq: 16000, label: '16k', type: 'peaking' }
    ];

    var EQ_PRESETS = {
        flat: { name: 'Flat', gains: [0,0,0,0,0,0,0,0,0,0], bass: 0, treble: 0, pan: 0, compressor: { enabled: false, threshold: -24, knee: 30, ratio: 12, attack: 0.003, release: 0.25 } },
        rock: { name: 'Rock', gains: [5,4,3,1,-1,0,2,4,5,4], bass: 3, treble: 2, pan: 0, compressor: { enabled: false, threshold: -24, knee: 30, ratio: 12, attack: 0.003, release: 0.25 } },
        pop: { name: 'Pop', gains: [-1,2,4,4,2,0,-1,1,2,2], bass: 1, treble: 1, pan: 0, compressor: { enabled: false, threshold: -24, knee: 30, ratio: 12, attack: 0.003, release: 0.25 } },
        jazz: { name: 'Jazz', gains: [3,2,1,2,-1,-1,0,2,3,3], bass: 1, treble: 2, pan: 0, compressor: { enabled: false, threshold: -24, knee: 30, ratio: 12, attack: 0.003, release: 0.25 } },
        classical: { name: 'Classical', gains: [4,3,2,1,-1,-1,0,2,3,4], bass: 0, treble: 2, pan: 0, compressor: { enabled: false, threshold: -24, knee: 30, ratio: 12, attack: 0.003, release: 0.25 } },
        hiphop: { name: 'Hip-Hop', gains: [6,5,4,2,0,0,1,2,3,3], bass: 5, treble: 0, pan: 0, compressor: { enabled: false, threshold: -24, knee: 30, ratio: 12, attack: 0.003, release: 0.25 } },
        vocal: { name: 'Vocal', gains: [-2,-1,0,3,5,5,3,1,0,-1], bass: -2, treble: 2, pan: 0, compressor: { enabled: true, threshold: -18, knee: 12, ratio: 4, attack: 0.003, release: 0.25 } },
        bass: { name: 'Bass Boost', gains: [6,5,4,2,0,0,0,0,0,0], bass: 6, treble: 0, pan: 0, compressor: { enabled: false, threshold: -24, knee: 30, ratio: 12, attack: 0.003, release: 0.25 } },
        treble: { name: 'Treble Boost', gains: [0,0,0,0,0,1,3,5,6,6], bass: 0, treble: 5, pan: 0, compressor: { enabled: false, threshold: -24, knee: 30, ratio: 12, attack: 0.003, release: 0.25 } },
        electronic: { name: 'Electronic', gains: [5,4,2,0,-1,0,1,4,5,4], bass: 4, treble: 2, pan: 0, compressor: { enabled: true, threshold: -20, knee: 10, ratio: 6, attack: 0.002, release: 0.15 } }
    };

    var tunerState = {
        enabled: false,
        currentPreset: 'flat',
        eqGains: [0,0,0,0,0,0,0,0,0,0],
        bass: 0,
        treble: 0,
        pan: 0,
        compressor: { enabled: false, threshold: -24, knee: 30, ratio: 12, attack: 0.003, release: 0.25 },
        limiter: { enabled: true, threshold: -1, release: 0.05 },
        reverb: { enabled: false, mix: 0.3, decay: 2.0, preDelay: 0.01 },
        delay: { enabled: false, time: 0.3, feedback: 0.3, mix: 0.25 },
        crossfeed: { enabled: false, level: 0.3 },
        stereoWiden: { enabled: false, width: 1.3 },
        tremolo: { enabled: false, rate: 4.0, depth: 0.5 },
        spectrumVisible: false,
        oscilloscopeVisible: false
    };
    var tunerStateSynced = false;

    var spectrumAnimId = null;
    var oscilloscopeAnimId = null;

    var audioEffects = {};

    function createEQEffect(ctx) {
        var nodes = EQ_BANDS_CONFIG.map(function (cfg) {
            var filter = ctx.createBiquadFilter();
            filter.type = cfg.type;
            filter.frequency.value = cfg.freq;
            filter.Q.value = 1.4;
            filter.gain.value = 0;
            return filter;
        });
        return {
            id: 'eq',
            getNodes: function () { return nodes; },
            apply: function (st) {
                nodes.forEach(function (n, i) { n.gain.value = st.eqGains[i]; });
            }
        };
    }

    function createToneEffect(ctx) {
        var lowShelf = ctx.createBiquadFilter();
        lowShelf.type = 'lowshelf';
        lowShelf.frequency.value = 200;
        lowShelf.gain.value = 0;
        var highShelf = ctx.createBiquadFilter();
        highShelf.type = 'highshelf';
        highShelf.frequency.value = 6000;
        highShelf.gain.value = 0;
        return {
            id: 'tone',
            getNodes: function () { return [lowShelf, highShelf]; },
            apply: function (st) {
                lowShelf.gain.value = st.bass;
                highShelf.gain.value = st.treble;
            }
        };
    }

    function createFilterEffect(ctx) {
        var highPass = ctx.createBiquadFilter();
        highPass.type = 'highpass';
        highPass.frequency.value = 0;
        highPass.Q.value = 0.7;
        var lowPass = ctx.createBiquadFilter();
        lowPass.type = 'lowpass';
        lowPass.frequency.value = 22050;
        lowPass.Q.value = 0.7;
        return {
            id: 'filter',
            getNodes: function () { return [highPass, lowPass]; },
            apply: function () {}
        };
    }

    function createCompressorEffect(ctx) {
        var comp = ctx.createDynamicsCompressor();
        comp.threshold.value = -24;
        comp.knee.value = 30;
        comp.ratio.value = 12;
        comp.attack.value = 0.003;
        comp.release.value = 0.25;
        return {
            id: 'compressor',
            getNodes: function () { return [comp]; },
            isEnabled: function (st) { return st.compressor.enabled; },
            apply: function (st) {
                if (st.compressor.enabled) {
                    comp.threshold.value = st.compressor.threshold;
                    comp.knee.value = st.compressor.knee;
                    comp.ratio.value = st.compressor.ratio;
                    comp.attack.value = st.compressor.attack;
                    comp.release.value = st.compressor.release;
                }
            }
        };
    }

    function createLimiterEffect(ctx) {
        var lim = ctx.createDynamicsCompressor();
        lim.threshold.value = -1;
        lim.knee.value = 0;
        lim.ratio.value = 20;
        lim.attack.value = 0.001;
        lim.release.value = 0.05;
        return {
            id: 'limiter',
            getNodes: function () { return [lim]; },
            isEnabled: function (st) { return st.limiter.enabled; },
            apply: function (st) {
                if (st.limiter.enabled) {
                    lim.threshold.value = st.limiter.threshold;
                    lim.release.value = st.limiter.release;
                }
            }
        };
    }

    function createReverbEffect(ctx) {
        var convolver = ctx.createConvolver();
        var wetGain = ctx.createGain();
        var dryGain = ctx.createGain();
        wetGain.gain.value = 0;
        dryGain.gain.value = 1;
        var input = ctx.createGain();
        var output = ctx.createGain();
        input.gain.value = 1;
        output.gain.value = 1;

        function generateImpulse(duration, decay, preDelay) {
            var rate = ctx.sampleRate;
            var preDelaySamples = Math.floor(rate * preDelay);
            var length = Math.floor(rate * duration) + preDelaySamples;
            var impulse = ctx.createBuffer(2, length, rate);
            for (var ch = 0; ch < 2; ch++) {
                var data = impulse.getChannelData(ch);
                for (var i = 0; i < length; i++) {
                    var t = (i - preDelaySamples) / rate;
                    if (t < 0) {
                        data[i] = 0;
                    } else {
                        data[i] = (Math.random() * 2 - 1) * Math.pow(1 - t / duration, decay);
                    }
                }
            }
            return impulse;
        }

        var lastImpulseParams = { decay: 0, preDelay: 0 };

        function updateImpulse(st, force) {
            if (!force && lastImpulseParams.decay === st.reverb.decay && lastImpulseParams.preDelay === st.reverb.preDelay) return;
            try {
                convolver.buffer = generateImpulse(st.reverb.decay, 2.5, st.reverb.preDelay);
                lastImpulseParams.decay = st.reverb.decay;
                lastImpulseParams.preDelay = st.reverb.preDelay;
            } catch (e) {
                console.error('Music Radio: reverb impulse error', e);
            }
        }

        function connectInternal() {
            input.connect(dryGain);
            input.connect(convolver);
            convolver.connect(wetGain);
            dryGain.connect(output);
            wetGain.connect(output);
        }
        connectInternal();

        return {
            id: 'reverb',
            getNodes: function () { return null; },
            getInput: function () { return input; },
            getOutput: function () { return output; },
            isEnabled: function (st) { return st.reverb.enabled; },
            apply: function (st, force) {
                if (st.reverb.enabled) {
                    updateImpulse(st, force);
                    wetGain.gain.value = st.reverb.mix;
                    dryGain.gain.value = 1 - st.reverb.mix * 0.5;
                } else {
                    wetGain.gain.value = 0;
                    dryGain.gain.value = 1;
                }
            },
            reconnectInternal: connectInternal,
            needsParallelRouting: true
        };
    }

    function createDelayEffect(ctx) {
        var delayNode = ctx.createDelay(5.0);
        delayNode.delayTime.value = 0.3;
        var feedbackGain = ctx.createGain();
        feedbackGain.gain.value = 0.3;
        var wetGain = ctx.createGain();
        wetGain.gain.value = 0;
        var dryGain = ctx.createGain();
        dryGain.gain.value = 1;
        var input = ctx.createGain();
        var output = ctx.createGain();
        input.gain.value = 1;
        output.gain.value = 1;

        function connectInternal() {
            input.connect(dryGain);
            input.connect(delayNode);
            delayNode.connect(feedbackGain);
            feedbackGain.connect(delayNode);
            delayNode.connect(wetGain);
            dryGain.connect(output);
            wetGain.connect(output);
        }
        connectInternal();

        return {
            id: 'delay',
            getNodes: function () { return null; },
            getInput: function () { return input; },
            getOutput: function () { return output; },
            isEnabled: function (st) { return st.delay.enabled; },
            apply: function (st) {
                if (st.delay.enabled) {
                    delayNode.delayTime.value = st.delay.time;
                    feedbackGain.gain.value = st.delay.feedback;
                    wetGain.gain.value = st.delay.mix;
                    dryGain.gain.value = 1;
                } else {
                    wetGain.gain.value = 0;
                    dryGain.gain.value = 1;
                }
            },
            reconnectInternal: connectInternal,
            needsParallelRouting: true
        };
    }

    function createCrossfeedEffect(ctx) {
        var splitter = ctx.createChannelSplitter(2);
        var merger = ctx.createChannelMerger(2);
        var lGain = ctx.createGain();
        var rGain = ctx.createGain();
        var crossL = ctx.createGain();
        var crossR = ctx.createGain();
        var lFilter = ctx.createBiquadFilter();
        lFilter.type = 'lowpass';
        lFilter.frequency.value = 700;
        lFilter.Q.value = 0.5;
        var rFilter = ctx.createBiquadFilter();
        rFilter.type = 'lowpass';
        rFilter.frequency.value = 700;
        rFilter.Q.value = 0.5;
        var lDelay = ctx.createDelay();
        lDelay.delayTime.value = 0.00022;
        var rDelay = ctx.createDelay();
        rDelay.delayTime.value = 0.00022;

        lGain.gain.value = 1;
        rGain.gain.value = 1;
        crossL.gain.value = 0;
        crossR.gain.value = 0;

        function connectInternal() {
            splitter.connect(lGain, 0);
            splitter.connect(rGain, 1);
            splitter.connect(lFilter, 0);
            lFilter.connect(lDelay);
            lDelay.connect(crossL);
            splitter.connect(rFilter, 1);
            rFilter.connect(rDelay);
            rDelay.connect(crossR);
            lGain.connect(merger, 0, 0);
            crossR.connect(merger, 0, 0);
            rGain.connect(merger, 0, 1);
            crossL.connect(merger, 0, 1);
        }
        connectInternal();

        var input = splitter;
        var output = merger;

        return {
            id: 'crossfeed',
            getNodes: function () { return null; },
            getInput: function () { return input; },
            getOutput: function () { return output; },
            isEnabled: function (st) { return st.crossfeed.enabled; },
            apply: function (st) {
                if (st.crossfeed.enabled) {
                    crossL.gain.value = st.crossfeed.level;
                    crossR.gain.value = st.crossfeed.level;
                } else {
                    crossL.gain.value = 0;
                    crossR.gain.value = 0;
                }
            },
            reconnectInternal: connectInternal,
            needsParallelRouting: false,
            needsDirectIO: true
        };
    }

    function createStereoWidenEffect(ctx) {
        var splitter = ctx.createChannelSplitter(2);
        var merger = ctx.createChannelMerger(2);

        var lToL = ctx.createGain();
        var rToL = ctx.createGain();
        var rToR = ctx.createGain();
        var lToR = ctx.createGain();

        lToL.gain.value = 1;
        rToL.gain.value = 0;
        rToR.gain.value = 1;
        lToR.gain.value = 0;

        function connectInternal() {
            splitter.connect(lToL, 0);
            splitter.connect(rToL, 1);
            splitter.connect(rToR, 1);
            splitter.connect(lToR, 0);
            lToL.connect(merger, 0, 0);
            rToL.connect(merger, 0, 0);
            rToR.connect(merger, 0, 1);
            lToR.connect(merger, 0, 1);
        }
        connectInternal();

        function applyWidth(w) {
            lToL.gain.value = (1 + w) / 2;
            rToL.gain.value = (1 - w) / 2;
            rToR.gain.value = (1 + w) / 2;
            lToR.gain.value = (1 - w) / 2;
        }

        return {
            id: 'stereoWiden',
            getNodes: function () { return null; },
            getInput: function () { return splitter; },
            getOutput: function () { return merger; },
            isEnabled: function (st) { return st.stereoWiden.enabled; },
            apply: function (st) {
                if (st.stereoWiden.enabled) {
                    applyWidth(st.stereoWiden.width);
                } else {
                    applyWidth(1);
                }
            },
            reconnectInternal: connectInternal,
            needsParallelRouting: false,
            needsDirectIO: true
        };
    }

    function createTremoloEffect(ctx) {
        var gain = ctx.createGain();
        gain.gain.value = 1;
        var lfo = ctx.createOscillator();
        lfo.type = 'sine';
        lfo.frequency.value = 4;
        var lfoGain = ctx.createGain();
        lfoGain.gain.value = 0;
        lfo.connect(lfoGain);
        lfoGain.connect(gain.gain);
        lfo.start();

        return {
            id: 'tremolo',
            getNodes: function () { return [gain]; },
            isEnabled: function (st) { return st.tremolo.enabled; },
            apply: function (st) {
                if (st.tremolo.enabled) {
                    lfo.frequency.value = st.tremolo.rate;
                    lfoGain.gain.value = st.tremolo.depth;
                } else {
                    lfoGain.gain.value = 0;
                    gain.gain.value = 1;
                }
            }
        };
    }

    function createPanEffect(ctx) {
        var panner = ctx.createStereoPanner();
        panner.pan.value = 0;
        return {
            id: 'pan',
            getNodes: function () { return [panner]; },
            apply: function (st) { panner.pan.value = st.pan; }
        };
    }

    var EFFECT_ORDER = ['eq', 'tone', 'filter', 'compressor', 'limiter', 'reverb', 'delay', 'crossfeed', 'stereoWiden', 'tremolo', 'pan'];

    function initAudioPipeline() {
        if (audioPipelineConnected) return;
        try {
            audioCtx = new (window.AudioContext || window.webkitAudioContext)();
            if (audioCtx.state === 'suspended') {
                audioCtx.resume();
            }
            sourceNode = audioCtx.createMediaElementSource(audio);
            analyserNode = audioCtx.createAnalyser();
            analyserNode.fftSize = 2048;
            analyserNode.smoothingTimeConstant = 0.8;

            var preGainNode = audioCtx.createGain();
            preGainNode.gain.value = 1.0;
            audioEffects._preGain = preGainNode;

            var postGainNode = audioCtx.createGain();
            postGainNode.gain.value = 1.0;
            audioEffects._postGain = postGainNode;

            audioEffects.eq = createEQEffect(audioCtx);
            audioEffects.tone = createToneEffect(audioCtx);
            audioEffects.filter = createFilterEffect(audioCtx);
            audioEffects.compressor = createCompressorEffect(audioCtx);
            audioEffects.limiter = createLimiterEffect(audioCtx);
            audioEffects.reverb = createReverbEffect(audioCtx);
            audioEffects.delay = createDelayEffect(audioCtx);
            audioEffects.crossfeed = createCrossfeedEffect(audioCtx);
            audioEffects.stereoWiden = createStereoWidenEffect(audioCtx);
            audioEffects.tremolo = createTremoloEffect(audioCtx);
            audioEffects.pan = createPanEffect(audioCtx);

            rebuildPipeline();
            audioPipelineConnected = true;
        } catch (e) {
            console.error('Music Radio: Failed to init audio pipeline', e);
        }
    }

    function rebuildPipeline() {
        if (!sourceNode) return;

        var nodesToDisconnect = [sourceNode, audioEffects._preGain, audioEffects._postGain, analyserNode];
        for (var ei = 0; ei < EFFECT_ORDER.length; ei++) {
            var effect = audioEffects[EFFECT_ORDER[ei]];
            if (!effect) continue;
            if (effect.getInput && effect.getInput()) nodesToDisconnect.push(effect.getInput());
            if (effect.getOutput && effect.getOutput()) nodesToDisconnect.push(effect.getOutput());
            var nodes = effect.getNodes ? effect.getNodes() : null;
            if (nodes) {
                for (var ni = 0; ni < nodes.length; ni++) {
                    nodesToDisconnect.push(nodes[ni]);
                }
            }
        }
        for (var i = 0; i < nodesToDisconnect.length; i++) {
            try { nodesToDisconnect[i].disconnect(); } catch (e) {}
        }

        var chain = [sourceNode, audioEffects._preGain];
        var skipIndices = {};

        for (var ei = 0; ei < EFFECT_ORDER.length; ei++) {
            var effectId = EFFECT_ORDER[ei];
            var effect = audioEffects[effectId];
            if (!effect) continue;

            var enabled = true;
            if (effect.isEnabled) {
                enabled = effect.isEnabled(tunerState);
            }
            if (!enabled) continue;

            if (effect.needsDirectIO || effect.needsParallelRouting) {
                var inputIdx = chain.length;
                chain.push(effect.getInput());
                chain.push(effect.getOutput());
                skipIndices[inputIdx] = true;
            } else if (effect.getNodes) {
                var nodes = effect.getNodes();
                if (nodes) {
                    for (var ni = 0; ni < nodes.length; ni++) {
                        chain.push(nodes[ni]);
                    }
                }
            }
        }

        chain.push(audioEffects._postGain, analyserNode, audioCtx.destination);

        for (var i = 0; i < chain.length - 1; i++) {
            if (!skipIndices[i]) {
                chain[i].connect(chain[i + 1]);
            }
        }

        for (var ei = 0; ei < EFFECT_ORDER.length; ei++) {
            var effect = audioEffects[EFFECT_ORDER[ei]];
            if (!effect) continue;
            var enabled = true;
            if (effect.isEnabled) enabled = effect.isEnabled(tunerState);
            if (!enabled) continue;
            if (effect.reconnectInternal) effect.reconnectInternal();
        }
    }

    function applyTunerState(forceImpulse) {
        if (!audioPipelineConnected) return;

        for (var ei = 0; ei < EFFECT_ORDER.length; ei++) {
            var effectId = EFFECT_ORDER[ei];
            var effect = audioEffects[effectId];
            if (!effect) continue;
            if (effectId === 'reverb') {
                effect.apply(tunerState, forceImpulse);
            } else {
                effect.apply(tunerState);
            }
        }

        rebuildPipeline();
        renderTunerUI();
        drawEQCurve();
    }

    function applyPreset(presetName) {
        var preset = EQ_PRESETS[presetName];
        if (!preset) return;
        tunerState.currentPreset = presetName;
        tunerState.eqGains = preset.gains.slice();
        tunerState.bass = preset.bass;
        tunerState.treble = preset.treble;
        tunerState.pan = preset.pan;
        tunerState.compressor = Object.assign({}, preset.compressor);
        tunerState.limiter = { enabled: true, threshold: -1, release: 0.05 };
        tunerState.reverb = { enabled: false, mix: 0.3, decay: 2.0, preDelay: 0.01 };
        tunerState.delay = { enabled: false, time: 0.3, feedback: 0.3, mix: 0.25 };
        tunerState.crossfeed = { enabled: false, level: 0.3 };
        tunerState.stereoWiden = { enabled: false, width: 1.3 };
        tunerState.tremolo = { enabled: false, rate: 4.0, depth: 0.5 };
        applyTunerState(true);
        vscode.postMessage({ command: 'saveTunerState', tunerState: tunerState });
    }

    function startSpectrumVisualization() {
        if (!analyserNode || !tunerState.spectrumVisible) return;
        requestAnimationFrame(function () {
            _startSpectrumVisualization();
        });
    }

    function _startSpectrumVisualization() {
        if (!analyserNode || !tunerState.spectrumVisible) return;
        var canvas = document.getElementById('spectrumCanvas');
        if (!canvas) return;
        var container = canvas.parentElement;
        if (container) {
            var rect = container.getBoundingClientRect();
            if (rect.width > 0 && rect.height > 0) {
                canvas.width = Math.round(rect.width * (window.devicePixelRatio || 1));
                canvas.height = Math.round(rect.height * (window.devicePixelRatio || 1));
            }
        }
        var ctx = canvas.getContext('2d');
        var bufferLength = analyserNode.frequencyBinCount;
        var dataArray = new Uint8Array(bufferLength);

        function draw() {
            if (!tunerState.spectrumVisible) return;
            spectrumAnimId = requestAnimationFrame(draw);
            analyserNode.getByteFrequencyData(dataArray);

            var w = canvas.width;
            var h = canvas.height;
            ctx.clearRect(0, 0, w, h);

            var barCount = 64;
            var step = Math.floor(bufferLength / barCount);
            var barWidth = w / barCount;
            var accentColor = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#007acc';

            for (var i = 0; i < barCount; i++) {
                var val = 0;
                for (var j = 0; j < step; j++) {
                    val += dataArray[i * step + j];
                }
                val = val / step;
                var barHeight = (val / 255) * h;
                var ratio = i / barCount;
                ctx.fillStyle = accentColor;
                ctx.globalAlpha = 0.4 + ratio * 0.6;
                ctx.fillRect(i * barWidth + 1, h - barHeight, barWidth - 2, barHeight);
            }
            ctx.globalAlpha = 1;
        }
        draw();
    }

    function stopSpectrumVisualization() {
        if (spectrumAnimId) {
            cancelAnimationFrame(spectrumAnimId);
            spectrumAnimId = null;
        }
        var canvas = document.getElementById('spectrumCanvas');
        if (canvas) {
            var ctx = canvas.getContext('2d');
            ctx.clearRect(0, 0, canvas.width, canvas.height);
        }
    }

    function startOscilloscope() {
        if (!analyserNode || !tunerState.oscilloscopeVisible) return;
        requestAnimationFrame(function () {
            _startOscilloscope();
        });
    }

    function _startOscilloscope() {
        if (!analyserNode || !tunerState.oscilloscopeVisible) return;
        var canvas = document.getElementById('oscilloscopeCanvas');
        if (!canvas) return;
        var container = canvas.parentElement;
        if (container) {
            var rect = container.getBoundingClientRect();
            if (rect.width > 0 && rect.height > 0) {
                canvas.width = Math.round(rect.width * (window.devicePixelRatio || 1));
                canvas.height = Math.round(rect.height * (window.devicePixelRatio || 1));
            }
        }
        var ctx = canvas.getContext('2d');
        var bufferLength = analyserNode.frequencyBinCount;
        var dataArray = new Uint8Array(bufferLength);

        function draw() {
            if (!tunerState.oscilloscopeVisible) return;
            oscilloscopeAnimId = requestAnimationFrame(draw);
            analyserNode.getByteTimeDomainData(dataArray);

            var w = canvas.width;
            var h = canvas.height;
            ctx.clearRect(0, 0, w, h);

            var accentColor = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#007acc';
            ctx.strokeStyle = accentColor;
            ctx.lineWidth = 2;
            ctx.beginPath();

            var sliceWidth = w / bufferLength;
            var x = 0;
            for (var i = 0; i < bufferLength; i++) {
                var v = dataArray[i] / 128.0;
                var y = (v * h) / 2;
                if (i === 0) {
                    ctx.moveTo(x, y);
                } else {
                    ctx.lineTo(x, y);
                }
                x += sliceWidth;
            }
            ctx.lineTo(w, h / 2);
            ctx.stroke();
        }
        draw();
    }

    function stopOscilloscope() {
        if (oscilloscopeAnimId) {
            cancelAnimationFrame(oscilloscopeAnimId);
            oscilloscopeAnimId = null;
        }
        var canvas = document.getElementById('oscilloscopeCanvas');
        if (canvas) {
            var ctx = canvas.getContext('2d');
            ctx.clearRect(0, 0, canvas.width, canvas.height);
        }
    }

    function drawEQCurve() {
        var canvas = document.getElementById('eqCurveCanvas');
        if (!canvas) return;
        var container = canvas.parentElement;
        if (container) {
            var rect = container.getBoundingClientRect();
            if (rect.width > 0 && rect.height > 0) {
                canvas.width = Math.round(rect.width * (window.devicePixelRatio || 1));
                canvas.height = Math.round(rect.height * (window.devicePixelRatio || 1));
            }
        }
        var ctx = canvas.getContext('2d');
        var canvasW = canvas.width;
        var canvasH = canvas.height;
        ctx.clearRect(0, 0, canvasW, canvasH);

        var midY = canvasH / 2;
        ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue('--border').trim() || '#333';
        ctx.lineWidth = 1;
        ctx.setLineDash([4, 4]);
        ctx.beginPath();
        ctx.moveTo(0, midY);
        ctx.lineTo(canvasW, midY);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.strokeStyle = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#007acc';
        ctx.lineWidth = 2;
        ctx.beginPath();

        var freqs = [];
        for (var i = 0; i < canvasW; i++) {
            freqs.push(20 * Math.pow(1000, i / canvasW));
        }

        var sampleRate = (audioCtx && audioCtx.sampleRate) ? audioCtx.sampleRate : 44100;

        for (var px = 0; px < canvasW; px++) {
            var freq = freqs[px];
            var totalGain = 0;

            for (var b = 0; b < EQ_BANDS_CONFIG.length; b++) {
                var f0 = EQ_BANDS_CONFIG[b].freq;
                var gain = tunerState.eqGains[b];
                var Q = 1.4;
                var A = Math.pow(10, gain / 40);
                var w0 = 2 * Math.PI * f0 / sampleRate;
                var cosW0 = Math.cos(w0);
                var sinW0 = Math.sin(w0);
                var alpha = sinW0 / (2 * Q);
                var a0 = 1 + alpha / A;
                var a1 = -2 * cosW0;
                var a2 = 1 - alpha / A;
                var b0 = 1 + alpha * A;
                var b1 = -2 * cosW0;
                var b2 = 1 - alpha * A;
                var omega = 2 * Math.PI * freq / sampleRate;
                var cosW = Math.cos(omega);
                var sinW = Math.sin(omega);
                var numReal = b0 + b1 * cosW + b2 * (2 * cosW * cosW - 1);
                var numImag = -(b1 * sinW + 2 * b2 * sinW * cosW);
                var denReal = a0 + a1 * cosW + a2 * (2 * cosW * cosW - 1);
                var denImag = -(a1 * sinW + 2 * a2 * sinW * cosW);
                var numMag2 = numReal * numReal + numImag * numImag;
                var denMag2 = denReal * denReal + denImag * denImag;
                var dbGain = 10 * Math.log10(numMag2 / Math.max(denMag2, 1e-30));
                totalGain += dbGain;
            }

            if (freq <= 200) {
                totalGain += tunerState.bass * (1 - freq / 200);
            }
            if (freq >= 6000) {
                totalGain += tunerState.treble * ((freq - 6000) / (20000 - 6000));
            }

            var y = midY - (totalGain / 24) * midY;
            y = Math.max(2, Math.min(canvasH - 2, y));
            if (px === 0) {
                ctx.moveTo(px, y);
            } else {
                ctx.lineTo(px, y);
            }
        }
        ctx.stroke();

        var dotRadius = 4;
        var accentColor = getComputedStyle(document.documentElement).getPropertyValue('--accent').trim() || '#007acc';
        for (var b = 0; b < EQ_BANDS_CONFIG.length; b++) {
            var f0 = EQ_BANDS_CONFIG[b].freq;
            var logPos = Math.log10(f0 / 20) / Math.log10(1000);
            var dotPx = logPos * canvasW;
            var gain = tunerState.eqGains[b];
            var y = midY - (gain / 24) * midY;
            y = Math.max(2, Math.min(canvasH - 2, y));
            ctx.fillStyle = accentColor;
            ctx.beginPath();
            ctx.arc(dotPx, y, dotRadius, 0, Math.PI * 2);
            ctx.fill();
            ctx.fillStyle = getComputedStyle(document.documentElement).getPropertyValue('--bg-secondary').trim() || '#1e1e1e';
            ctx.beginPath();
            ctx.arc(dotPx, y, dotRadius - 1.5, 0, Math.PI * 2);
            ctx.fill();
        }
    }

    function renderTunerUI() {
        var panel = document.getElementById('tunerPanel');
        if (!panel) return;

        var presetSelect = document.getElementById('eqPresetSelect');
        if (presetSelect) presetSelect.value = tunerState.currentPreset;

        var sliders = panel.querySelectorAll('.eq-slider');
        sliders.forEach(function (slider, i) {
            if (i < tunerState.eqGains.length) {
                slider.value = tunerState.eqGains[i];
                var valEl = slider.parentElement.querySelector('.eq-value');
                if (valEl) {
                    var v = tunerState.eqGains[i];
                    valEl.textContent = (v > 0 ? '+' : '') + v + ' dB';
                }
            }
        });

        var bassSlider = document.getElementById('bassSlider');
        if (bassSlider) {
            bassSlider.value = tunerState.bass;
            var bassVal = document.getElementById('bassValue');
            if (bassVal) bassVal.textContent = (tunerState.bass > 0 ? '+' : '') + tunerState.bass + ' dB';
        }

        var trebleSlider = document.getElementById('trebleSlider');
        if (trebleSlider) {
            trebleSlider.value = tunerState.treble;
            var trebleVal = document.getElementById('trebleValue');
            if (trebleVal) trebleVal.textContent = (tunerState.treble > 0 ? '+' : '') + tunerState.treble + ' dB';
        }

        var panSlider = document.getElementById('panSlider');
        if (panSlider) {
            panSlider.value = tunerState.pan;
            var panVal = document.getElementById('panValue');
            if (panVal) {
                if (tunerState.pan === 0) panVal.textContent = 'C';
                else if (tunerState.pan < 0) panVal.textContent = 'L ' + Math.abs(Math.round(tunerState.pan * 100)) + '%';
                else panVal.textContent = 'R ' + Math.round(tunerState.pan * 100) + '%';
            }
        }

        var compToggle = document.getElementById('compressorToggle');
        if (compToggle) compToggle.checked = tunerState.compressor.enabled;

        var compPanel = document.getElementById('compressorPanel');
        if (compPanel) compPanel.style.display = tunerState.compressor.enabled ? 'block' : 'none';

        if (tunerState.compressor.enabled) {
            var compSliders = {
                compThreshold: { el: document.getElementById('compThreshold'), val: document.getElementById('compThresholdVal'), fmt: function(v) { return v + ' dB'; } },
                compKnee: { el: document.getElementById('compKnee'), val: document.getElementById('compKneeVal'), fmt: function(v) { return v + ' dB'; } },
                compRatio: { el: document.getElementById('compRatio'), val: document.getElementById('compRatioVal'), fmt: function(v) { return v + ':1'; } },
                compAttack: { el: document.getElementById('compAttack'), val: document.getElementById('compAttackVal'), fmt: function(v) { return (v * 1000).toFixed(1) + ' ms'; } },
                compRelease: { el: document.getElementById('compRelease'), val: document.getElementById('compReleaseVal'), fmt: function(v) { return (v * 1000).toFixed(0) + ' ms'; } }
            };
            if (compSliders.compThreshold.el) compSliders.compThreshold.el.value = tunerState.compressor.threshold;
            if (compSliders.compThreshold.val) compSliders.compThreshold.val.textContent = compSliders.compThreshold.fmt(tunerState.compressor.threshold);
            if (compSliders.compKnee.el) compSliders.compKnee.el.value = tunerState.compressor.knee;
            if (compSliders.compKnee.val) compSliders.compKnee.val.textContent = compSliders.compKnee.fmt(tunerState.compressor.knee);
            if (compSliders.compRatio.el) compSliders.compRatio.el.value = tunerState.compressor.ratio;
            if (compSliders.compRatio.val) compSliders.compRatio.val.textContent = compSliders.compRatio.fmt(tunerState.compressor.ratio);
            if (compSliders.compAttack.el) compSliders.compAttack.el.value = tunerState.compressor.attack;
            if (compSliders.compAttack.val) compSliders.compAttack.val.textContent = compSliders.compAttack.fmt(tunerState.compressor.attack);
            if (compSliders.compRelease.el) compSliders.compRelease.el.value = tunerState.compressor.release;
            if (compSliders.compRelease.val) compSliders.compRelease.val.textContent = compSliders.compRelease.fmt(tunerState.compressor.release);
        }

        var limiterToggle = document.getElementById('limiterToggle');
        if (limiterToggle) limiterToggle.checked = tunerState.limiter.enabled;

        var limiterPanel = document.getElementById('limiterPanel');
        if (limiterPanel) limiterPanel.style.display = tunerState.limiter.enabled ? 'block' : 'none';

        if (tunerState.limiter.enabled) {
            var limThreshold = document.getElementById('limThreshold');
            var limThresholdVal = document.getElementById('limThresholdVal');
            if (limThreshold) limThreshold.value = tunerState.limiter.threshold;
            if (limThresholdVal) limThresholdVal.textContent = tunerState.limiter.threshold + ' dB';
            var limRelease = document.getElementById('limRelease');
            var limReleaseVal = document.getElementById('limReleaseVal');
            if (limRelease) limRelease.value = tunerState.limiter.release;
            if (limReleaseVal) limReleaseVal.textContent = (tunerState.limiter.release * 1000).toFixed(0) + ' ms';
        }

        var reverbToggle = document.getElementById('reverbToggle');
        if (reverbToggle) reverbToggle.checked = tunerState.reverb.enabled;

        var reverbPanel = document.getElementById('reverbPanel');
        if (reverbPanel) reverbPanel.style.display = tunerState.reverb.enabled ? 'block' : 'none';

        if (tunerState.reverb.enabled) {
            var revMix = document.getElementById('revMix');
            var revMixVal = document.getElementById('revMixVal');
            if (revMix) revMix.value = tunerState.reverb.mix;
            if (revMixVal) revMixVal.textContent = Math.round(tunerState.reverb.mix * 100) + '%';
            var revDecay = document.getElementById('revDecay');
            var revDecayVal = document.getElementById('revDecayVal');
            if (revDecay) revDecay.value = tunerState.reverb.decay;
            if (revDecayVal) revDecayVal.textContent = tunerState.reverb.decay.toFixed(1) + ' s';
            var revPreDelay = document.getElementById('revPreDelay');
            var revPreDelayVal = document.getElementById('revPreDelayVal');
            if (revPreDelay) revPreDelay.value = tunerState.reverb.preDelay;
            if (revPreDelayVal) revPreDelayVal.textContent = (tunerState.reverb.preDelay * 1000).toFixed(0) + ' ms';
        }

        var delayToggle = document.getElementById('delayToggle');
        if (delayToggle) delayToggle.checked = tunerState.delay.enabled;

        var delayPanel = document.getElementById('delayPanel');
        if (delayPanel) delayPanel.style.display = tunerState.delay.enabled ? 'block' : 'none';

        if (tunerState.delay.enabled) {
            var delTime = document.getElementById('delTime');
            var delTimeVal = document.getElementById('delTimeVal');
            if (delTime) delTime.value = tunerState.delay.time;
            if (delTimeVal) delTimeVal.textContent = (tunerState.delay.time * 1000).toFixed(0) + ' ms';
            var delFeedback = document.getElementById('delFeedback');
            var delFeedbackVal = document.getElementById('delFeedbackVal');
            if (delFeedback) delFeedback.value = tunerState.delay.feedback;
            if (delFeedbackVal) delFeedbackVal.textContent = Math.round(tunerState.delay.feedback * 100) + '%';
            var delMix = document.getElementById('delMix');
            var delMixVal = document.getElementById('delMixVal');
            if (delMix) delMix.value = tunerState.delay.mix;
            if (delMixVal) delMixVal.textContent = Math.round(tunerState.delay.mix * 100) + '%';
        }

        var crossfeedToggle = document.getElementById('crossfeedToggle');
        if (crossfeedToggle) crossfeedToggle.checked = tunerState.crossfeed.enabled;

        var crossfeedPanel = document.getElementById('crossfeedPanel');
        if (crossfeedPanel) crossfeedPanel.style.display = tunerState.crossfeed.enabled ? 'block' : 'none';

        if (tunerState.crossfeed.enabled) {
            var cfLevel = document.getElementById('cfLevel');
            var cfLevelVal = document.getElementById('cfLevelVal');
            if (cfLevel) cfLevel.value = tunerState.crossfeed.level;
            if (cfLevelVal) cfLevelVal.textContent = Math.round(tunerState.crossfeed.level * 100) + '%';
        }

        var stereoWidenToggle = document.getElementById('stereoWidenToggle');
        if (stereoWidenToggle) stereoWidenToggle.checked = tunerState.stereoWiden.enabled;

        var stereoWidenPanel = document.getElementById('stereoWidenPanel');
        if (stereoWidenPanel) stereoWidenPanel.style.display = tunerState.stereoWiden.enabled ? 'block' : 'none';

        if (tunerState.stereoWiden.enabled) {
            var swWidth = document.getElementById('swWidth');
            var swWidthVal = document.getElementById('swWidthVal');
            if (swWidth) swWidth.value = tunerState.stereoWiden.width;
            if (swWidthVal) swWidthVal.textContent = tunerState.stereoWiden.width.toFixed(1) + 'x';
        }

        var tremoloToggle = document.getElementById('tremoloToggle');
        if (tremoloToggle) tremoloToggle.checked = tunerState.tremolo.enabled;

        var tremoloPanel = document.getElementById('tremoloPanel');
        if (tremoloPanel) tremoloPanel.style.display = tunerState.tremolo.enabled ? 'block' : 'none';

        if (tunerState.tremolo.enabled) {
            var tremRate = document.getElementById('tremRate');
            var tremRateVal = document.getElementById('tremRateVal');
            if (tremRate) tremRate.value = tunerState.tremolo.rate;
            if (tremRateVal) tremRateVal.textContent = tunerState.tremolo.rate.toFixed(1) + ' Hz';
            var tremDepth = document.getElementById('tremDepth');
            var tremDepthVal = document.getElementById('tremDepthVal');
            if (tremDepth) tremDepth.value = tunerState.tremolo.depth;
            if (tremDepthVal) tremDepthVal.textContent = Math.round(tunerState.tremolo.depth * 100) + '%';
        }
    }

    const playBtn = document.getElementById('playBtn');
    const playIcon = document.getElementById('playIcon');
    const pauseIcon = document.getElementById('pauseIcon');
    const prevBtn = document.getElementById('prevBtn');
    const nextBtn = document.getElementById('nextBtn');
    const shuffleBtn = document.getElementById('shuffleBtn');
    const repeatBtn = document.getElementById('repeatBtn');
    const progressBar = document.getElementById('progressBar');
    const progressFill = document.getElementById('progressFill');
    const progressThumb = document.getElementById('progressThumb');
    const currentTimeEl = document.getElementById('currentTime');
    const totalTimeEl = document.getElementById('totalTime');
    const volumeBar = document.getElementById('volumeBar');
    const volumeFill = document.getElementById('volumeFill');
    const volumeValue = document.getElementById('volumeValue');
    const trackTitle = document.getElementById('trackTitle');
    const trackArtist = document.getElementById('trackArtist');
    const trackAlbum = document.getElementById('trackAlbum');
    const albumArt = document.getElementById('albumArt');
    const playlist = document.getElementById('playlist');
    const addFolderBtn = document.getElementById('addFolderBtn');
    const openFileBtn = document.getElementById('openFileBtn');
    const refreshLibraryBtn = document.getElementById('refreshLibraryBtn');
    const clearPlaylistBtn = document.getElementById('clearPlaylistBtn');
    const reloadExtensionBtn = document.getElementById('reloadExtensionBtn');
    const searchBar = document.getElementById('searchBar');
    const searchInput = document.getElementById('searchInput');
    const clearSearchBtn = document.getElementById('clearSearchBtn');
    const sortFieldSelect = document.getElementById('sortField');
    const sortDirBtn = document.getElementById('sortDirBtn');
    const shuffleSortBtn = document.getElementById('shuffleSortBtn');
    const audio = document.getElementById('audioPlayer');

    const noLyricsEl = document.getElementById('noLyrics');
    const lyricsLinesEl = document.getElementById('lyricsLines');

    audio.volume = (state.volume || 80) / 100;

    if (state.serverPlayStartTime) {
        serverPlayStartTime = state.serverPlayStartTime;
        serverPlayStartOffset = state.serverPlayStartOffset || 0;
        if (state.serverTime) {
            clockDrift = state.serverTime - Date.now();
        }
    }

    function generateRandomSortKeys() {
        randomSortKeys = {};
        var items = state.playlist || [];
        items.forEach(function (track) {
            randomSortKeys[track.id] = Math.random();
        });
    }

    generateRandomSortKeys();

    function getPreferences() {
        if (!state.preferences) {
            state.preferences = {
                tracks: {},
                levels: [],
                revision: 0,
                randomMode: state.randomMode || 'weighted',
                recommendationsEnabled: !!state.recommendationsEnabled,
                totalWeight: 0,
                current: null,
                orphans: [],
            };
        }
        return state.preferences;
    }

    function getTrackWeight(track) {
        if (!track) return null;
        var prefs = getPreferences();
        var views = prefs.tracks || {};
        if (views[track.id]) { return views[track.id]; }
        if (state.currentTrack && track.id === state.currentTrack.id && prefs.current) {
            return prefs.current;
        }
        var ids = Object.keys(views);
        for (var i = 0; i < ids.length; i++) {
            if (views[ids[i]].filePath === track.filePath) { return views[ids[i]]; }
        }
        return null;
    }

    function formatMultiplier(value) {
        var n = Number(value || 1);
        if (n === 0) return '0×';
        if (n < 1) return n.toPrecision(3).replace(/0+$/, '').replace(/\.$/, '') + '×';
        return (n >= 100 ? n.toFixed(0) : n.toFixed(2).replace(/0+$/, '').replace(/\.$/, '')) + '×';
    }

    function formatProbability(value) {
        var n = Number(value || 0);
        if (n <= 0) return '0%';
        if (n < 0.001) return '<0.1%';
        return (n * 100).toFixed(n < 0.01 ? 2 : 1) + '%';
    }

    function getLevelDefinition(level) {
        var levels = getPreferences().levels || [];
        for (var i = 0; i < levels.length; i++) {
            if (levels[i].level === level) return levels[i];
        }
        return { level: 'normal', label: 'Normal (same)', multiplier: 1 };
    }

    function formatTime(seconds) {
        if (!seconds || isNaN(seconds)) return '0:00';
        const m = Math.floor(seconds / 60);
        const s = Math.floor(seconds % 60);
        return m + ':' + (s < 10 ? '0' : '') + s;
    }

    function getServerNow() {
        return Date.now() + clockDrift;
    }

    function getEstimatedTime() {
        if (!state.isPlaying || !state.currentTrack) {
            return state.currentTime || 0;
        }
        if (isBackgroundPaused) {
            return state.currentTime || 0;
        }
        var serverElapsed = (getServerNow() - serverPlayStartTime) / 1000;
        return serverPlayStartOffset + serverElapsed;
    }

    function syncServerClock(stateObj) {
        if (stateObj.serverTime) {
            clockDrift = stateObj.serverTime - Date.now();
        }
        if (stateObj.serverPlayStartTime) {
            serverPlayStartTime = stateObj.serverPlayStartTime;
            serverPlayStartOffset = stateObj.serverPlayStartOffset || 0;
        }
        lastServerTimeSync = Date.now();
    }

    function startProgressLoop() {
        stopProgressLoop();
        lastRafTime = performance.now();
        function tick(now) {
            if (!state.isPlaying || isBackgroundPaused) {
                rafId = requestAnimationFrame(tick);
                return;
            }
            if (!isSeeking) {
                var estimated = getEstimatedTime();
                var duration = state.duration || audio.duration || 0;
                if (duration > 0) {
                    updateProgressUI(Math.min(estimated, duration), duration);
                }
                updateLyricsActiveLine(estimated);
            }
            if (now - lastTimeReportToServer > TIME_REPORT_INTERVAL) {
                lastTimeReportToServer = now;
                reportTimeToServer();
            }
            rafId = requestAnimationFrame(tick);
        }
        rafId = requestAnimationFrame(tick);
    }

    function stopProgressLoop() {
        if (rafId) {
            cancelAnimationFrame(rafId);
            rafId = null;
        }
    }

    function reportTimeToServer() {
        if (seekCooldown) { return; }
        if (!audio.paused && audio.duration && isFinite(audio.currentTime) && audio.currentTime > 0) {
            var audioTime = audio.currentTime;
            var serverTime = getEstimatedTime();
            var diff = Math.abs(audioTime - serverTime);
            if (diff > TIME_REPORT_THRESHOLD) {
                vscode.postMessage({ command: 'timeUpdate', time: audioTime });
            }
        }
    }

    function loadAudio(url, shouldPlay) {
        if (url && url !== lastAudioUrl) {
            lastAudioUrl = url;
            suppressAudioEvents = true;
            isInternalPause = true;
            audio.pause();
            audio.removeAttribute('src');
            audio.src = url;
            audio.load();
            audioJustEnded = false;
            audioPlayAttempted = false;
            audioReadyToPlay = false;
            isTrackEnding = false;
            currentTrackGeneration = (state.trackGeneration || 0);
            setTimeout(function () {
                suppressAudioEvents = false;
                tryBeginPlayback();
            }, 500);
            if (shouldPlay) {
                isTransitioning = true;
            }
        } else if (url && url === lastAudioUrl) {
            if (shouldPlay && audio.paused) {
                if (audio.readyState >= 2) {
                    isTransitioning = false;
                    startAudioPlayback();
                } else {
                    audio.load();
                    isTransitioning = true;
                }
            } else if (!shouldPlay && !audio.paused) {
                pauseAudioPlayback();
            }
        }
    }

    function startAudioPlayback() {
        audioPlayAttempted = true;
        var playPromise = audio.play();
        if (playPromise !== undefined) {
            playPromise.then(function () {
                isTransitioning = false;
                isTrackEnding = false;
                needsUserGesture = false;
            }).catch(function (e) {
                if (e.name === 'NotAllowedError') {
                    needsUserGesture = true;
                    isTransitioning = false;
                } else {
                    console.error('Audio play failed:', e);
                    isTransitioning = false;
                    vscode.postMessage({ command: 'playbackFailed' });
                }
            });
        }
    }

    function pauseAudioPlayback() {
        isInternalPause = true;
        audio.pause();
    }

    function tryBeginPlayback() {
        if (!isTransitioning || !state.isPlaying) {
            return;
        }
        if (audio.readyState < 2) {
            return;
        }
        if (expectedStartTime > 0 && Math.abs(audio.currentTime - expectedStartTime) > 1) {
            audio.currentTime = expectedStartTime;
            expectedStartTime = 0;
        }
        isTransitioning = false;
        startAudioPlayback();
        reportDuration();
        if (audio.duration && isFinite(audio.currentTime)) {
            serverPlayStartTime = getServerNow();
            serverPlayStartOffset = audio.currentTime;
        }
    }

    function reportDuration() {
        if (audio.duration && isFinite(audio.duration) && audio.duration > 0) {
            vscode.postMessage({ command: 'durationUpdate', duration: audio.duration });
        }
    }

    audio.addEventListener('ended', function () {
        if (suppressAudioEvents) return;
        if (isTrackEnding) return;
        var gen = state.trackGeneration || 0;
        if (gen !== currentTrackGeneration && currentTrackGeneration > 0) {
            return;
        }
        isTransitioning = true;
        audioJustEnded = true;
        isTrackEnding = true;
        vscode.postMessage({ command: 'trackEnded' });
    });

    audio.addEventListener('canplay', function () {
        audioReadyToPlay = true;
        tryBeginPlayback();
    });

    audio.addEventListener('loadeddata', function () {
        tryBeginPlayback();
    });

    audio.addEventListener('error', function () {
        if (suppressAudioEvents) return;
        console.error('Audio error:', audio.error);
        isTransitioning = false;
        vscode.postMessage({ command: 'audioError', error: audio.error ? audio.error.message : 'unknown' });
    });

    audio.addEventListener('loadedmetadata', function () {
        if (suppressAudioEvents) return;
        reportDuration();
    });

    audio.addEventListener('durationchange', function () {
        if (suppressAudioEvents) return;
        reportDuration();
    });

    audio.addEventListener('timeupdate', function () {
        if (suppressAudioEvents || isSeeking || seekCooldown) return;
        if (!audio.paused && audio.currentTime > 0 && isFinite(audio.currentTime)) {
            var serverEst = getEstimatedTime();
            var diff = Math.abs(audio.currentTime - serverEst);
            if (diff > TIME_REPORT_THRESHOLD && !isBackgroundPaused) {
                serverPlayStartTime = getServerNow();
                serverPlayStartOffset = audio.currentTime;
            }
        }
    });

    audio.addEventListener('pause', function () {
        if (suppressAudioEvents) return;
        if (audioJustEnded) {
            isInternalPause = false;
            return;
        }
        if (isTrackEnding) {
            isInternalPause = false;
            return;
        }
        if (document.hidden && !isInternalPause && state.isPlaying) {
            isBackgroundPaused = true;
            isInternalPause = false;
            vscode.postMessage({ command: 'backgroundPause' });
            return;
        }
        if (!isInternalPause && state.isPlaying && !document.hidden) {
            setTimeout(function () {
                if (isTrackEnding || audioJustEnded) return;
                if (document.hidden && !isBackgroundPaused && state.isPlaying) {
                    isBackgroundPaused = true;
                    vscode.postMessage({ command: 'backgroundPause' });
                } else if (!document.hidden && !isInternalPause && state.isPlaying && audio.paused) {
                    vscode.postMessage({ command: 'pause' });
                }
            }, 150);
        }
        isInternalPause = false;
    });

    audio.addEventListener('waiting', function () {
    });

    audio.addEventListener('playing', function () {
        if (suppressAudioEvents) return;
        isTransitioning = false;
        isTrackEnding = false;
        needsUserGesture = false;
        isBackgroundPaused = false;
        if (audio.duration && isFinite(audio.currentTime)) {
            if (isResumingFromBackground) {
                isResumingFromBackground = false;
                var targetTime = serverPlayStartOffset + (getServerNow() - serverPlayStartTime) / 1000;
                if (audio.duration && targetTime > audio.duration) {
                    targetTime = audio.duration - 0.5;
                }
                targetTime = Math.max(0, targetTime);
                var drift = targetTime - audio.currentTime;
                if (drift > 1) {
                    audio.currentTime = targetTime;
                }
            } else {
                serverPlayStartTime = getServerNow();
                serverPlayStartOffset = audio.currentTime;
            }
        }
    });

    function setupMediaSession() {
        if (!('mediaSession' in navigator)) {
            return;
        }

        navigator.mediaSession.setActionHandler('play', function () {
            vscode.postMessage({ command: 'resume' });
        });

        navigator.mediaSession.setActionHandler('pause', function () {
            vscode.postMessage({ command: 'pause' });
        });

        navigator.mediaSession.setActionHandler('nexttrack', function () {
            vscode.postMessage({ command: 'next' });
        });

        navigator.mediaSession.setActionHandler('previoustrack', function () {
            vscode.postMessage({ command: 'previous' });
        });
    }

    function updateMediaSessionMetadata() {
        if (!('mediaSession' in navigator)) {
            return;
        }

        var track = state.currentTrack;
        if (track) {
            try {
                navigator.mediaSession.metadata = new MediaMetadata({
                    title: track.title || 'Unknown',
                    artist: track.artist || 'Unknown',
                    album: track.album || 'Unknown',
                });
            } catch (e) {
            }
        }

        try {
            navigator.mediaSession.playbackState = state.isPlaying ? 'playing' : 'paused';
        } catch (e) {
        }
    }

    document.addEventListener('click', function () {
        if (needsUserGesture && state.isPlaying && audio.paused) {
            needsUserGesture = false;
            isTransitioning = true;
            startAudioPlayback();
        }
    }, true);

    function resumePlaybackIfNeeded() {
        if (state.isPlaying && audio.paused) {
            audioJustEnded = false;
            var targetUrl = state.audioUrl || lastAudioUrl;
            if (!targetUrl) { return; }
            if (state.audioUrl && state.audioUrl !== lastAudioUrl) {
                lastAudioUrl = state.audioUrl;
                suppressAudioEvents = true;
                isInternalPause = true;
                audio.pause();
                audio.removeAttribute('src');
                audio.src = state.audioUrl;
                audio.load();
                isTransitioning = true;
                suppressAudioEvents = false;
            } else if (audio.src && state.audioUrl && decodeURIComponent(audio.src).indexOf(decodeURIComponent(state.audioUrl)) === -1) {
                lastAudioUrl = state.audioUrl;
                suppressAudioEvents = true;
                isInternalPause = true;
                audio.pause();
                audio.removeAttribute('src');
                audio.src = state.audioUrl;
                audio.load();
                isTransitioning = true;
                suppressAudioEvents = false;
            } else {
                needsUserGesture = false;
                isTransitioning = true;
                if (audio.readyState >= 2) {
                    isTransitioning = false;
                    startAudioPlayback();
                } else {
                    audio.load();
                }
            }
        }
    }

    document.addEventListener('visibilitychange', function () {
        if (!document.hidden) {
            var wasBackgroundPaused = isBackgroundPaused;
            if (isBackgroundPaused) {
                isBackgroundPaused = false;
            }

            var estimated;
            if (wasBackgroundPaused && state.isPlaying && !audio.paused
                && audio.currentTime > 0 && isFinite(audio.currentTime)) {
                estimated = audio.currentTime;
            } else {
                estimated = getEstimatedTime();
            }

            var duration = state.duration || audio.duration || 0;
            if (duration > 0 && estimated > duration) {
                estimated = Math.min(estimated, duration - 0.5);
            }
            if (duration > 0 && !isSeeking) {
                updateProgressUI(Math.min(estimated, duration), duration);
            }
            updateLyricsActiveLine(estimated);

            if (wasBackgroundPaused && state.isPlaying) {
                isResumingFromBackground = true;
                vscode.postMessage({ command: 'backgroundResume', time: estimated });
            }
            if (state.isPlaying) {
                serverPlayStartTime = getServerNow();
                serverPlayStartOffset = estimated;
            }
            resumePlaybackIfNeeded();

            setTimeout(function () {
                if (isResumingFromBackground) {
                    isResumingFromBackground = false;
                }
            }, 2000);

            setTimeout(function () {
                var est = getEstimatedTime();
                var dur = state.duration || audio.duration || 0;
                if (dur > 0 && est > dur) {
                    est = Math.min(est, dur - 0.5);
                }
                if (dur > 0 && !isSeeking) {
                    updateProgressUI(Math.min(est, dur), dur);
                }
                resumePlaybackIfNeeded();
            }, 150);
            setTimeout(function () {
                syncProgressFromServer();
            }, 800);
        } else {
            if (state.isPlaying && !audio.paused) {
                isBackgroundPaused = true;
                vscode.postMessage({ command: 'backgroundPause' });
            }
        }
    });

    function syncProgressFromServer() {
        var estimated = getEstimatedTime();
        var duration = state.duration || audio.duration || 0;
        if (duration > 0) {
            if (!isSeeking) {
                updateProgressUI(Math.min(estimated, duration), duration);
            }
            updateLyricsActiveLine(estimated);
        }
        if (!audio.paused && audio.duration && isFinite(audio.currentTime)) {
            var diff = Math.abs(audio.currentTime - estimated);
            if (diff > AUDIO_SEEK_THRESHOLD && !isTrackEnding && !seekCooldown) {
                lastSeekTime = Date.now();
                seekCooldown = true;
                audio.currentTime = Math.min(estimated, audio.duration);
                setTimeout(function () {
                    seekCooldown = false;
                }, SEEK_COOLDOWN_MS);
            }
        }
    }

    function updateProgressUI(currentTime, duration) {
        if (!isSeeking && duration > 0 && isFinite(duration) && isFinite(currentTime)) {
            var clampedTime = Math.min(Math.max(currentTime, 0), duration);
            const progress = Math.min((clampedTime / duration) * 100, 100);
            progressFill.style.width = progress + '%';
            progressThumb.style.left = progress + '%';
            currentTimeEl.textContent = formatTime(clampedTime);
        }
        if (isFinite(duration) && duration > 0) {
            totalTimeEl.textContent = formatTime(duration);
        }
    }

    function updatePlayerInfo() {
        const track = state.currentTrack;

        var weightBadge = document.getElementById('currentWeightBadge');
        if (track) {
            trackTitle.textContent = track.title || 'Unknown';
            trackArtist.textContent = track.artist || '-';
            trackAlbum.textContent = track.album || '-';

            var currentWeight = getTrackWeight(track);
            if (weightBadge) {
                if (state.randomMode === 'uniform') {
                    weightBadge.textContent = 'Uniform · 1.00×';
                    weightBadge.className = 'current-weight-badge normal';
                } else if (currentWeight) {
                    var badge = 'Weight ' + formatMultiplier(currentWeight.multiplier);
                    if (currentWeight.recommendationFactor && currentWeight.recommendationFactor !== 1) {
                        badge += ' · smart ' + formatMultiplier(currentWeight.recommendationFactor);
                    }
                    if (currentWeight.effectiveWeight !== currentWeight.multiplier) {
                        badge += ' · effective ' + formatMultiplier(currentWeight.effectiveWeight);
                    }
                    weightBadge.textContent = badge;
                    weightBadge.className = 'current-weight-badge ' + (currentWeight.level || 'normal');
                } else {
                    weightBadge.textContent = 'Weight 1.00×';
                    weightBadge.className = 'current-weight-badge normal';
                }
                weightBadge.style.display = '';
            }

            if (track.albumArt) {
                albumArt.innerHTML = '<img src="' + track.albumArt + '" alt="album art">';
            } else {
                albumArt.innerHTML = '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 3v10.55c-.59-.34-1.27-.55-2-.55C7.79 13 6 14.79 6 17s1.79 4 4 4 4-1.79 4-4V7h4V3h-6z"/></svg>';
            }
        } else {
            trackTitle.textContent = 'No track selected';
            if (weightBadge) { weightBadge.style.display = 'none'; }
            trackArtist.textContent = '-';
            trackAlbum.textContent = '-';
            albumArt.innerHTML = '<svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 3v10.55c-.59-.34-1.27-.55-2-.55C7.79 13 6 14.79 6 17s1.79 4 4 4 4-1.79 4-4V7h4V3h-6z"/></svg>';
        }

        if (state.isPlaying) {
            playIcon.style.display = 'none';
            pauseIcon.style.display = 'block';
        } else {
            playIcon.style.display = 'block';
            pauseIcon.style.display = 'none';
        }

        if (!isVolumeSeeking) {
            volumeFill.style.width = state.volume + '%';
            volumeValue.textContent = state.volume + '%';
        }

        shuffleBtn.classList.toggle('active', state.shuffle);
        repeatBtn.classList.toggle('active', state.repeat !== 'none');
        shuffleSortBtn.classList.toggle('active', sortField === 'random');

        if (state.repeat === 'one') {
            repeatBtn.innerHTML = '<svg viewBox="0 0 24 24"><path d="M7 7h10v3l4-4-4-4v3H5v6h2V7zm10 10H7v-3l-4 4 4 4v-3h12v-6h-2v4z"/><text x="12" y="15" text-anchor="middle" font-size="8" fill="currentColor">1</text></svg>';
        } else {
            repeatBtn.innerHTML = '<svg viewBox="0 0 24 24"><path d="M7 7h10v3l4-4-4-4v3H5v6h2V7zm10 10H7v-3l-4 4 4 4v-3h12v-6h-2v4z"/></svg>';
        }

        var metaPanel = document.getElementById('metadataPanel');
        if (metaPanel && metaPanel.style.display === 'flex') {
            var metaTrack = state.currentTrack;
            var metaTrackId = metaTrack ? metaTrack.id : null;
            if (metaTrackId !== metadataEditorTrackId) {
                loadMetadataEditor();
            }
        }
    }

    function renderLyrics() {
        var lyrics = state.lyrics;
        currentLyrics = lyrics;

        if (!lyrics || !lyrics.lines || lyrics.lines.length === 0) {
            noLyricsEl.style.display = 'flex';
            lyricsLinesEl.style.display = 'none';
            lyricsLinesEl.innerHTML = '';
            return;
        }

        noLyricsEl.style.display = 'none';
        lyricsLinesEl.style.display = 'block';

        var html = '';
        lyrics.lines.forEach(function (line, index) {
            html += '<div class="lyric-line" data-index="' + index + '" data-time="' + line.time + '">';
            html += '<div class="lyric-original">' + escapeHtml(line.text) + '</div>';
            if (line.romaji) {
                html += '<div class="lyric-romaji">' + escapeHtml(line.romaji) + '</div>';
            }
            if (line.translation) {
                html += '<div class="lyric-translation">' + escapeHtml(line.translation) + '</div>';
            }
            html += '</div>';
        });

        lyricsLinesEl.innerHTML = html;

        lyricsLinesEl.querySelectorAll('.lyric-line').forEach(function (el) {
            el.addEventListener('click', function () {
                var time = parseFloat(el.dataset.time);
                vscode.postMessage({ command: 'seekLyrics', time: time });
            });
        });

        lyricsActiveLineIndex = -1;
        updateLyricsActiveLine(getEstimatedTime());
    }

    function updateLyricsActiveLine(time) {
        if (!currentLyrics || !currentLyrics.lines || currentLyrics.lines.length === 0) {
            return;
        }

        var newActiveIndex = -1;
        for (var i = currentLyrics.lines.length - 1; i >= 0; i--) {
            if (time >= currentLyrics.lines[i].time) {
                newActiveIndex = i;
                break;
            }
        }

        if (newActiveIndex === lyricsActiveLineIndex) {
            return;
        }

        lyricsActiveLineIndex = newActiveIndex;

        var lines = lyricsLinesEl.querySelectorAll('.lyric-line');
        lines.forEach(function (el, index) {
            el.classList.remove('active', 'nearby');
            if (index === lyricsActiveLineIndex) {
                el.classList.add('active');
            } else if (Math.abs(index - lyricsActiveLineIndex) <= 2) {
                el.classList.add('nearby');
            }
        });

        if (lyricsActiveLineIndex >= 0 && lines[lyricsActiveLineIndex]) {
            lines[lyricsActiveLineIndex].scrollIntoView({
                behavior: 'smooth',
                block: 'center',
            });
        }
    }

    function needsFullRerender() {
        const items = getFilteredAndSortedItems();
        const currentPlayingId = state.currentTrack ? state.currentTrack.id : '';
        const currentPlayingState = state.isPlaying;

        if (currentTab !== lastRenderedTab) return true;
        if (items.length !== lastRenderedTrackCount) return true;
        if (currentPlayingId !== lastPlayingTrackId) return true;
        if (currentPlayingState !== lastPlayingState) return true;
        var prefRevision = getPreferences().revision || 0;
        if (prefRevision !== lastPreferenceRevision) return true;

        return false;
    }

    var FORMAT_QUALITY = {
        'flac': 80,
        'wav': 70,
        'aiff': 70,
        'm4a': 50,
        'aac': 50,
        'ogg': 40,
        'opus': 40,
        'mp3': 30,
        'wma': 20,
        'mp4': 30,
    };

    function getQualityScore(track) {
        var score = 0;
        var fmt = (track.format || '').toLowerCase();
        score += FORMAT_QUALITY[fmt] || 10;
        if (track.sampleRate) {
            score += track.sampleRate / 1000;
        }
        if (track.bitDepth) {
            score += track.bitDepth;
        }
        if (track.bitrate) {
            score += track.bitrate / 10000;
        }
        return score;
    }

    function getFilteredAndSortedItems() {
        var items;
        if (currentTab === 'all') {
            items = state.playlist || [];
        } else if (currentTab === 'queue') {
            items = state.queue || [];
        } else if (currentTab === 'history') {
            items = state.history || [];
        } else if (currentTab === 'folders') {
            items = state.playlist || [];
        } else if (currentTab === 'weights') {
            items = state.playlist || [];
        } else {
            items = [];
        }

        if (searchQuery) {
            var lowerQuery = searchQuery.toLowerCase().trim();
            var queryWords = lowerQuery.split(/\s+/).filter(function (w) { return w.length > 0; });
            items = items.filter(function (track) {
                var titleLower = (track.title || '').toLowerCase();
                var artistLower = (track.artist || '').toLowerCase();
                var albumLower = (track.album || '').toLowerCase();
                var fileLower = (track.fileName || '').toLowerCase();
                if (titleLower.includes(lowerQuery) || artistLower.includes(lowerQuery) || albumLower.includes(lowerQuery) || fileLower.includes(lowerQuery)) {
                    return true;
                }
                for (var i = 0; i < queryWords.length; i++) {
                    var w = queryWords[i];
                    if (titleLower.includes(w) || artistLower.includes(w) || albumLower.includes(w) || fileLower.includes(w)) {
                        return true;
                    }
                }
                return false;
            });
        }

        if (currentTab === 'folders') {
            return items;
        }

        if (currentTab === 'history') {
            if (!sortAscending) {
                items = items.slice().reverse();
            }
            return items;
        }

        if (sortField === 'random') {
            var sorted = items.slice();
            sorted.sort(function (a, b) {
                var keyA = randomSortKeys[a.id];
                var keyB = randomSortKeys[b.id];
                if (keyA === undefined) {
                    randomSortKeys[a.id] = Math.random();
                    keyA = randomSortKeys[a.id];
                }
                if (keyB === undefined) {
                    randomSortKeys[b.id] = Math.random();
                    keyB = randomSortKeys[b.id];
                }
                return keyA - keyB;
            });
            items = sorted;
        } else if (sortField !== 'default') {
            var sorted = items.slice();
            sorted.sort(function (a, b) {
                var cmp = 0;
                switch (sortField) {
                    case 'name':
                        cmp = (a.title || '').localeCompare(b.title || '');
                        break;
                    case 'dateAdded':
                        cmp = ((a.dateAdded || 0) - (b.dateAdded || 0));
                        break;
                    case 'dateModified':
                        cmp = ((a.dateModified || 0) - (b.dateModified || 0));
                        break;
                    case 'quality':
                        cmp = (getQualityScore(a) - getQualityScore(b));
                        break;
                    case 'duration':
                        cmp = ((a.duration || 0) - (b.duration || 0));
                        break;
                    case 'probabilityAsc':
                        cmp = ((getTrackWeight(a) || {}).probability || 0) - ((getTrackWeight(b) || {}).probability || 0);
                        break;
                    case 'probabilityDesc':
                        cmp = ((getTrackWeight(b) || {}).probability || 0) - ((getTrackWeight(a) || {}).probability || 0);
                        break;
                    default:
                        cmp = 0;
                }
                return sortAscending ? cmp : -cmp;
            });
            items = sorted;
        }

        return items;
    }

    function renderPlaylist() {
        if (currentTab === 'folders') {
            renderFoldersView();
            lastRenderedTab = currentTab;
            return;
        }
        if (currentTab === 'weights') {
            renderWeightsView();
            return;
        }

        const items = getFilteredAndSortedItems();
        const currentPlayingId = state.currentTrack ? state.currentTrack.id : '';

        if (!needsFullRerender()) {
            return;
        }

        lastRenderedTrackCount = items.length;
        lastRenderedTab = currentTab;
        lastPlayingTrackId = currentPlayingId;
        lastPlayingState = state.isPlaying;
        lastPreferenceRevision = getPreferences().revision || 0;

        if (items.length === 0) {
            var msg, hint;
            if (searchQuery) {
                msg = 'No results for "' + escapeHtml(searchQuery) + '"';
                hint = 'Try a different search term';
            } else if (currentTab === 'all') {
                msg = 'No tracks in library';
                hint = 'Add a music folder to get started';
            } else if (currentTab === 'history') {
                msg = 'History is empty';
                hint = 'Played tracks will appear here';
            } else {
                msg = 'Queue is empty';
                hint = 'Right-click a track to add to queue';
            }
            playlist.innerHTML = '<div class="playlist-empty"><svg viewBox="0 0 24 24" fill="currentColor"><path d="M12 3v10.55c-.59-.34-1.27-.55-2-.55C7.79 13 6 14.79 6 17s1.79 4 4 4 4-1.79 4-4V7h4V3h-6z"/></svg><p>' + msg + '</p><p class="hint">' + hint + '</p></div>';
            return;
        }

        var html = '';
        items.forEach(function (track, index) {
            var isPlaying = currentPlayingId === track.id;
            html += '<div class="playlist-item' + (isPlaying ? ' playing' : '') + '" data-track-id="' + track.id + '" data-index="' + index + '">';
            html += '<div class="item-index">';
            if (isPlaying && state.isPlaying) {
                html += '<div class="playing-indicator"><div class="bar"></div><div class="bar"></div><div class="bar"></div></div>';
            } else {
                html += (index + 1);
            }
            html += '</div>';
            html += '<div class="item-info">';
            html += '<div class="item-title">' + escapeHtml(track.title) + '</div>';
            var metaParts = [];
            if (track.artist && track.artist !== 'Unknown') {
                metaParts.push(escapeHtml(track.artist));
            }
            if (track.format) {
                metaParts.push('<span class="item-format">' + escapeHtml(track.format.toUpperCase()) + '</span>');
            }
            if (track.sampleRate && track.sampleRate >= 44100) {
                var sr = track.sampleRate >= 1000 ? (track.sampleRate / 1000).toFixed(1).replace(/\.0$/, '') + 'kHz' : track.sampleRate + 'Hz';
                metaParts.push(sr);
            }
            if (track.bitDepth) {
                metaParts.push(track.bitDepth + 'bit');
            }
            if (metaParts.length > 0) {
                html += '<div class="item-artist">' + metaParts.join(' · ') + '</div>';
            }
            html += '</div>';
            var probText;
            var probTitle;
            if (state.randomMode === 'uniform') {
                probText = 'uniform';
                probTitle = 'Pure random mode: weights are not used';
            } else if ((state.queue || []).length > 0) {
                probText = 'queued';
                probTitle = 'Queue is active; weighted random is used only when the queue is empty';
            } else {
                var weightView = getTrackWeight(track);
                probText = weightView ? formatProbability(weightView.probability) : '0%';
                probTitle = 'Chance of being picked next when the queue is empty';
            }
            html += '<div class="item-probability" title="' + probTitle + '">' + probText + '</div>';
            if (track.duration > 0) {
                html += '<div class="item-duration">' + formatTime(track.duration) + '</div>';
            }
            html += '<div class="item-actions">';
            html += '<button class="item-action-btn" data-action="playNext" data-track-id="' + track.id + '" title="Play Next"><svg viewBox="0 0 24 24"><path d="M7 7h10v3l4-4-4-4v3H5v6h2V7zm10 10H7v-3l-4 4 4 4v-3h12v-6h-2v4z"/></svg></button>';
            html += '<button class="item-action-btn" data-action="addToQueue" data-track-id="' + track.id + '" title="Add to Queue"><svg viewBox="0 0 24 24"><path d="M19 13h-6v6h-2v-6H5v-2h6V5h2v6h6v2z"/></svg></button>';
            html += '</div>';
            html += '</div>';
        });

        playlist.innerHTML = html;

        playlist.querySelectorAll('.playlist-item').forEach(function (item) {
            item.addEventListener('click', function (e) {
                if (e.target.closest('.item-action-btn')) return;
                var trackId = item.dataset.trackId;
                vscode.postMessage({ command: 'playTrack', trackId: trackId });
            });
            item.addEventListener('contextmenu', function (e) {
                e.preventDefault();
                e.stopPropagation();
                var trackId = item.dataset.trackId;
                var renderedIndex = parseInt(item.dataset.index, 10);
                var track = findTrackById(trackId);
                if (track) {
                    showContextMenu(e.clientX, e.clientY, track, currentTab, renderedIndex);
                }
            });
        });

        playlist.querySelectorAll('.item-action-btn').forEach(function (btn) {
            btn.addEventListener('click', function (e) {
                e.stopPropagation();
                var action = btn.dataset.action;
                var trackId = btn.dataset.trackId;
                vscode.postMessage({ command: action, trackId: trackId });
            });
        });
    }

    function getSelectedWeightTrackIds() {
        return Object.keys(selectedWeightTrackIds).filter(function (id) { return !!selectedWeightTrackIds[id]; });
    }

    function renderWeightsView() {
        if (lastRenderedTab !== 'weights') {
            lastWeightSignature = '';
        }
        var prefs = getPreferences();
        var levels = (prefs.levels && prefs.levels.length)
            ? prefs.levels
            : [{ level: 'normal', label: 'Normal (same)', multiplier: 1 }];
        var tracks = getFilteredAndSortedItems();
        var extraTracks = [];
        var appendExtraTrack = function (candidate) {
            if (!candidate) { return; }
            var exists = tracks.some(function (t) {
                return t.id === candidate.id || t.filePath === candidate.filePath;
            }) || extraTracks.some(function (t) {
                return t.id === candidate.id || t.filePath === candidate.filePath;
            });
            if (!exists) { extraTracks.push(candidate); }
        };
        appendExtraTrack(state.currentTrack);
        if (focusWeightTrackId) {
            appendExtraTrack(findTrackById(focusWeightTrackId));
        }
        if (extraTracks.length > 0) {
            tracks = extraTracks.concat(tracks);
        }
        var selectedIds = getSelectedWeightTrackIds().sort();
        var selectedCount = selectedIds.length;
        var mode = state.randomMode || 'weighted';
        var queueActive = (state.queue || []).length > 0;

        var signature = [
            prefs.revision || 0,
            mode,
            state.recommendationsEnabled ? 'smart' : 'plain',
            queueActive ? 'queued' : 'free',
            weightBulkLevel,
            sortField,
            sortAscending ? 'asc' : 'desc',
            levels.map(function (d) { return d.level; }).join(','),
            (prefs.orphans || []).length,
            selectedIds.join(','),
            tracks.map(function (t) { return t.id + ':' + (t.title || '') + ':' + (t.artist || ''); }).join('|'),
        ].join('~~');
        if (signature === lastWeightSignature && !focusWeightTrackId) {
            lastRenderedTab = currentTab;
            return;
        }

        var levelOptions = '';
        levels.forEach(function (def) {
            levelOptions += '<option value="' + escapeHtml(def.level) + '"' + (def.level === weightBulkLevel ? ' selected' : '') + '>' + escapeHtml(def.label) + ' · ' + formatMultiplier(def.multiplier) + '</option>';
        });

        var html = '<div class="weight-manager">';
        html += '<div class="weight-toolbar">';
        html += '<div class="weight-toolbar-row">';
        html += '<label for="weightRandomMode">Random mode</label>';
        html += '<select id="weightRandomMode"><option value="weighted"' + (mode === 'weighted' ? ' selected' : '') + '>Weighted</option><option value="uniform"' + (mode === 'uniform' ? ' selected' : '') + '>Pure random</option></select>';
        html += '<label class="weight-check"><input type="checkbox" id="recommendationsToggle"' + (state.recommendationsEnabled ? ' checked' : '') + '> Smart recommendations</label>';
        html += '</div>';
        html += '<div class="weight-toolbar-row">';
        html += '<select id="weightBulkLevel">' + levelOptions + '</select>';
        html += '<button class="weight-btn" id="weightBulkApply">Apply to selected (' + selectedCount + ')</button>';
        html += '<button class="weight-btn" id="weightBulkRaise">Raise</button>';
        html += '<button class="weight-btn" id="weightBulkLower">Lower</button>';
        html += '<button class="weight-btn" id="weightResetSelected">Reset selected</button>';
        html += '</div>';
        html += '<div class="weight-toolbar-row">';
        html += '<button class="weight-btn" id="weightPurge">Purge stale</button>';
        html += '<button class="weight-btn" id="weightExport">Export JSON</button>';
        html += '<button class="weight-btn" id="weightImport">Import JSON</button>';
        html += '<button class="weight-btn danger" id="weightClearAll">Clear all</button>';
        html += '</div>';
        html += '<div class="weight-summary">' + tracks.length + ' tracks · total next-track weight ' + (prefs.totalWeight || 0).toFixed(3) + ' · manual rules ' + ((prefs.orphans && prefs.orphans.length) || 0) + ' stale</div>';
        html += '</div>';

        html += '<div class="weight-table">';
        html += '<div class="weight-row weight-row-header"><input type="checkbox" id="weightSelectAll"><span>Track</span><span>Level</span><span>Multiplier</span><span>Next chance</span><span>Smart</span><span>Actions</span></div>';
        tracks.forEach(function (track) {
            var view = getTrackWeight(track) || { level: 'normal', multiplier: 1, probability: 0, recommendationFactor: 1, manual: false };
            var selected = !!selectedWeightTrackIds[track.id];
            var selectedAttr = selected ? ' checked' : '';
            html += '<div class="weight-row" data-track-id="' + escapeHtml(track.id) + '" data-file-path="' + escapeHtml(track.filePath || '') + '">';
            html += '<input type="checkbox" class="weight-select" data-track-id="' + escapeHtml(track.id) + '"' + selectedAttr + '>';
            html += '<div class="weight-track"><div class="weight-track-title">' + escapeHtml(track.title || track.fileName) + '</div><div class="weight-track-artist">' + escapeHtml(track.artist || '') + '</div></div>';
            html += '<select class="weight-level" data-track-id="' + escapeHtml(track.id) + '">';
            levels.forEach(function (def) {
                html += '<option value="' + escapeHtml(def.level) + '"' + (def.level === view.level ? ' selected' : '') + '>' + escapeHtml(def.label) + '</option>';
            });
            html += '</select>';
            html += '<input class="weight-custom" type="number" min="0.0001" step="any" value="' + Number(view.multiplier || 1) + '"' + (view.level === 'custom' ? '' : ' disabled') + '>';
            var probText = mode === 'uniform' ? 'uniform' : (queueActive ? 'queued' : formatProbability(view.probability));
            html += '<span class="weight-probability">' + probText + '</span>';
            html += '<span class="weight-smart">' + (view.manual ? 'locked' : formatMultiplier(view.recommendationFactor)) + '</span>';
            html += '<span class="weight-actions">';
            html += '<button class="weight-icon-btn" data-weight-action="raise" title="Raise">▲</button>';
            html += '<button class="weight-icon-btn" data-weight-action="lower" title="Lower">▼</button>';
            html += '<button class="weight-icon-btn" data-weight-action="reset" title="Reset">↺</button>';
            html += '</span>';
            html += '</div>';
        });
        html += '</div>';
        html += '</div>';

        playlist.innerHTML = html;
        lastRenderedTrackCount = tracks.length;
        lastRenderedTab = currentTab;
        lastPlayingTrackId = state.currentTrack ? state.currentTrack.id : '';
        lastPlayingState = state.isPlaying;
        lastPreferenceRevision = prefs.revision || 0;

        var modeSelect = document.getElementById('weightRandomMode');
        if (modeSelect) {
            modeSelect.addEventListener('change', function () {
                vscode.postMessage({ command: 'setRandomMode', mode: modeSelect.value });
            });
        }

        var recToggle = document.getElementById('recommendationsToggle');
        if (recToggle) {
            recToggle.addEventListener('change', function () {
                vscode.postMessage({ command: 'setRecommendationsEnabled', enabled: !!recToggle.checked });
            });
        }

        var bulkLevelSelect = document.getElementById('weightBulkLevel');
        if (bulkLevelSelect) {
            bulkLevelSelect.addEventListener('change', function () {
                weightBulkLevel = bulkLevelSelect.value;
            });
        }

        var selectAll = document.getElementById('weightSelectAll');
        if (selectAll) {
            selectAll.addEventListener('change', function () {
                tracks.forEach(function (track) { selectedWeightTrackIds[track.id] = !!selectAll.checked; });
                renderWeightsView();
            });
        }

        playlist.querySelectorAll('.weight-select').forEach(function (el) {
            el.addEventListener('change', function () {
                selectedWeightTrackIds[el.dataset.trackId] = !!el.checked;
                renderWeightsView();
            });
        });

        playlist.querySelectorAll('.weight-level').forEach(function (el) {
            el.addEventListener('change', function () {
                var row = el.closest('.weight-row');
                var custom = row ? row.querySelector('.weight-custom') : null;
                var customValue = custom ? Number(custom.value) : 1;
                vscode.postMessage({
                    command: 'setTrackPreference',
                    trackId: el.dataset.trackId,
                    level: el.value,
                    customMultiplier: el.value === 'custom' ? customValue : undefined,
                });
                if (custom) { custom.disabled = el.value !== 'custom'; }
            });
        });

        playlist.querySelectorAll('.weight-custom').forEach(function (el) {
            el.addEventListener('change', function () {
                if (Number(el.value) > 0) {
                    vscode.postMessage({ command: 'setTrackPreference', trackId: el.dataset.trackId, level: 'custom', customMultiplier: Number(el.value) });
                }
            });
        });

        playlist.querySelectorAll('.weight-icon-btn').forEach(function (el) {
            el.addEventListener('click', function () {
                var action = el.dataset.weightAction;
                var trackId = el.closest('.weight-row') ? el.closest('.weight-row').dataset.trackId : '';
                if (!trackId) { return; }
                if (action === 'raise' || action === 'lower') {
                    vscode.postMessage({ command: 'stepTrackPreference', trackId: trackId, direction: action === 'raise' ? 1 : -1 });
                } else if (action === 'reset') {
                    vscode.postMessage({ command: 'resetTrackPreference', trackId: trackId });
                }
            });
        });

        var bulkApply = document.getElementById('weightBulkApply');
        if (bulkApply) {
            bulkApply.addEventListener('click', function () {
                var ids = getSelectedWeightTrackIds();
                var levelSelect = document.getElementById('weightBulkLevel');
                if (ids.length === 0 || !levelSelect) { return; }
                vscode.postMessage({ command: 'setTrackPreferences', trackIds: ids, level: levelSelect.value });
                selectedWeightTrackIds = {};
            });
        }

        ['raise', 'lower'].forEach(function (direction) {
            var btn = document.getElementById(direction === 'raise' ? 'weightBulkRaise' : 'weightBulkLower');
            if (!btn) { return; }
            btn.addEventListener('click', function () {
                getSelectedWeightTrackIds().forEach(function (id) {
                    vscode.postMessage({ command: 'stepTrackPreference', trackId: id, direction: direction === 'raise' ? 1 : -1 });
                });
            });
        });

        var resetSelected = document.getElementById('weightResetSelected');
        if (resetSelected) {
            resetSelected.addEventListener('click', function () {
                getSelectedWeightTrackIds().forEach(function (id) {
                    vscode.postMessage({ command: 'resetTrackPreference', trackId: id });
                });
                selectedWeightTrackIds = {};
            });
        }

        var purgeBtn = document.getElementById('weightPurge');
        if (purgeBtn) {
            purgeBtn.addEventListener('click', function () {
                if (window.confirm('Remove weight rules whose files no longer exist? Rules for temporarily unavailable files are kept.')) {
                    vscode.postMessage({ command: 'purgeStalePreferences' });
                }
            });
        }

        var exportBtn = document.getElementById('weightExport');
        if (exportBtn) { exportBtn.addEventListener('click', function () { vscode.postMessage({ command: 'exportPreferences' }); }); }

        var importBtn = document.getElementById('weightImport');
        if (importBtn) { importBtn.addEventListener('click', function () { vscode.postMessage({ command: 'importPreferences' }); }); }

        var clearBtn = document.getElementById('weightClearAll');
        if (clearBtn) {
            clearBtn.addEventListener('click', function () {
                if (window.confirm('Clear all random weight preferences? This cannot be undone.')) {
                    vscode.postMessage({ command: 'clearAllPreferences' });
                }
            });
        }

        lastWeightSignature = signature;

        if (focusWeightTrackId) {
            var row = playlist.querySelector('.weight-row[data-track-id="' + focusWeightTrackId + '"]');
            if (!row) {
                var focusTrack = findTrackById(focusWeightTrackId);
                if (focusTrack && focusTrack.filePath) {
                    var rows = playlist.querySelectorAll('.weight-row');
                    for (var i = 0; i < rows.length; i++) {
                        if (rows[i].dataset.filePath === focusTrack.filePath) {
                            row = rows[i];
                            break;
                        }
                    }
                }
            }
            if (row) {
                var levelSelect = row.querySelector('.weight-level');
                var customInput = row.querySelector('.weight-custom');
                if (levelSelect) { levelSelect.value = 'custom'; }
                if (customInput) {
                    customInput.disabled = false;
                    customInput.focus();
                    customInput.select();
                }
                row.scrollIntoView({ block: 'nearest' });
            }
            focusWeightTrackId = '';
        }
    }

    function renderFoldersView() {
        var folders = state.musicFolders || [];
        var allTracks = state.playlist || [];
        var currentPlayingId = state.currentTrack ? state.currentTrack.id : '';

        if (folders.length === 0) {
            playlist.innerHTML = '<div class="playlist-empty"><svg viewBox="0 0 24 24" fill="currentColor"><path d="M20 6h-8l-2-2H4c-1.11 0-1.99.89-1.99 2L2 18c0 1.11.89 2 2 2h16c1.11 0 2-.89 2-2V8c0-1.11-.89-2-2-2zm-1 8h-3v3h-2v-3h-3v-2h3V9h2v3h3v2z"/></svg><p>No folders added</p><p class="hint">Click + to add a music folder</p></div>';
            return;
        }

        var html = '';
        folders.forEach(function (folderPath) {
            var folderName = folderPath.split(/[/\\]/).pop();
            var folderTracks = allTracks.filter(function (t) { return t.filePath.startsWith(folderPath); });
            var isExpanded = expandedFolders[folderPath] !== false;
            var filteredTracks = folderTracks;

            if (searchQuery) {
                var lowerQuery = searchQuery.toLowerCase().trim();
                var queryWords = lowerQuery.split(/\s+/).filter(function (w) { return w.length > 0; });
                filteredTracks = folderTracks.filter(function (track) {
                    var titleLower = (track.title || '').toLowerCase();
                    var artistLower = (track.artist || '').toLowerCase();
                    var albumLower = (track.album || '').toLowerCase();
                    var fileLower = (track.fileName || '').toLowerCase();
                    if (titleLower.includes(lowerQuery) || artistLower.includes(lowerQuery) || albumLower.includes(lowerQuery) || fileLower.includes(lowerQuery)) return true;
                    for (var i = 0; i < queryWords.length; i++) {
                        var w = queryWords[i];
                        if (titleLower.includes(w) || artistLower.includes(w) || albumLower.includes(w) || fileLower.includes(w)) return true;
                    }
                    return false;
                });
            }

            html += '<div class="folder-group">';
            html += '<div class="folder-header" data-folder-path="' + escapeHtml(folderPath) + '">';
            html += '<svg class="folder-chevron' + (isExpanded ? ' expanded' : '') + '" viewBox="0 0 24 24"><path d="M7 10l5 5 5-5z"/></svg>';
            html += '<svg class="folder-icon" viewBox="0 0 24 24"><path d="M20 6h-8l-2-2H4c-1.11 0-1.99.89-1.99 2L2 18c0 1.11.89 2 2 2h16c1.11 0 2-.89 2-2V8c0-1.11-.89-2-2-2z"/></svg>';
            html += '<span class="folder-name">' + escapeHtml(folderName) + '</span>';
            html += '<span class="folder-count">(' + folderTracks.length + ')</span>';
            html += '<div class="folder-actions">';
            html += '<button class="folder-action-btn" data-action="reloadFolder" data-folder-path="' + escapeHtml(folderPath) + '" title="Reload Folder"><svg viewBox="0 0 24 24"><path d="M17.65 6.35C16.2 4.9 14.21 4 12 4c-4.42 0-7.99 3.58-7.99 8s3.57 8 7.99 8c3.73 0 6.84-2.55 7.73-6h-2.08c-.81 2.55-2.98 4-5.65 4-3.31 0-6-2.69-6-6s2.69-6 6-6c1.66 0 3.14.69 4.22 1.78L13 11h7V4l-2.35 2.35z"/></svg></button>';
            html += '<button class="folder-action-btn" data-action="removeFolder" data-folder-path="' + escapeHtml(folderPath) + '" title="Remove Folder"><svg viewBox="0 0 24 24"><path d="M19 6.41L17.59 5 12 10.59 6.41 5 5 6.41 10.59 12 5 17.59 6.41 19 12 13.41 17.59 19 19 17.59 13.41 12z"/></svg></button>';
            html += '</div></div>';

            if (isExpanded) {
                html += '<div class="folder-tracks">';
                if (filteredTracks.length === 0) {
                    html += '<div class="folder-empty">' + (searchQuery ? 'No matching tracks' : 'No music files found') + '</div>';
                } else {
                    filteredTracks.forEach(function (track, index) {
                        var isPlaying = currentPlayingId === track.id;
                        html += '<div class="playlist-item' + (isPlaying ? ' playing' : '') + '" data-track-id="' + track.id + '" data-index="' + index + '">';
                        html += '<div class="item-index">';
                        if (isPlaying && state.isPlaying) {
                            html += '<div class="playing-indicator"><div class="bar"></div><div class="bar"></div><div class="bar"></div></div>';
                        } else {
                            html += (index + 1);
                        }
                        html += '</div>';
                        html += '<div class="item-info">';
                        html += '<div class="item-title">' + escapeHtml(track.title) + '</div>';
                        var metaParts = [];
                        if (track.artist && track.artist !== 'Unknown') metaParts.push(escapeHtml(track.artist));
                        if (track.format) metaParts.push('<span class="item-format">' + escapeHtml(track.format.toUpperCase()) + '</span>');
                        if (metaParts.length > 0) html += '<div class="item-artist">' + metaParts.join(' · ') + '</div>';
                        html += '</div>';
                        if (track.duration > 0) html += '<div class="item-duration">' + formatTime(track.duration) + '</div>';
                        html += '<div class="item-actions">';
                        html += '<button class="item-action-btn" data-action="playNext" data-track-id="' + track.id + '" title="Play Next"><svg viewBox="0 0 24 24"><path d="M7 7h10v3l4-4-4-4v3H5v6h2V7zm10 10H7v-3l-4 4 4 4v-3h12v-6h-2v4z"/></svg></button>';
                        html += '<button class="item-action-btn" data-action="addToQueue" data-track-id="' + track.id + '" title="Add to Queue"><svg viewBox="0 0 24 24"><path d="M19 13h-6v6h-2v-6H5v-2h6V5h2v6h6v2z"/></svg></button>';
                        html += '</div></div>';
                    });
                }
                html += '</div>';
            }
            html += '</div>';
        });

        playlist.innerHTML = html;

        playlist.querySelectorAll('.folder-header').forEach(function (header) {
            header.addEventListener('click', function (e) {
                if (e.target.closest('.folder-action-btn')) return;
                var fp = header.dataset.folderPath;
                expandedFolders[fp] = expandedFolders[fp] === false ? true : false;
                lastRenderedTab = '';
                renderPlaylist();
            });
        });

        playlist.querySelectorAll('.folder-action-btn').forEach(function (btn) {
            btn.addEventListener('click', function (e) {
                e.stopPropagation();
                var action = btn.dataset.action;
                var fp = btn.dataset.folderPath;
                if (action === 'removeFolder') vscode.postMessage({ command: 'removeFolder', folderPath: fp });
                else if (action === 'reloadFolder') vscode.postMessage({ command: 'reloadFolder', folderPath: fp });
            });
        });

        playlist.querySelectorAll('.playlist-item').forEach(function (item) {
            item.addEventListener('click', function (e) {
                if (e.target.closest('.item-action-btn')) return;
                vscode.postMessage({ command: 'playTrack', trackId: item.dataset.trackId });
            });
            item.addEventListener('contextmenu', function (e) {
                e.preventDefault();
                e.stopPropagation();
                var track = findTrackById(item.dataset.trackId);
                if (track) showContextMenu(e.clientX, e.clientY, track, 'folders');
            });
        });

        playlist.querySelectorAll('.item-action-btn').forEach(function (btn) {
            btn.addEventListener('click', function (e) {
                e.stopPropagation();
                vscode.postMessage({ command: btn.dataset.action, trackId: btn.dataset.trackId });
            });
        });
    }

    function findTrackById(trackId) {
        return (state.playlist || []).find(function (t) { return t.id === trackId; })
            || (state.queue || []).find(function (t) { return t.id === trackId; })
            || (state.history || []).find(function (t) { return t.id === trackId; })
            || (state.currentTrack && state.currentTrack.id === trackId ? state.currentTrack : null);
    }

    function closeSubMenu() {
        if (activeSubMenu) {
            activeSubMenu.remove();
            activeSubMenu = null;
        }
    }

    function closeContextMenu() {
        closeSubMenu();
        if (activeContextMenu) {
            activeContextMenu.remove();
            activeContextMenu = null;
        }
    }

    function showSubMenu(parent, items) {
        closeSubMenu();
        var sub = document.createElement('div');
        sub.className = 'context-menu weight-submenu';
        items.forEach(function (item) {
            var el = document.createElement('div');
            el.className = 'context-menu-item';
            el.innerHTML = '<span>' + escapeHtml(item.label) + '</span>';
            el.addEventListener('click', function () { closeContextMenu(); item.action(); });
            sub.appendChild(el);
        });
        document.body.appendChild(sub);
        activeSubMenu = sub;
        var rect = parent.getBoundingClientRect();
        var subRect = sub.getBoundingClientRect();
        var left = rect.right + 2;
        if (left + subRect.width > window.innerWidth) { left = rect.left - subRect.width - 2; }
        var top = Math.min(rect.top, window.innerHeight - subRect.height - 4);
        sub.style.left = Math.max(4, left) + 'px';
        sub.style.top = Math.max(4, top) + 'px';
        sub.addEventListener('mouseleave', closeSubMenu);
    }

    function applyOptimisticPreference(track, def) {
        var prefs = getPreferences();
        if (!prefs.tracks) { prefs.tracks = {}; }
        var view = getTrackWeight(track) || {
            filePath: track.filePath,
            recommendationFactor: 1,
            effectiveWeight: 1,
            probability: 0,
            manual: false,
        };
        view.level = def.level;
        view.multiplier = def.multiplier;
        view.manual = true;
        view.effectiveWeight = state.randomMode === 'uniform'
            ? 1
            : def.multiplier * (view.recommendationFactor || 1);
        prefs.tracks[track.id] = view;
        lastRenderedTab = '';
        lastWeightSignature = '';
        updatePlayerInfo();
        renderPlaylist();
    }

    function openWeightsForTrack(trackId) {
        document.querySelectorAll('.tab').forEach(function (t) { t.classList.remove('active'); });
        var weightsTab = document.querySelector('.tab[data-tab="weights"]');
        if (weightsTab) { weightsTab.classList.add('active'); }
        currentTab = 'weights';
        focusWeightTrackId = trackId || '';
        lastRenderedTab = '';
        renderPlaylist();
    }

    function getWeightMenuItems(track) {
        var prefs = getPreferences();
        var levels = (prefs.levels && prefs.levels.length)
            ? prefs.levels
            : [{ level: 'normal', label: 'Normal (same)', multiplier: 1 }];
        var current = getTrackWeight(track);
        return levels.map(function (def) {
            var marker = current && current.level === def.level ? '✓ ' : '';
            return {
                label: marker + def.label + ' · ' + formatMultiplier(def.multiplier),
                action: function () {
                    if (def.level === 'custom') {
                        openWeightsForTrack(track.id);
                        return;
                    }
                    applyOptimisticPreference(track, def);
                    vscode.postMessage({ command: 'setTrackPreference', trackId: track.id, level: def.level });
                },
            };
        });
    }

    function showContextMenu(x, y, track, source, renderedIndex) {
        closeContextMenu();
        var menu = document.createElement('div');
        menu.className = 'context-menu';

        var playIcon = '<svg viewBox="0 0 24 24"><path d="M8 5v14l11-7z"/></svg>';
        var playNextIcon = '<svg viewBox="0 0 24 24"><path d="M7 7h10v3l4-4-4-4v3H5v6h2V7zm10 10H7v-3l-4 4 4 4v-3h12v-6h-2v4z"/></svg>';
        var addToQueueIcon = '<svg viewBox="0 0 24 24"><path d="M19 13h-6v6h-2v-6H5v-2h6V5h2v6h6v2z"/></svg>';
        var removeIcon = '<svg viewBox="0 0 24 24"><path d="M6 19c0 1.1.9 2 2 2h8c1.1 0 2-.9 2-2V7H6v12zM19 4h-3.5l-1-1h-5l-1 1H5v2h14V4z"/></svg>';
        var revealIcon = '<svg viewBox="0 0 24 24"><path d="M20 6h-8l-2-2H4c-1.1 0-1.5.7-1.5 1.5l-.01 11c0 .83.67 1.5 1.5 1.5h16c.83 0 1.5-.67 1.5-1.5v-9c0-.83-.67-1.5-1.5-1.5zm0 11H4V8h16v9z"/></svg>';
        var copyIcon = '<svg viewBox="0 0 24 24"><path d="M16 1H4c-1.1 0-2 .9-2 2v14h2V3h12V1zm3 4H8c-1.1 0-2 .9-2 2v14c0 1.1.9 2 2 2h11c1.1 0 2-.9 2-2V7c0-1.1-.9-2-2-2zm0 16H8V7h11v14z"/></svg>';
        var weightIcon = '<svg viewBox="0 0 24 24"><path d="M12 3l1.9 5.8H20l-4.8 3.5 1.8 5.7-4.9-3.6-4.9 3.6 1.8-5.7L4 8.8h6.1L12 3z"/></svg>';

        var menuItems = [];
        if (source !== 'nowPlaying') {
            menuItems.push({ label: 'Play', icon: playIcon, action: function () { vscode.postMessage({ command: 'playTrack', trackId: track.id }); } });
            if (source === 'queue') {
                menuItems.push({ label: 'Move to Top', icon: playNextIcon, action: function () { vscode.postMessage({ command: 'playNext', trackId: track.id }); } });
                menuItems.push({ label: 'Remove from Queue', icon: removeIcon, action: function () {
                    var idx = (state.queue || []).findIndex(function (t) { return t.id === track.id; });
                    if (idx >= 0) vscode.postMessage({ command: 'removeFromQueue', index: idx });
                }});
            } else {
                menuItems.push({ label: 'Play Next', icon: playNextIcon, action: function () { vscode.postMessage({ command: 'playNext', trackId: track.id }); } });
                menuItems.push({ label: 'Add to Queue', icon: addToQueueIcon, action: function () { vscode.postMessage({ command: 'addToQueue', trackId: track.id }); } });
                if (source === 'history') {
                    menuItems.push({ label: 'Remove from History', icon: removeIcon, action: function () {
                        if (renderedIndex !== undefined && renderedIndex >= 0) {
                            var historyIndex = renderedIndex;
                            if (!sortAscending) historyIndex = (state.history || []).length - 1 - renderedIndex;
                            vscode.postMessage({ command: 'removeFromHistory', index: historyIndex });
                        }
                    }});
                }
            }
            menuItems.push({ separator: true });
        }
        menuItems.push({ label: 'Random weight', icon: weightIcon, submenu: getWeightMenuItems(track) });
        menuItems.push({ separator: true });
        menuItems.push({ label: 'Reveal in File Explorer', icon: revealIcon, action: function () { vscode.postMessage({ command: 'revealInExplorer', trackId: track.id }); } });
        menuItems.push({ label: 'Copy Absolute Path', icon: copyIcon, action: function () { vscode.postMessage({ command: 'copyAbsolutePath', trackId: track.id }); } });
        menuItems.push({ label: 'Copy Relative Path', icon: copyIcon, action: function () { vscode.postMessage({ command: 'copyRelativePath', trackId: track.id }); } });

        menuItems.forEach(function (item) {
            if (item.separator) {
                var sep = document.createElement('div');
                sep.className = 'context-menu-separator';
                menu.appendChild(sep);
                return;
            }
            var el = document.createElement('div');
            el.className = 'context-menu-item';
            el.innerHTML = item.icon + '<span>' + escapeHtml(item.label) + '</span>' + (item.submenu ? '<span class="submenu-arrow">›</span>' : '');
            if (item.submenu) {
                el.addEventListener('mouseenter', function () { showSubMenu(el, item.submenu); });
                el.addEventListener('mouseleave', function () {
                    setTimeout(function () {
                        if (activeSubMenu && !activeSubMenu.matches(':hover')) { closeSubMenu(); }
                    }, 120);
                });
            } else {
                el.addEventListener('click', function () { closeContextMenu(); item.action(); });
            }
            menu.appendChild(el);
        });

        document.body.appendChild(menu);
        activeContextMenu = menu;
        var menuRect = menu.getBoundingClientRect();
        var finalX = x, finalY = y;
        if (finalX + menuRect.width > window.innerWidth) finalX = window.innerWidth - menuRect.width - 4;
        if (finalY + menuRect.height > window.innerHeight) finalY = window.innerHeight - menuRect.height - 4;
        menu.style.left = finalX + 'px';
        menu.style.top = finalY + 'px';
    }

    document.addEventListener('click', function (e) {
        if (activeContextMenu && !activeContextMenu.contains(e.target)) closeContextMenu();
    });

    document.addEventListener('contextmenu', function (e) {
        if (activeContextMenu && !activeContextMenu.contains(e.target)) { e.preventDefault(); closeContextMenu(); }
    });

    function escapeHtml(text) {
        var div = document.createElement('div');
        div.textContent = text;
        return div.innerHTML;
    }

    function ensurePipeline() {
        if (!audioPipelineConnected) initAudioPipeline();
    }

    var saveTunerTimer = null;
    function saveTuner() {
        if (saveTunerTimer) clearTimeout(saveTunerTimer);
        saveTunerTimer = setTimeout(function () {
            saveTunerTimer = null;
            vscode.postMessage({ command: 'saveTunerState', tunerState: tunerState });
        }, 300);
    }

    function markCustomPreset() {
        tunerState.currentPreset = 'custom';
        var ps = document.getElementById('eqPresetSelect');
        if (ps) ps.value = 'custom';
    }

    playBtn.addEventListener('click', function () {
        audioJustEnded = false;
        if (audioCtx && audioCtx.state === 'suspended') audioCtx.resume();
        if (audio.paused && lastAudioUrl && !state.isPlaying) {
            userInitiatedPlay = true;
            startAudioPlayback();
        }
        vscode.postMessage({ command: 'playPause' });
    });

    nextBtn.addEventListener('click', function () { vscode.postMessage({ command: 'next' }); });
    prevBtn.addEventListener('click', function () { vscode.postMessage({ command: 'previous' }); });
    shuffleBtn.addEventListener('click', function () { vscode.postMessage({ command: 'toggleShuffle' }); });
    repeatBtn.addEventListener('click', function () { vscode.postMessage({ command: 'toggleRepeat' }); });
    addFolderBtn.addEventListener('click', function () { vscode.postMessage({ command: 'addFolder' }); });
    openFileBtn.addEventListener('click', function () { vscode.postMessage({ command: 'openFile' }); });
    refreshLibraryBtn.addEventListener('click', function () { vscode.postMessage({ command: 'scanFolder' }); });
    clearPlaylistBtn.addEventListener('click', function () { vscode.postMessage({ command: 'clearPlaylist' }); });
    reloadExtensionBtn.addEventListener('click', function () { vscode.postMessage({ command: 'reloadExtension' }); });

    var tunerToggleBtn = document.getElementById('tunerToggleBtn');
    if (tunerToggleBtn) {
        tunerToggleBtn.addEventListener('click', function () {
            var panel = document.getElementById('tunerPanel');
            if (!panel) return;
            tunerState.enabled = !tunerState.enabled;
            panel.style.display = tunerState.enabled ? 'flex' : 'none';
            tunerToggleBtn.classList.toggle('active', tunerState.enabled);
            var metaPanel = document.getElementById('metadataPanel');
            if (metaPanel && tunerState.enabled) metaPanel.style.display = 'none';
            var metaBtn = document.getElementById('metadataToggleBtn');
            if (metaBtn && tunerState.enabled) metaBtn.classList.remove('active');
            if (tunerState.enabled) {
                ensurePipeline();
                if (audioPipelineConnected) applyTunerState();
                drawEQCurve();
                if (tunerState.spectrumVisible) startSpectrumVisualization();
                if (tunerState.oscilloscopeVisible) startOscilloscope();
            } else {
                stopSpectrumVisualization();
                stopOscilloscope();
            }
            saveTuner();
        });
    }

    var metadataToggleBtn = document.getElementById('metadataToggleBtn');
    if (metadataToggleBtn) {
        metadataToggleBtn.addEventListener('click', function () {
            var panel = document.getElementById('metadataPanel');
            if (!panel) return;
            var isVisible = panel.style.display === 'flex';
            panel.style.display = isVisible ? 'none' : 'flex';
            metadataToggleBtn.classList.toggle('active', !isVisible);
            if (!isVisible) {
                loadMetadataEditor();
            }
            var tunerPanel = document.getElementById('tunerPanel');
            if (tunerPanel && !isVisible) {
                tunerPanel.style.display = 'none';
                tunerState.enabled = false;
                var tBtn = document.getElementById('tunerToggleBtn');
                if (tBtn) tBtn.classList.remove('active');
                stopSpectrumVisualization();
                stopOscilloscope();
            }
        });
    }

    var metaSaveBtn = document.getElementById('metaSaveBtn');
    if (metaSaveBtn) {
        metaSaveBtn.addEventListener('click', function () {
            saveMetadata();
        });
    }

    var metaSaveAsBtn = document.getElementById('metaSaveAsBtn');
    if (metaSaveAsBtn) {
        metaSaveAsBtn.addEventListener('click', function () {
            saveMetadataAs();
        });
    }

    var metaRevertBtn = document.getElementById('metaRevertBtn');
    if (metaRevertBtn) {
        metaRevertBtn.addEventListener('click', function () {
            loadMetadataEditor();
        });
    }

    ['metaTitle', 'metaArtist', 'metaAlbum', 'metaGenre', 'metaYear', 'metaTrackNumber', 'metaComment', 'metaLyrics'].forEach(function (id) {
        var el = document.getElementById(id);
        if (el) {
            el.addEventListener('input', markMetadataDirty);
        }
    });

    function loadMetadataEditor() {
        var track = state.currentTrack;
        if (!track) return;
        metadataEditorTrackId = track.id;
        metadataEditorFieldsDirty = false;
        vscode.postMessage({ command: 'getTrackMetadata', trackId: track.id });
    }

    function markMetadataDirty() {
        metadataEditorFieldsDirty = true;
    }

    function saveMetadata() {
        var track = state.currentTrack;
        if (!track) return;
        var metadata = {
            title: document.getElementById('metaTitle').value,
            artist: document.getElementById('metaArtist').value,
            album: document.getElementById('metaAlbum').value,
            genre: document.getElementById('metaGenre').value,
            year: document.getElementById('metaYear').value,
            track: document.getElementById('metaTrackNumber').value,
            comment: document.getElementById('metaComment').value,
            lyrics: document.getElementById('metaLyrics').value,
        };
        metadataEditorFieldsDirty = false;
        vscode.postMessage({ command: 'saveTrackMetadata', trackId: track.id, metadata: metadata });
    }

    function saveMetadataAs() {
        var track = state.currentTrack;
        if (!track) return;
        var metadata = {
            title: document.getElementById('metaTitle').value,
            artist: document.getElementById('metaArtist').value,
            album: document.getElementById('metaAlbum').value,
            genre: document.getElementById('metaGenre').value,
            year: document.getElementById('metaYear').value,
            track: document.getElementById('metaTrackNumber').value,
            comment: document.getElementById('metaComment').value,
            lyrics: document.getElementById('metaLyrics').value,
        };
        metadataEditorFieldsDirty = false;
        vscode.postMessage({ command: 'saveTrackMetadataAs', trackId: track.id, metadata: metadata });
    }

    function populateMetadataFields(metadata) {
        if (metadataEditorFieldsDirty) return;
        document.getElementById('metaTitle').value = metadata.title || '';
        document.getElementById('metaArtist').value = metadata.artist || '';
        document.getElementById('metaAlbum').value = metadata.album || '';
        document.getElementById('metaGenre').value = '';
        document.getElementById('metaYear').value = '';
        document.getElementById('metaTrackNumber').value = '';
        document.getElementById('metaComment').value = '';
        document.getElementById('metaLyrics').value = metadata.lyrics || '';
        document.getElementById('metaFormat').textContent = metadata.format || '-';
        document.getElementById('metaSampleRate').textContent = metadata.sampleRate ? (metadata.sampleRate / 1000).toFixed(1) + ' kHz' : '-';
        document.getElementById('metaBitDepth').textContent = metadata.bitDepth ? metadata.bitDepth + ' bit' : '-';
        document.getElementById('metaBitrate').textContent = metadata.bitrate ? Math.round(metadata.bitrate / 1000) + ' kbps' : '-';
    }

    var eqPresetSelect = document.getElementById('eqPresetSelect');
    if (eqPresetSelect) {
        eqPresetSelect.addEventListener('change', function () {
            ensurePipeline();
            applyPreset(eqPresetSelect.value);
        });
    }

    document.querySelectorAll('.eq-slider').forEach(function (slider, i) {
        slider.addEventListener('input', function () {
            ensurePipeline();
            tunerState.eqGains[i] = parseInt(slider.value, 10);
            var valEl = slider.parentElement.querySelector('.eq-value');
            if (valEl) {
                var v = tunerState.eqGains[i];
                valEl.textContent = (v > 0 ? '+' : '') + v + ' dB';
            }
            if (audioPipelineConnected) {
                var eqNodes = audioEffects.eq.getNodes();
                if (eqNodes && eqNodes[i]) eqNodes[i].gain.value = tunerState.eqGains[i];
            }
            drawEQCurve();
        });
        slider.addEventListener('change', function () {
            markCustomPreset();
            saveTuner();
        });
    });

    var bassSlider = document.getElementById('bassSlider');
    if (bassSlider) {
        bassSlider.addEventListener('input', function () {
            ensurePipeline();
            tunerState.bass = parseInt(bassSlider.value, 10);
            var bassVal = document.getElementById('bassValue');
            if (bassVal) bassVal.textContent = (tunerState.bass > 0 ? '+' : '') + tunerState.bass + ' dB';
            if (audioPipelineConnected) {
                var toneNodes = audioEffects.tone.getNodes();
                if (toneNodes && toneNodes[0]) toneNodes[0].gain.value = tunerState.bass;
            }
            drawEQCurve();
        });
        bassSlider.addEventListener('change', function () { markCustomPreset(); saveTuner(); });
    }

    var trebleSlider = document.getElementById('trebleSlider');
    if (trebleSlider) {
        trebleSlider.addEventListener('input', function () {
            ensurePipeline();
            tunerState.treble = parseInt(trebleSlider.value, 10);
            var trebleVal = document.getElementById('trebleValue');
            if (trebleVal) trebleVal.textContent = (tunerState.treble > 0 ? '+' : '') + tunerState.treble + ' dB';
            if (audioPipelineConnected) {
                var toneNodes = audioEffects.tone.getNodes();
                if (toneNodes && toneNodes[1]) toneNodes[1].gain.value = tunerState.treble;
            }
            drawEQCurve();
        });
        trebleSlider.addEventListener('change', function () { markCustomPreset(); saveTuner(); });
    }

    var panSlider = document.getElementById('panSlider');
    if (panSlider) {
        panSlider.addEventListener('input', function () {
            ensurePipeline();
            tunerState.pan = parseFloat(panSlider.value);
            var panVal = document.getElementById('panValue');
            if (panVal) {
                if (tunerState.pan === 0) panVal.textContent = 'C';
                else if (tunerState.pan < 0) panVal.textContent = 'L ' + Math.abs(Math.round(tunerState.pan * 100)) + '%';
                else panVal.textContent = 'R ' + Math.round(tunerState.pan * 100) + '%';
            }
            if (audioPipelineConnected) audioEffects.pan.apply(tunerState);
        });
        panSlider.addEventListener('change', function () { saveTuner(); });
    }

    var compressorToggle = document.getElementById('compressorToggle');
    if (compressorToggle) {
        compressorToggle.addEventListener('change', function () {
            ensurePipeline();
            tunerState.compressor.enabled = compressorToggle.checked;
            var compPanel = document.getElementById('compressorPanel');
            if (compPanel) compPanel.style.display = tunerState.compressor.enabled ? 'block' : 'none';
            if (audioPipelineConnected) { audioEffects.compressor.apply(tunerState); rebuildPipeline(); }
            saveTuner();
        });
    }

    ['compThreshold', 'compKnee', 'compRatio', 'compAttack', 'compRelease'].forEach(function (id) {
        var el = document.getElementById(id);
        if (!el) return;
        el.addEventListener('input', function () {
            ensurePipeline();
            var val = parseFloat(el.value);
            switch (id) {
                case 'compThreshold': tunerState.compressor.threshold = val; break;
                case 'compKnee': tunerState.compressor.knee = val; break;
                case 'compRatio': tunerState.compressor.ratio = val; break;
                case 'compAttack': tunerState.compressor.attack = val; break;
                case 'compRelease': tunerState.compressor.release = val; break;
            }
            if (audioPipelineConnected && tunerState.compressor.enabled) {
                audioEffects.compressor.apply(tunerState);
            }
            var valEl = document.getElementById(id + 'Val');
            if (valEl) {
                switch (id) {
                    case 'compThreshold': valEl.textContent = val + ' dB'; break;
                    case 'compKnee': valEl.textContent = val + ' dB'; break;
                    case 'compRatio': valEl.textContent = val + ':1'; break;
                    case 'compAttack': valEl.textContent = (val * 1000).toFixed(1) + ' ms'; break;
                    case 'compRelease': valEl.textContent = (val * 1000).toFixed(0) + ' ms'; break;
                }
            }
        });
        el.addEventListener('change', function () { saveTuner(); });
    });

    var limiterToggle = document.getElementById('limiterToggle');
    if (limiterToggle) {
        limiterToggle.addEventListener('change', function () {
            ensurePipeline();
            tunerState.limiter.enabled = limiterToggle.checked;
            var limPanel = document.getElementById('limiterPanel');
            if (limPanel) limPanel.style.display = tunerState.limiter.enabled ? 'block' : 'none';
            if (audioPipelineConnected) { audioEffects.limiter.apply(tunerState); rebuildPipeline(); }
            saveTuner();
        });
    }

    ['limThreshold', 'limRelease'].forEach(function (id) {
        var el = document.getElementById(id);
        if (!el) return;
        el.addEventListener('input', function () {
            ensurePipeline();
            var val = parseFloat(el.value);
            if (id === 'limThreshold') tunerState.limiter.threshold = val;
            else if (id === 'limRelease') tunerState.limiter.release = val;
            if (audioPipelineConnected && tunerState.limiter.enabled) audioEffects.limiter.apply(tunerState);
            var valEl = document.getElementById(id + 'Val');
            if (valEl) {
                if (id === 'limThreshold') valEl.textContent = val + ' dB';
                else if (id === 'limRelease') valEl.textContent = (val * 1000).toFixed(0) + ' ms';
            }
        });
        el.addEventListener('change', function () { saveTuner(); });
    });

    var reverbToggle = document.getElementById('reverbToggle');
    if (reverbToggle) {
        reverbToggle.addEventListener('change', function () {
            ensurePipeline();
            tunerState.reverb.enabled = reverbToggle.checked;
            var revPanel = document.getElementById('reverbPanel');
            if (revPanel) revPanel.style.display = tunerState.reverb.enabled ? 'block' : 'none';
            if (audioPipelineConnected) { audioEffects.reverb.apply(tunerState); rebuildPipeline(); }
            saveTuner();
        });
    }

    ['revMix', 'revDecay', 'revPreDelay'].forEach(function (id) {
        var el = document.getElementById(id);
        if (!el) return;
        el.addEventListener('input', function () {
            ensurePipeline();
            var val = parseFloat(el.value);
            if (id === 'revMix') tunerState.reverb.mix = val;
            else if (id === 'revDecay') tunerState.reverb.decay = val;
            else if (id === 'revPreDelay') tunerState.reverb.preDelay = val;
            if (audioPipelineConnected && tunerState.reverb.enabled) audioEffects.reverb.apply(tunerState);
            var valEl = document.getElementById(id + 'Val');
            if (valEl) {
                if (id === 'revMix') valEl.textContent = Math.round(val * 100) + '%';
                else if (id === 'revDecay') valEl.textContent = val.toFixed(1) + ' s';
                else if (id === 'revPreDelay') valEl.textContent = (val * 1000).toFixed(0) + ' ms';
            }
        });
        el.addEventListener('change', function () { saveTuner(); });
    });

    var delayToggle = document.getElementById('delayToggle');
    if (delayToggle) {
        delayToggle.addEventListener('change', function () {
            ensurePipeline();
            tunerState.delay.enabled = delayToggle.checked;
            var delPanel = document.getElementById('delayPanel');
            if (delPanel) delPanel.style.display = tunerState.delay.enabled ? 'block' : 'none';
            if (audioPipelineConnected) { audioEffects.delay.apply(tunerState); rebuildPipeline(); }
            saveTuner();
        });
    }

    ['delTime', 'delFeedback', 'delMix'].forEach(function (id) {
        var el = document.getElementById(id);
        if (!el) return;
        el.addEventListener('input', function () {
            ensurePipeline();
            var val = parseFloat(el.value);
            if (id === 'delTime') tunerState.delay.time = val;
            else if (id === 'delFeedback') tunerState.delay.feedback = val;
            else if (id === 'delMix') tunerState.delay.mix = val;
            if (audioPipelineConnected && tunerState.delay.enabled) audioEffects.delay.apply(tunerState);
            var valEl = document.getElementById(id + 'Val');
            if (valEl) {
                if (id === 'delTime') valEl.textContent = (val * 1000).toFixed(0) + ' ms';
                else if (id === 'delFeedback') valEl.textContent = Math.round(val * 100) + '%';
                else if (id === 'delMix') valEl.textContent = Math.round(val * 100) + '%';
            }
        });
        el.addEventListener('change', function () { saveTuner(); });
    });

    var crossfeedToggle = document.getElementById('crossfeedToggle');
    if (crossfeedToggle) {
        crossfeedToggle.addEventListener('change', function () {
            ensurePipeline();
            tunerState.crossfeed.enabled = crossfeedToggle.checked;
            var cfPanel = document.getElementById('crossfeedPanel');
            if (cfPanel) cfPanel.style.display = tunerState.crossfeed.enabled ? 'block' : 'none';
            if (audioPipelineConnected) { audioEffects.crossfeed.apply(tunerState); rebuildPipeline(); }
            saveTuner();
        });
    }

    ['cfLevel'].forEach(function (id) {
        var el = document.getElementById(id);
        if (!el) return;
        el.addEventListener('input', function () {
            ensurePipeline();
            var val = parseFloat(el.value);
            if (id === 'cfLevel') tunerState.crossfeed.level = val;
            if (audioPipelineConnected && tunerState.crossfeed.enabled) audioEffects.crossfeed.apply(tunerState);
            var valEl = document.getElementById(id + 'Val');
            if (valEl) valEl.textContent = Math.round(val * 100) + '%';
        });
        el.addEventListener('change', function () { saveTuner(); });
    });

    var stereoWidenToggle = document.getElementById('stereoWidenToggle');
    if (stereoWidenToggle) {
        stereoWidenToggle.addEventListener('change', function () {
            ensurePipeline();
            tunerState.stereoWiden.enabled = stereoWidenToggle.checked;
            var swPanel = document.getElementById('stereoWidenPanel');
            if (swPanel) swPanel.style.display = tunerState.stereoWiden.enabled ? 'block' : 'none';
            if (audioPipelineConnected) { audioEffects.stereoWiden.apply(tunerState); rebuildPipeline(); }
            saveTuner();
        });
    }

    ['swWidth'].forEach(function (id) {
        var el = document.getElementById(id);
        if (!el) return;
        el.addEventListener('input', function () {
            ensurePipeline();
            var val = parseFloat(el.value);
            if (id === 'swWidth') tunerState.stereoWiden.width = val;
            if (audioPipelineConnected && tunerState.stereoWiden.enabled) audioEffects.stereoWiden.apply(tunerState);
            var valEl = document.getElementById(id + 'Val');
            if (valEl) valEl.textContent = val.toFixed(1) + 'x';
        });
        el.addEventListener('change', function () { saveTuner(); });
    });

    var tremoloToggle = document.getElementById('tremoloToggle');
    if (tremoloToggle) {
        tremoloToggle.addEventListener('change', function () {
            ensurePipeline();
            tunerState.tremolo.enabled = tremoloToggle.checked;
            var tremPanel = document.getElementById('tremoloPanel');
            if (tremPanel) tremPanel.style.display = tunerState.tremolo.enabled ? 'block' : 'none';
            if (audioPipelineConnected) { audioEffects.tremolo.apply(tunerState); rebuildPipeline(); }
            saveTuner();
        });
    }

    ['tremRate', 'tremDepth'].forEach(function (id) {
        var el = document.getElementById(id);
        if (!el) return;
        el.addEventListener('input', function () {
            ensurePipeline();
            var val = parseFloat(el.value);
            if (id === 'tremRate') tunerState.tremolo.rate = val;
            else if (id === 'tremDepth') tunerState.tremolo.depth = val;
            if (audioPipelineConnected && tunerState.tremolo.enabled) audioEffects.tremolo.apply(tunerState);
            var valEl = document.getElementById(id + 'Val');
            if (valEl) {
                if (id === 'tremRate') valEl.textContent = val.toFixed(1) + ' Hz';
                else if (id === 'tremDepth') valEl.textContent = Math.round(val * 100) + '%';
            }
        });
        el.addEventListener('change', function () { saveTuner(); });
    });

    var spectrumToggle = document.getElementById('spectrumToggle');
    if (spectrumToggle) {
        spectrumToggle.addEventListener('click', function () {
            ensurePipeline();
            tunerState.spectrumVisible = !tunerState.spectrumVisible;
            spectrumToggle.classList.toggle('active', tunerState.spectrumVisible);
            var canvas = document.getElementById('spectrumCanvas');
            if (canvas && canvas.parentElement) canvas.parentElement.style.display = tunerState.spectrumVisible ? 'block' : 'none';
            if (tunerState.spectrumVisible) startSpectrumVisualization();
            else stopSpectrumVisualization();
            saveTuner();
        });
    }

    var oscilloscopeToggle = document.getElementById('oscilloscopeToggle');
    if (oscilloscopeToggle) {
        oscilloscopeToggle.addEventListener('click', function () {
            ensurePipeline();
            tunerState.oscilloscopeVisible = !tunerState.oscilloscopeVisible;
            oscilloscopeToggle.classList.toggle('active', tunerState.oscilloscopeVisible);
            var canvas = document.getElementById('oscilloscopeCanvas');
            if (canvas && canvas.parentElement) canvas.parentElement.style.display = tunerState.oscilloscopeVisible ? 'block' : 'none';
            if (tunerState.oscilloscopeVisible) startOscilloscope();
            else stopOscilloscope();
            saveTuner();
        });
    }

    var eqResetBtn = document.getElementById('eqResetBtn');
    if (eqResetBtn) {
        eqResetBtn.addEventListener('click', function () { applyPreset('flat'); });
    }

    searchInput.addEventListener('input', function () {
        searchQuery = searchInput.value;
        lastRenderedTab = '';
        renderPlaylist();
    });

    clearSearchBtn.addEventListener('click', function () {
        searchInput.value = '';
        searchQuery = '';
        lastRenderedTab = '';
        renderPlaylist();
        searchInput.focus();
    });

    sortFieldSelect.addEventListener('change', function () {
        sortField = sortFieldSelect.value;
        if (sortField === 'random') generateRandomSortKeys();
        lastRenderedTab = '';
        renderPlaylist();
    });

    sortDirBtn.addEventListener('click', function () {
        sortAscending = !sortAscending;
        var ascIcon = sortDirBtn.querySelector('.sort-asc');
        var descIcon = sortDirBtn.querySelector('.sort-desc');
        if (sortAscending) { ascIcon.style.display = ''; descIcon.style.display = 'none'; }
        else { ascIcon.style.display = 'none'; descIcon.style.display = ''; }
        lastRenderedTab = '';
        renderPlaylist();
    });

    shuffleSortBtn.addEventListener('click', function () {
        if (sortField !== 'random') { sortField = 'random'; sortFieldSelect.value = 'random'; }
        generateRandomSortKeys();
        lastRenderedTab = '';
        renderPlaylist();
    });

    progressBar.addEventListener('mousedown', function (e) { isSeeking = true; seekToPosition(e); });
    document.addEventListener('mousemove', function (e) {
        if (isSeeking) seekToPosition(e);
        if (isVolumeSeeking) setVolumeFromPosition(e);
    });
    document.addEventListener('mouseup', function () {
        if (isSeeking) {
            isSeeking = false;
            var ratio = parseFloat(progressFill.style.width) / 100;
            var time = ratio * (state.duration || 0);
            if (audio.duration && lastAudioUrl) {
                seekCooldown = true;
                audio.currentTime = time;
                setTimeout(function () { seekCooldown = false; }, SEEK_COOLDOWN_MS);
            }
            vscode.postMessage({ command: 'seek', time: time });
        }
        if (isVolumeSeeking) {
            isVolumeSeeking = false;
            vscode.postMessage({ command: 'setVolume', volume: state.volume });
        }
    });

    function seekToPosition(e) {
        var rect = progressBar.getBoundingClientRect();
        var ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        var time = ratio * (state.duration || 0);
        progressFill.style.width = (ratio * 100) + '%';
        progressThumb.style.left = (ratio * 100) + '%';
        currentTimeEl.textContent = formatTime(time);
    }

    volumeBar.addEventListener('mousedown', function (e) { isVolumeSeeking = true; setVolumeFromPosition(e); });

    function setVolumeFromPosition(e) {
        var rect = volumeBar.getBoundingClientRect();
        var ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
        var vol = Math.round(ratio * 100);
        audio.volume = ratio;
        state.volume = vol;
        volumeFill.style.width = vol + '%';
        volumeValue.textContent = vol + '%';
    }

    document.querySelectorAll('.tab').forEach(function (tab) {
        tab.addEventListener('click', function () {
            document.querySelectorAll('.tab').forEach(function (t) { t.classList.remove('active'); });
            tab.classList.add('active');
            currentTab = tab.dataset.tab;
            lastRenderedTab = '';
            renderPlaylist();
        });
    });

    window.addEventListener('message', function (event) {
        var message = event.data;
        if (message.command === 'openWeightManager') {
            openWeightsForTrack(message.trackId || '');
            return;
        }
        if (message.command === 'stateUpdate') {
            pendingStateUpdate = message;
            if (!stateUpdateTimer) {
                stateUpdateTimer = setTimeout(function () {
                    stateUpdateTimer = null;
                    if (pendingStateUpdate) {
                        applyState(pendingStateUpdate);
                        pendingStateUpdate = null;
                    }
                }, 0);
            }
        } else if (message.command === 'panelBecameVisible') {
            if (stateUpdateTimer) { clearTimeout(stateUpdateTimer); stateUpdateTimer = null; }
            if (pendingStateUpdate) { applyState(pendingStateUpdate); pendingStateUpdate = null; }
            if (isBackgroundPaused) { isBackgroundPaused = false; }
            if (state.isPlaying && audio.paused) {
                isResumingFromBackground = true;
                setTimeout(function () {
                    if (isResumingFromBackground) {
                        isResumingFromBackground = false;
                    }
                }, 2000);
            }
            setTimeout(function () {
                resumePlaybackIfNeeded();
                var pbvEst = getEstimatedTime();
                var pbvDur = state.duration || audio.duration || 0;
                if (pbvDur > 0 && !isSeeking) updateProgressUI(Math.min(pbvEst, pbvDur), pbvDur);
                updateLyricsActiveLine(pbvEst);
            }, 100);
        } else if (message.command === 'trackMetadata') {
            populateMetadataFields(message.metadata);
        }
    });

    function applyState(message) {
        var oldTrackId = state.currentTrack ? state.currentTrack.id : null;
        var oldIsPlaying = state.isPlaying;
        var oldAudioUrl = state.audioUrl;
        var localVolume = state.volume;
        state = message.state;
        if (isVolumeSeeking) {
            state.volume = localVolume;
        }
        syncServerClock(state);

        if (state.tunerState && !tunerStateSynced) {
            var saved = state.tunerState;
            tunerState.enabled = !!saved.enabled;
            tunerState.currentPreset = saved.currentPreset || 'flat';
            tunerState.eqGains = saved.eqGains ? saved.eqGains.slice() : [0,0,0,0,0,0,0,0,0,0];
            tunerState.bass = saved.bass || 0;
            tunerState.treble = saved.treble || 0;
            tunerState.pan = saved.pan || 0;
            tunerState.spectrumVisible = !!saved.spectrumVisible;
            tunerState.oscilloscopeVisible = !!saved.oscilloscopeVisible;
            if (saved.compressor) tunerState.compressor = Object.assign({}, tunerState.compressor, saved.compressor);
            if (saved.limiter) tunerState.limiter = Object.assign({}, tunerState.limiter, saved.limiter);
            if (saved.reverb) tunerState.reverb = Object.assign({}, tunerState.reverb, saved.reverb);
            if (saved.delay) tunerState.delay = Object.assign({}, tunerState.delay, saved.delay);
            if (saved.crossfeed) tunerState.crossfeed = Object.assign({}, tunerState.crossfeed, saved.crossfeed);
            if (saved.stereoWiden) tunerState.stereoWiden = Object.assign({}, tunerState.stereoWiden, saved.stereoWiden);
            if (saved.tremolo) tunerState.tremolo = Object.assign({}, tunerState.tremolo, saved.tremolo);
            tunerStateSynced = true;

            var tunerPanel = document.getElementById('tunerPanel');
            if (tunerPanel) tunerPanel.style.display = tunerState.enabled ? 'flex' : 'none';
            var tunerBtn = document.getElementById('tunerToggleBtn');
            if (tunerBtn) tunerBtn.classList.toggle('active', tunerState.enabled);

            var specToggle = document.getElementById('spectrumToggle');
            if (specToggle) specToggle.classList.toggle('active', tunerState.spectrumVisible);
            var specCanvas = document.getElementById('spectrumCanvas');
            if (specCanvas && specCanvas.parentElement) specCanvas.parentElement.style.display = tunerState.spectrumVisible ? 'block' : 'none';

            var oscToggle = document.getElementById('oscilloscopeToggle');
            if (oscToggle) oscToggle.classList.toggle('active', tunerState.oscilloscopeVisible);
            var oscCanvas = document.getElementById('oscilloscopeCanvas');
            if (oscCanvas && oscCanvas.parentElement) oscCanvas.parentElement.style.display = tunerState.oscilloscopeVisible ? 'block' : 'none';

            if (audioPipelineConnected) applyTunerState();
            renderTunerUI();
        }

        if (sortField === 'random' && state.playlist) {
            state.playlist.forEach(function (track) {
                if (randomSortKeys[track.id] === undefined) randomSortKeys[track.id] = Math.random();
            });
        }

        var newTrackId = state.currentTrack ? state.currentTrack.id : null;
        var newAudioUrl = state.audioUrl;
        var trackChanged = oldTrackId !== newTrackId;
        var audioUrlChanged = oldAudioUrl !== newAudioUrl;

        if (message.event === 'panelVisible') {
            if (state.audioUrl && state.audioUrl !== lastAudioUrl) {
                loadAudio(state.audioUrl, state.isPlaying);
            } else if (state.isPlaying && audio.paused) {
                isResumingFromBackground = true;
                needsUserGesture = false;
                if (audio.readyState >= 2) { isTransitioning = false; startAudioPlayback(); }
                else if (state.audioUrl) { isTransitioning = true; audio.load(); }
                setTimeout(function () {
                    if (isResumingFromBackground) {
                        isResumingFromBackground = false;
                    }
                }, 2000);
            } else if (!state.isPlaying && !audio.paused) {
                pauseAudioPlayback();
            }
            var pvEst = getEstimatedTime();
            var pvDur = state.duration || audio.duration || 0;
            if (pvDur > 0 && !isSeeking) updateProgressUI(Math.min(pvEst, pvDur), pvDur);
            updateLyricsActiveLine(pvEst);
        } else if (trackChanged || audioUrlChanged) {
            audioJustEnded = false;
            isTrackEnding = false;
            if (state.audioUrl) {
                loadAudio(state.audioUrl, state.isPlaying);
            } else {
                lastAudioUrl = '';
                isInternalPause = true;
                audio.pause();
                audio.removeAttribute('src');
            }
            expectedStartTime = state.currentTime || 0;
            seekCooldown = true;
            setTimeout(function () { seekCooldown = false; }, SEEK_COOLDOWN_MS);
            syncProgressFromServer();
        } else if (message.event === 'repeatOne') {
            if (lastAudioUrl) {
                seekCooldown = true;
                try { audio.currentTime = 0; } catch (e) { /* ignore */ }
                setTimeout(function () { seekCooldown = false; }, SEEK_COOLDOWN_MS);
                if (state.isPlaying && audio.paused) {
                    startAudioPlayback();
                }
            }
        } else if (message.event === 'stateChange') {
            if (state.isPlaying && !oldIsPlaying) {
                if (userInitiatedPlay) { userInitiatedPlay = false; }
                else if (audio.paused && lastAudioUrl) {
                    if (needsUserGesture) { }
                    else if (audio.readyState >= 2) { isTransitioning = false; startAudioPlayback(); }
                    else { isTransitioning = true; audio.load(); }
                }
            } else if (!state.isPlaying && oldIsPlaying) {
                if (!audio.paused) pauseAudioPlayback();
            }
            var scEst = getEstimatedTime();
            var scDur = state.duration || audio.duration || 0;
            if (scDur > 0 && !isSeeking) updateProgressUI(Math.min(scEst, scDur), scDur);
            updateLyricsActiveLine(scEst);
        } else if (message.event === 'seek') {
            if (audio.duration && lastAudioUrl) {
                seekCooldown = true;
                audio.currentTime = state.currentTime;
                setTimeout(function () { seekCooldown = false; }, SEEK_COOLDOWN_MS);
            }
            var seekEst = getEstimatedTime();
            var seekDur = state.duration || audio.duration || 0;
            if (seekDur > 0 && !isSeeking) updateProgressUI(Math.min(seekEst, seekDur), seekDur);
        } else if (message.event === 'timeUpdate') {
            if (audio.paused || isBackgroundPaused) {
                var est = getEstimatedTime();
                var dur = state.duration || audio.duration || 0;
                if (dur > 0 && !isSeeking) updateProgressUI(Math.min(est, dur), dur);
            } else if (!isSeeking) {
                var est2 = getEstimatedTime();
                var dur2 = state.duration || audio.duration || 0;
                if (dur2 > 0) updateProgressUI(Math.min(est2, dur2), dur2);
            }
            updateLyricsActiveLine(getEstimatedTime());
        } else if (message.event === 'volumeChange') {
            if (!isVolumeSeeking) audio.volume = (state.volume || 80) / 100;
        }

        updatePlayerInfo();
        renderPlaylist();
        updateMediaSessionMetadata();

        if (trackChanged || message.event === 'lyricsUpdate') renderLyrics();

        if (state.isPlaying && !rafId) startProgressLoop();
        else if (!state.isPlaying && rafId) stopProgressLoop();
    }

    updatePlayerInfo();
    renderPlaylist();
    renderLyrics();

    var nowPlayingEl = document.querySelector('.now-playing');
    if (nowPlayingEl) {
        nowPlayingEl.addEventListener('contextmenu', function (e) {
            e.preventDefault();
            e.stopPropagation();
            var track = state.currentTrack;
            if (track) {
                showContextMenu(e.clientX, e.clientY, track, 'nowPlaying');
            }
        });
    }

    if (state.audioUrl) {
        lastAudioUrl = state.audioUrl;
        audio.src = state.audioUrl;
        audio.load();
        if (state.isPlaying) isTransitioning = true;
        if (!state.isPlaying && state.currentTime > 0) {
            audio.addEventListener('loadedmetadata', function onInitialSeek() {
                audio.removeEventListener('loadedmetadata', onInitialSeek);
                if (audio.duration && state.currentTime <= audio.duration) {
                    seekCooldown = true;
                    audio.currentTime = state.currentTime;
                    setTimeout(function () { seekCooldown = false; }, SEEK_COOLDOWN_MS);
                    var initEst = getEstimatedTime();
                    var initDur = state.duration || audio.duration || 0;
                    if (initDur > 0 && !isSeeking) updateProgressUI(Math.min(initEst, initDur), initDur);
                }
            });
        }
    }

    if (state.isPlaying) startProgressLoop();

    setupMediaSession();
    updateMediaSessionMetadata();
})();