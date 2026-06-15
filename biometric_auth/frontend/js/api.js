// frontend/js/api.js
// FIXED v4:
//  1. API_BASE auto-detects the current host — works for both localhost AND ngrok/remote.
//     No longer relies on main.py rewriting this file at serve time.
//  2. enrollVoice and verifyVoice forward ALL 62 features
//  3. verifyVoice passes snr_db for server-side logging

// Auto-detect the backend URL from wherever the page is being served.
// - On localhost: resolves to "http://127.0.0.1:8000/api"
// - On ngrok:     resolves to "https://abc123.ngrok-free.app/api"
// - On any host:  always correct, no manual changes needed
const API_BASE = `${window.location.protocol}//${window.location.host}/api`;

// ── Device ID ─────────────────────────────────────────────────────────────────
// A server-issued UUID stored in localStorage. Tags every keystroke/voice
// sample so the per-(user, device_id) FIFO eviction can isolate devices.
// First call mints a UUID; subsequent calls reuse it.
async function _getOrCreateDeviceId() {
    try {
        let id = localStorage.getItem("device_id") || "";
        const res = await fetch(`${API_BASE}/auth/device/register`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({ device_id: id })
        });
        const data = await res.json();
        if (data && data.device_id) {
            localStorage.setItem("device_id", data.device_id);
            return data.device_id;
        }
    } catch (_e) { /* fall through */ }
    // Fallback: generate client-side if server unreachable.
    let id = localStorage.getItem("device_id") || "";
    if (!id) {
        id = "c-" + Math.random().toString(36).slice(2) + Date.now().toString(36);
        localStorage.setItem("device_id", id);
    }
    return id;
}

// Cache so we don't fetch on every call.
let _deviceIdCached = null;
async function _deviceId() {
    if (_deviceIdCached) return _deviceIdCached;
    _deviceIdCached = await _getOrCreateDeviceId();
    return _deviceIdCached;
}

// Kick off registration eagerly so the UUID is hot by the time the user
// finishes typing/speaking. Failure here is non-fatal (fallback covers it).
_deviceId().catch(() => {});

// ── Shared voice feature builder ──────────────────────────────────────────────
// Single source of truth — used by both enroll and verify so they can never drift.
function _buildVoicePayload(username, d) {
    return {
        username,
        device_id:              localStorage.getItem("device_id") || "",
        mfcc_features:          d.mfcc_features          || [],
        mfcc_std:               d.mfcc_std               || [],
        delta_mfcc_mean:        d.delta_mfcc_mean        || [],   // v2 feature
        delta2_mfcc_mean:       d.delta2_mfcc_mean       || [],   // v2 feature
        pitch_mean:             d.pitch_mean             || 0,
        pitch_std:              d.pitch_std              || 0,
        speaking_rate:          d.speaking_rate          || 0,
        energy_mean:            d.energy_mean            || 0,
        energy_std:             d.energy_std             || 0,
        zcr_mean:               d.zcr_mean               || 0,
        spectral_centroid_mean: d.spectral_centroid_mean || 0,
        spectral_rolloff_mean:  d.spectral_rolloff_mean  || 0,
        spectral_flux_mean:     d.spectral_flux_mean     || 0,    // v2 feature
        voiced_fraction:        d.voiced_fraction        || 0,    // v2 feature
        snr_db:                 d.snr_db                 || 0,    // for logging
        // ECAPA-TDNN embedding (kept for compatibility).
        ecapa_embedding:        d.ecapa_embedding        || [],
        // Raw WAV audio as base64 — forwarded to Azure Speaker Recognition for auth.
        raw_audio_b64:          d.raw_audio_b64          || "",
        // Whisper transcript — needed for phrase verification at /auth/voice.
        transcript:             d.transcript             || "",
    };
}

const Api = {

    // ── Enrollment ────────────────────────────────────────────────────────

    async enrollUser(username, password) {
        const res = await fetch(`${API_BASE}/enroll/user`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({ username, password })
        });
        return res.json();
    },

    async checkEmailVerified(email) {
        const res = await fetch(`${API_BASE}/enroll/check-verified?email=${encodeURIComponent(email)}`);
        return res.json();
    },

    async enrollKeystroke(username, features) {
        const device_id = localStorage.getItem("device_id") || "";
        const res = await fetch(`${API_BASE}/enroll/keystroke`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({ username, device_id, ...features })
        });
        return res.json();
    },

    async enrollVoice(username, fullFeatureDict) {
        const res = await fetch(`${API_BASE}/enroll/voice`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify(_buildVoicePayload(username, fullFeatureDict))
        });
        return res.json();
    },

    async enrollSecurity(username, question, answer) {
        const res = await fetch(`${API_BASE}/enroll/security`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({ username, question, answer })
        });
        return res.json();
    },

    // ── Authentication ────────────────────────────────────────────────────

    async verifyPassword(username, password) {
        const res = await fetch(`${API_BASE}/auth/password`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({ username, password })
        });
        return res.json();
    },

    async verifyKeystroke(username, features) {
        const device_id = localStorage.getItem("device_id") || "";
        const res = await fetch(`${API_BASE}/auth/keystroke`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({ username, device_id, ...features })
        });
        return res.json();
    },

    async verifyVoice(username, fullFeatureDict) {
        const res = await fetch(`${API_BASE}/auth/voice`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify(_buildVoicePayload(username, fullFeatureDict))
        });
        return res.json();
    },

    async getPhrase(email) {
        const res = await fetch(`${API_BASE}/auth/phrase/${encodeURIComponent(email)}`);
        return res.json();
    },

    async getVoiceChallenge(email) {
        const res = await fetch(`${API_BASE}/auth/voice-challenge/${encodeURIComponent(email)}`);
        return res.json();
    },

    async getSecurityQuestion(username, password) {
        const res = await fetch(`${API_BASE}/auth/security-question`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({ username, password })
        });
        return res.json();
    },

    async verifySecurityQuestion(username, answer, ks_score = null) {
        const res = await fetch(`${API_BASE}/auth/security`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({ username, answer, ks_score })
        });
        return res.json();
    },

    // ── Forgot password / reset ──────────────────────────────────────────
    async forgotPassword(email) {
        const res = await fetch(`${API_BASE}/auth/forgot-password`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({ email })
        });
        return res.json();
    },

    async resetInfo(token) {
        const res = await fetch(`${API_BASE}/auth/reset-password/info?token=${encodeURIComponent(token)}`);
        return res.json();
    },

    async resetKeystroke(token, features) {
        const device_id = localStorage.getItem("device_id") || "";
        const res = await fetch(`${API_BASE}/auth/reset-password/keystroke`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({ token, username: "", device_id, ...features })
        });
        return res.json();
    },

    async resetVoice(token, fullFeatureDict) {
        const payload = _buildVoicePayload("", fullFeatureDict);
        payload.token = token;
        const res = await fetch(`${API_BASE}/auth/reset-password/voice`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify(payload)
        });
        return res.json();
    },

    async resetSubmit(token, newPassword) {
        const res = await fetch(`${API_BASE}/auth/reset-password/submit`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({ token, new_password: newPassword })
        });
        return res.json();
    },

    // ── Dashboard re-auth ────────────────────────────────────────────────
    async dashboardStart(username, action) {
        const res = await fetch(`${API_BASE}/auth/dashboard/start`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({ username, action })
        });
        return res.json();
    },

    async dashboardKeystroke(token, features) {
        const device_id = localStorage.getItem("device_id") || "";
        const res = await fetch(`${API_BASE}/auth/dashboard/keystroke`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({ token, username: "", device_id, ...features })
        });
        return res.json();
    },

    async dashboardVoice(token, fullFeatureDict) {
        const payload = _buildVoicePayload("", fullFeatureDict);
        payload.token = token;
        const res = await fetch(`${API_BASE}/auth/dashboard/voice`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify(payload)
        });
        return res.json();
    },

    async dashboardShowPhrase(token) {
        const res = await fetch(`${API_BASE}/auth/dashboard/show-phrase`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({ token })
        });
        return res.json();
    },

    async dashboardChangePassword(token, newPassword) {
        const res = await fetch(`${API_BASE}/auth/dashboard/change-password`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({ token, new_password: newPassword })
        });
        return res.json();
    },

    async dashboardUpdateSecurityQuestion(token, question, answer) {
        const res = await fetch(`${API_BASE}/auth/dashboard/update-security-question`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({ token, question, answer })
        });
        return res.json();
    },

    async dashboardReRecordVoice(token, fullFeatureDict) {
        const payload = _buildVoicePayload("", fullFeatureDict);
        delete payload.username;
        payload.token = token;
        const res = await fetch(`${API_BASE}/auth/dashboard/re-record-voice`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify(payload)
        });
        return res.json();
    },

    async dashboardStartRecovery(username, password, action) {
        const res = await fetch(`${API_BASE}/auth/dashboard/start-recovery`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({ username, password, action }),
        });
        return res.json();
    },

    async dashboardReRecordKeystroke(token, features) {
        const device_id = localStorage.getItem("device_id") || "";
        const res = await fetch(`${API_BASE}/auth/dashboard/re-record-keystroke`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({ token, device_id, ...features })
        });
        return res.json();
    },

    // Fire-and-forget raw keystroke event log (thesis data-treatment figures).
    // Failure is non-fatal — never blocks the auth flow.
    async logKeystrokeRaw(username, stage, phrase, events) {
        try {
            await fetch(`${API_BASE}/auth/keystroke-raw`, {
                method:  "POST",
                headers: { "Content-Type": "application/json" },
                body:    JSON.stringify({ username, stage, phrase, events })
            });
        } catch (_e) { /* ignore */ }
    },

    async fuseScores(username, keystrokeScore, voiceScore, keystrokePassed, voicePassed) {
        const res = await fetch(`${API_BASE}/auth/fuse`, {
            method:  "POST",
            headers: { "Content-Type": "application/json" },
            body:    JSON.stringify({
                username,
                keystroke_score:  keystrokeScore,
                voice_score:      voiceScore,
                keystroke_passed: keystrokePassed,
                voice_passed:     voicePassed,
            })
        });
        return res.json();
    }
};