// frontend/js/dashboard.js
// Wires up the post-login dashboard actions:
//   • Show enrolled phrase     (keystroke-only re-auth)
//   • Change password          (keystroke + voice re-auth)
//   • Update security question (keystroke + voice re-auth)
//   • Re-record voice sample   (keystroke + voice re-auth, then captures a new voice)
//
// Re-auth flow: client calls /auth/dashboard/start to get a token + phrase
// (and a fresh voice challenge for strong actions). Token is then exchanged
// for the keystroke + voice biometric passes, then for the final action call.

const Dashboard = (() => {
    let modal, contentEl, titleEl;
    let activeToken = null;
    let activeAction = null;
    let activeLevel = "light";       // "light" | "strong"
    let phrase = "";
    let voiceChallenge = "";

    const ACTION_TITLES = {
        "show-phrase":              "Show enrolled phrase",
        "change-password":          "Change password",
        "update-security-question": "Update security question",
        "re-record-voice":          "Re-record voice sample",
        "re-record-keystroke":      "Re-record keystroke sample",
    };

    // ── Modal scaffolding ───────────────────────────────────────────────
    function _ensureModal() {
        if (modal) return;
        modal = document.createElement("div");
        modal.id = "dash-modal";
        modal.className = "fixed inset-0 z-[100] hidden items-center justify-center px-4";
        modal.style.background = "rgba(0,0,0,0.5)";
        modal.innerHTML = `
            <div class="design-card rounded-xl w-full max-w-md p-6 relative max-h-[90vh] overflow-y-auto">
                <button id="dash-close"
                        class="absolute top-3 right-3 p-1 rounded-full hover:bg-gray-200 dark:hover:bg-gray-700"
                        aria-label="Close">
                    <span class="material-symbols-outlined text-base" style="color:var(--color-on-surface-variant);">close</span>
                </button>
                <h3 id="dash-title" class="text-on-surface font-semibold text-lg mb-1">Re-authenticate</h3>
                <p id="dash-sub" class="text-on-surface-variant text-xs mb-4"></p>
                <div id="dash-content"></div>
            </div>
        `;
        document.body.appendChild(modal);
        titleEl   = modal.querySelector("#dash-title");
        contentEl = modal.querySelector("#dash-content");
        modal.querySelector("#dash-close").addEventListener("click", close);
        modal.addEventListener("click", e => { if (e.target === modal) close(); });
    }

    function _open() {
        _ensureModal();
        modal.classList.remove("hidden");
        modal.classList.add("flex");
    }

    function close() {
        if (!modal) return;
        modal.classList.add("hidden");
        modal.classList.remove("flex");
        // Clear any active speech recording that might still be live.
        try { if (window.SpeechCapture && SpeechCapture.cancel) SpeechCapture.cancel(); } catch (_) {}
        activeToken = null;
        activeAction = null;
        activeLevel = "light";
        phrase = "";
        voiceChallenge = "";
        // Detach any onVoiceAuthComplete hook we may have set
        window.onVoiceAuthComplete = undefined;
    }

    function _setSub(text) {
        modal.querySelector("#dash-sub").textContent = text || "";
    }

    function _statusHTML(id) {
        return `<p id="${id}" class="text-center text-sm mt-3 text-on-surface-variant min-h-[20px]"></p>`;
    }
    function _setStatus(id, msg, cls = "text-on-surface-variant") {
        const el = modal.querySelector(`#${id}`);
        if (!el) return;
        el.textContent = msg;
        el.className = `text-center text-sm mt-3 min-h-[20px] ${cls}`;
    }

    // ── Step 1: keystroke ───────────────────────────────────────────────
    function _renderKeystrokeStep() {
        contentEl.innerHTML = `
            <div class="rounded-lg p-3 mb-3 text-center" style="background:var(--color-surface-container-low);">
                <p class="text-xs uppercase tracking-widest text-on-surface-variant mb-1">Type this phrase</p>
                <p id="dash-phrase" class="font-mono text-sm font-semibold" style="color:var(--color-primary);">${phrase}</p>
            </div>
            <input id="dash-ks-input" type="text" placeholder="Type the phrase here..."
                   onkeydown="if(event.key==='Enter') event.preventDefault();"
                   class="design-input w-full px-4 py-3 rounded-lg font-mono text-sm"
                   autocomplete="off" autocorrect="off" autocapitalize="off" spellcheck="false"/>
            ${_statusHTML("dash-ks-status")}
            <button id="dash-ks-submit"
                    class="design-btn-primary w-full py-3 mt-3 font-semibold rounded-lg">Verify Keystroke</button>
        `;
        if (typeof KeystrokeCapture === "undefined") {
            _setStatus("dash-ks-status", "Keystroke capture script not loaded.", "text-red-400");
            return;
        }
        KeystrokeCapture.setPhrase(phrase);
        KeystrokeCapture.attach("dash-ks-input");

        const input = modal.querySelector("#dash-ks-input");
        const btn   = modal.querySelector("#dash-ks-submit");
        let pending = false;
        input.addEventListener("keyup", () => {
            if (pending) return;
            if (input.value.trim() === KeystrokeCapture.targetPhrase) {
                pending = true;
                setTimeout(() => { input.disabled = true; _submitKeystroke(); }, 120);
            }
        });
        btn.addEventListener("click", _submitKeystroke);
    }

    async function _submitKeystroke() {
        const input = modal.querySelector("#dash-ks-input");
        if (!KeystrokeCapture.validatePhrase(input.value)) {
            _setStatus("dash-ks-status", "❌ Phrase doesn't match. Type exactly as shown.", "text-red-400");
            input.disabled = false;
            input.value = "";
            KeystrokeCapture.reset();
            KeystrokeCapture.attach("dash-ks-input");
            return;
        }
        const features = KeystrokeCapture.extractFeatures();
        if (!features) {
            _setStatus("dash-ks-status", "❌ Not enough data. Try again.", "text-red-400");
            return;
        }
        Api.logKeystrokeRaw(sessionStorage.getItem("authUsername") || "", "dashboard",
            KeystrokeCapture.targetPhrase, KeystrokeCapture.getRawEvents());
        _setStatus("dash-ks-status", "⏳ Verifying keystroke pattern...", "text-yellow-400");

        try {
            const r = await Api.dashboardKeystroke(activeToken, features);
            if (r.ks_verified) {
                _setStatus("dash-ks-status", "✅ Keystroke verified.", "text-green-400");
                setTimeout(() => {
                    if (activeLevel === "strong") _renderVoiceStep();
                    else _renderActionStep();
                }, 600);
            } else {
                _setStatus("dash-ks-status", "❌ Keystroke did not match your enrolled profile.", "text-red-400");
                setTimeout(() => {
                    input.disabled = false;
                    input.value = "";
                    KeystrokeCapture.reset();
                    KeystrokeCapture.attach("dash-ks-input");
                    _setStatus("dash-ks-status", "Try once more at your natural pace.", "text-on-surface-variant");
                }, 1500);
            }
        } catch (err) {
            console.error(err);
            _setStatus("dash-ks-status", "❌ Server error. Try again.", "text-red-400");
        }
    }

    // ── Step 2: voice ───────────────────────────────────────────────────
    function _renderVoiceStep() {
        contentEl.innerHTML = `
            <div class="rounded-lg p-3 mb-3 text-center" style="background:var(--color-surface-container-low);">
                <p class="text-xs uppercase tracking-widest text-on-surface-variant mb-1">Say this phrase</p>
                <p class="font-mono text-sm font-semibold" style="color:var(--color-primary);">${voiceChallenge}</p>
            </div>
            <div class="flex flex-col items-center mb-2">
                <div id="mic-circle" class="w-16 h-16 rounded-full flex items-center justify-center" style="background:#374151;">
                    <span class="material-symbols-outlined text-white text-3xl" style="font-variation-settings:'FILL' 1;">mic</span>
                </div>
                <span id="diag-text" class="text-on-surface-variant text-xs mt-2 text-center"></span>
            </div>
            ${_statusHTML("dash-voice-status")}
            <button id="record-btn"
                    class="w-full py-3 mt-3 font-semibold rounded-lg"
                    style="background:#bc4800;color:#ffede6;">🎤 Start Recording</button>
        `;
        const btn = modal.querySelector("#record-btn");
        btn.addEventListener("click", () => {
            if (typeof startRecording === "function") startRecording();
        });

        // Hook speech.js callback
        window.onVoiceAuthComplete = async (fullFeatureDict) => {
            _setStatus("dash-voice-status", "⏳ Verifying voice pattern...", "text-yellow-400");
            btn.disabled = true;
            try {
                const r = await Api.dashboardVoice(activeToken, fullFeatureDict);
                if (r.voice_verified) {
                    _setStatus("dash-voice-status", "✅ Voice verified.", "text-green-400");
                    setTimeout(_renderActionStep, 600);
                } else {
                    const msg = r.phrase_error
                        ? `❌ ${r.phrase_error}`
                        : "❌ Voice did not match your enrolled profile.";
                    _setStatus("dash-voice-status", msg, "text-red-400");
                    btn.disabled = false;
                    btn.textContent = "🎤 Try Again";
                }
            } catch (err) {
                console.error(err);
                _setStatus("dash-voice-status", "❌ Server error. Try again.", "text-red-400");
                btn.disabled = false;
                btn.textContent = "🎤 Try Again";
            }
        };
    }

    // ── Step 3: per-action form ─────────────────────────────────────────
    function _renderActionStep() {
        // Re-auth done — wire the action-specific UI.
        switch (activeAction) {
            case "show-phrase":              return _renderShowPhrase();
            case "change-password":          return _renderChangePassword();
            case "update-security-question": return _renderUpdateSQ();
            case "re-record-voice":          return _renderReRecordVoice();
            case "re-record-keystroke":      return _renderReRecordKeystroke();
        }
    }

    async function _renderShowPhrase() {
        contentEl.innerHTML = `
            <div class="rounded-lg p-4 mb-2 text-center" style="background:var(--color-surface-container-low);">
                <p class="text-xs uppercase tracking-widest text-on-surface-variant mb-2">Your enrolled phrase</p>
                <p id="dash-phrase-result" class="font-mono text-base font-semibold" style="color:var(--color-primary);">…</p>
            </div>
            ${_statusHTML("dash-action-status")}
            <button id="dash-action-done" class="design-btn-primary w-full py-3 mt-3 font-semibold rounded-lg">Done</button>
        `;
        modal.querySelector("#dash-action-done").addEventListener("click", close);
        try {
            const r = await Api.dashboardShowPhrase(activeToken);
            if (r.success && r.phrase) {
                modal.querySelector("#dash-phrase-result").textContent = r.phrase;
            } else {
                _setStatus("dash-action-status", "❌ " + (r.detail || "Could not retrieve phrase."), "text-red-400");
            }
        } catch (err) {
            console.error(err);
            _setStatus("dash-action-status", "❌ Server error.", "text-red-400");
        }
    }

    function _renderChangePassword() {
        contentEl.innerHTML = `
            <div class="rounded-lg p-3 mb-3 text-center flex items-center justify-center gap-2"
                 style="background:color-mix(in srgb,#10b981 10%,transparent);color:#047857;">
                <span class="material-symbols-outlined text-base" style="font-variation-settings:'FILL' 1;">verified</span>
                <span class="text-xs font-medium">Re-auth passed. Set a new password.</span>
            </div>
            <label class="text-on-surface-variant text-xs font-medium block mb-1 ml-1">New password</label>
            <input id="dash-new-pw" type="password" placeholder="At least 8 characters"
                   class="design-input w-full px-4 py-3 mb-2 rounded-lg text-sm"/>
            <label class="text-on-surface-variant text-xs font-medium block mb-1 ml-1">Confirm password</label>
            <input id="dash-new-pw2" type="password" placeholder="Retype the password"
                   class="design-input w-full px-4 py-3 rounded-lg text-sm"/>
            ${_statusHTML("dash-action-status")}
            <button id="dash-action-submit" class="design-btn-primary w-full py-3 mt-3 font-semibold rounded-lg">Update Password</button>
        `;
        modal.querySelector("#dash-action-submit").addEventListener("click", async () => {
            const p1 = modal.querySelector("#dash-new-pw").value;
            const p2 = modal.querySelector("#dash-new-pw2").value;
            if (p1.length < 8)        return _setStatus("dash-action-status", "❌ Password must be at least 8 characters.", "text-red-400");
            if (p1 !== p2)            return _setStatus("dash-action-status", "❌ Passwords do not match.", "text-red-400");
            _setStatus("dash-action-status", "⏳ Updating password...", "text-yellow-400");
            try {
                const r = await Api.dashboardChangePassword(activeToken, p1);
                if (r.success) {
                    _setStatus("dash-action-status", "✅ Password updated. A confirmation email has been sent.", "text-green-400");
                    setTimeout(close, 1500);
                } else {
                    _setStatus("dash-action-status", "❌ " + (r.detail || "Update failed."), "text-red-400");
                }
            } catch (err) {
                console.error(err);
                _setStatus("dash-action-status", "❌ Server error.", "text-red-400");
            }
        });
    }

    function _renderUpdateSQ() {
        contentEl.innerHTML = `
            <div class="rounded-lg p-3 mb-3 text-center flex items-center justify-center gap-2"
                 style="background:color-mix(in srgb,#10b981 10%,transparent);color:#047857;">
                <span class="material-symbols-outlined text-base" style="font-variation-settings:'FILL' 1;">verified</span>
                <span class="text-xs font-medium">Re-auth passed. Set a new security question.</span>
            </div>
            <label class="text-on-surface-variant text-xs font-medium block mb-1 ml-1">Question</label>
            <input id="dash-sq-q" type="text" placeholder="e.g. What was your first pet's name?"
                   class="design-input w-full px-4 py-3 mb-2 rounded-lg text-sm"/>
            <label class="text-on-surface-variant text-xs font-medium block mb-1 ml-1">Answer</label>
            <input id="dash-sq-a" type="text" placeholder="Answer (case-insensitive)"
                   class="design-input w-full px-4 py-3 rounded-lg text-sm"/>
            ${_statusHTML("dash-action-status")}
            <button id="dash-action-submit" class="design-btn-primary w-full py-3 mt-3 font-semibold rounded-lg">Save</button>
        `;
        modal.querySelector("#dash-action-submit").addEventListener("click", async () => {
            const q = modal.querySelector("#dash-sq-q").value.trim();
            const a = modal.querySelector("#dash-sq-a").value.trim();
            if (q.length < 5) return _setStatus("dash-action-status", "❌ Question must be at least 5 characters.", "text-red-400");
            if (!a)           return _setStatus("dash-action-status", "❌ Answer required.", "text-red-400");
            _setStatus("dash-action-status", "⏳ Saving...", "text-yellow-400");
            try {
                const r = await Api.dashboardUpdateSecurityQuestion(activeToken, q, a);
                if (r.success) {
                    _setStatus("dash-action-status", "✅ Security question updated.", "text-green-400");
                    setTimeout(close, 1200);
                } else {
                    _setStatus("dash-action-status", "❌ " + (r.detail || "Update failed."), "text-red-400");
                }
            } catch (err) {
                console.error(err);
                _setStatus("dash-action-status", "❌ Server error.", "text-red-400");
            }
        });
    }

    function _renderReRecordVoice() {
        contentEl.innerHTML = `
            <div class="rounded-lg p-3 mb-3 text-center flex items-center justify-center gap-2"
                 style="background:color-mix(in srgb,#10b981 10%,transparent);color:#047857;">
                <span class="material-symbols-outlined text-base" style="font-variation-settings:'FILL' 1;">verified</span>
                <span class="text-xs font-medium">Re-auth passed. Record a new voice sample.</span>
            </div>
            <div class="rounded-lg p-3 mb-3 text-center" style="background:var(--color-surface-container-low);">
                <p class="text-xs uppercase tracking-widest text-on-surface-variant mb-1">Speak your enrolled phrase</p>
                <p class="font-mono text-sm font-semibold" style="color:var(--color-primary);">${phrase}</p>
            </div>
            <div class="flex flex-col items-center mb-2">
                <div id="mic-circle" class="w-16 h-16 rounded-full flex items-center justify-center" style="background:#374151;">
                    <span class="material-symbols-outlined text-white text-3xl" style="font-variation-settings:'FILL' 1;">mic</span>
                </div>
                <span id="diag-text" class="text-on-surface-variant text-xs mt-2 text-center"></span>
            </div>
            ${_statusHTML("dash-action-status")}
            <button id="record-btn"
                    class="w-full py-3 mt-3 font-semibold rounded-lg"
                    style="background:#bc4800;color:#ffede6;">🎤 Start Recording</button>
        `;
        const btn = modal.querySelector("#record-btn");
        btn.addEventListener("click", () => {
            if (typeof startRecording === "function") startRecording();
        });
        // Re-record uses /extract-mfcc which speech.js calls in its enrollment
        // path (onVoiceRecorded); but on dashboard.js we don't load enroll.js,
        // so speech.js will see no onVoiceAuthComplete *and* no onVoiceRecorded.
        // We provide both — onVoiceAuthComplete wins if it's set in `auth` mode.
        // We want enrollment-style behavior (extract features, then save), so
        // route through onVoiceRecorded.
        window.onVoiceAuthComplete = undefined;
        window.onVoiceRecorded = async (fullFeatureDict) => {
            _setStatus("dash-action-status", "⏳ Saving sample...", "text-yellow-400");
            btn.disabled = true;
            try {
                const r = await Api.dashboardReRecordVoice(activeToken, fullFeatureDict);
                if (r.success) {
                    _setStatus("dash-action-status", "✅ New voice sample saved.", "text-green-400");
                    setTimeout(close, 1500);
                } else {
                    _setStatus("dash-action-status", "❌ " + (r.detail || "Save failed."), "text-red-400");
                    btn.disabled = false;
                    btn.textContent = "🎤 Try Again";
                }
            } catch (err) {
                console.error(err);
                _setStatus("dash-action-status", "❌ Server error.", "text-red-400");
                btn.disabled = false;
                btn.textContent = "🎤 Try Again";
            }
        };
    }

    function _renderReRecordKeystroke() {
        // Multiple-takes UI: user types the phrase N times. Each take posts to
        // /dashboard/re-record-keystroke under the same dashboard token. The
        // server tags every sample with the current device_id so subsequent
        // logins on this device have a stable per-device template seed.
        const TAKES_REQUIRED = 5;
        let takesDone = 0;

        const _renderTake = () => {
            contentEl.innerHTML = `
                <div class="rounded-lg p-3 mb-3 text-center flex items-center justify-center gap-2"
                     style="background:color-mix(in srgb,#10b981 10%,transparent);color:#047857;">
                    <span class="material-symbols-outlined text-base" style="font-variation-settings:'FILL' 1;">verified</span>
                    <span class="text-xs font-medium">Re-auth passed. Type your phrase ${TAKES_REQUIRED} times on this device.</span>
                </div>
                <div class="rounded-lg p-3 mb-3 text-center" style="background:var(--color-surface-container-low);">
                    <p class="text-xs uppercase tracking-widest text-on-surface-variant mb-1">
                        Take ${takesDone + 1} / ${TAKES_REQUIRED}
                    </p>
                    <p class="font-mono text-sm font-semibold" style="color:var(--color-primary);">${phrase}</p>
                </div>
                <input id="dash-rrk-input" type="text" placeholder="Type the phrase here..."
                       onkeydown="if(event.key==='Enter') event.preventDefault();"
                       class="design-input w-full px-4 py-3 rounded-lg font-mono text-sm"
                       autocomplete="off" autocorrect="off" autocapitalize="off" spellcheck="false"/>
                ${_statusHTML("dash-action-status")}
                <button id="dash-rrk-submit" class="design-btn-primary w-full py-3 mt-3 font-semibold rounded-lg">
                    Save Take ${takesDone + 1}
                </button>
            `;
            if (typeof KeystrokeCapture === "undefined") {
                _setStatus("dash-action-status", "Keystroke capture script not loaded.", "text-red-400");
                return;
            }
            KeystrokeCapture.reset();
            KeystrokeCapture.setPhrase(phrase);
            KeystrokeCapture.attach("dash-rrk-input");

            const input = modal.querySelector("#dash-rrk-input");
            const btn   = modal.querySelector("#dash-rrk-submit");

            const _submit = async () => {
                if (!KeystrokeCapture.validatePhrase(input.value)) {
                    _setStatus("dash-action-status", "❌ Phrase doesn't match. Type exactly as shown.", "text-red-400");
                    return;
                }
                const features = KeystrokeCapture.extractFeatures();
                if (!features) {
                    _setStatus("dash-action-status", "❌ Not enough data. Try again.", "text-red-400");
                    return;
                }
                btn.disabled = true;
                _setStatus("dash-action-status", "⏳ Saving take...", "text-yellow-400");
                try {
                    const r = await Api.dashboardReRecordKeystroke(activeToken, features);
                    if (r.success) {
                        takesDone += 1;
                        if (takesDone >= TAKES_REQUIRED) {
                            const msg = r.retrain_started
                                ? `✅ All ${TAKES_REQUIRED} takes saved. Model retraining in background — next login on this device should pass normally.`
                                : `✅ All ${TAKES_REQUIRED} takes saved for this device.`;
                            _setStatus("dash-action-status", msg, "text-green-400");
                            setTimeout(close, 2500);
                        } else {
                            _renderTake();
                        }
                    } else {
                        _setStatus("dash-action-status", "❌ " + (r.detail || "Save failed."), "text-red-400");
                        btn.disabled = false;
                    }
                } catch (err) {
                    console.error(err);
                    _setStatus("dash-action-status", "❌ Server error.", "text-red-400");
                    btn.disabled = false;
                }
            };

            btn.addEventListener("click", _submit);
            input.addEventListener("keyup", () => {
                if (input.value.trim() === KeystrokeCapture.targetPhrase) {
                    setTimeout(() => { input.disabled = true; _submit(); }, 120);
                }
            });
        };

        _renderTake();
    }

    function _renderRecoveryPasswordStep(action) {
        // Called when authLastMethod === "device_recovery" and the user wants
        // to re-enroll keystroke or voice. Normal strong re-auth is impossible
        // because biometrics are failing — so we ask for password only, then
        // call /dashboard/start-recovery which returns a pre-approved token.
        const username = sessionStorage.getItem("authUsername") || "";
        _setSub("Confirm your password to re-enroll without biometrics.");
        contentEl.innerHTML = `
            <div class="rounded-lg p-3 mb-3 flex items-center gap-2 text-xs font-medium"
                 style="background:color-mix(in srgb,var(--color-primary) 8%,transparent);color:var(--color-primary);">
                <span class="material-symbols-outlined text-base">shield</span>
                Device recovery mode — biometric re-auth skipped.
            </div>
            <input id="rcv-pw" type="password" placeholder="Enter your password"
                   class="design-input w-full px-4 py-3 rounded-lg text-sm"
                   autocomplete="current-password"/>
            ${_statusHTML("dash-action-status")}
            <button id="rcv-pw-btn" class="design-btn-primary w-full py-3 mt-3 font-semibold rounded-lg">
                Confirm &amp; continue
            </button>
        `;

        const pwInput = modal.querySelector("#rcv-pw");
        const btn     = modal.querySelector("#rcv-pw-btn");
        pwInput.focus();

        const _submit = async () => {
            const pw = pwInput.value.trim();
            if (!pw) {
                _setStatus("dash-action-status", "❌ Enter your password.", "text-red-400");
                return;
            }
            btn.disabled = true;
            _setStatus("dash-action-status", "⏳ Verifying…", "text-yellow-400");
            try {
                const info = await Api.dashboardStartRecovery(username, pw, action);
                if (info && info.token) {
                    activeToken    = info.token;
                    activeAction   = action;
                    activeLevel    = "strong";
                    phrase         = info.phrase         || "";
                    voiceChallenge = info.voice_challenge || "";
                    if (action === "re-record-keystroke") {
                        _renderReRecordKeystroke();
                    } else {
                        _renderReRecordVoice();
                    }
                } else {
                    const msg = (info && (info.detail || info.error)) || "Wrong password.";
                    _setStatus("dash-action-status", "❌ " + msg, "text-red-400");
                    btn.disabled = false;
                }
            } catch (err) {
                console.error(err);
                _setStatus("dash-action-status", "❌ Server error.", "text-red-400");
                btn.disabled = false;
            }
        };

        btn.addEventListener("click", _submit);
        pwInput.addEventListener("keyup", e => { if (e.key === "Enter") _submit(); });
    }

    // ── Public entry ────────────────────────────────────────────────────
    async function start(action) {
        const username = sessionStorage.getItem("authUsername");
        if (!username) { window.location.href = "/static/pages/login.html"; return; }
        _ensureModal();
        titleEl.textContent = ACTION_TITLES[action] || "Re-authenticate";
        _setSub("Verifying it's really you before this change.");
        contentEl.innerHTML = `<p class="text-center text-sm text-on-surface-variant py-6">Preparing re-auth challenge…</p>`;
        _open();

        // ── Device-recovery shortcut ──────────────────────────────────────
        // If the user reached the dashboard via the password-only recovery
        // link, biometrics are still failing. Skip the normal re-auth flow
        // for re-enroll actions and ask for password only instead.
        const _recoveryActions = ["re-record-keystroke", "re-record-voice"];
        if (sessionStorage.getItem("authLastMethod") === "device_recovery" &&
            _recoveryActions.includes(action)) {
            _renderRecoveryPasswordStep(action);
            return;
        }

        try {
            const info = await Api.dashboardStart(username, action);
            if (!info || !info.token) {
                contentEl.innerHTML = `<p class="text-center text-sm text-red-400 py-6">${info && info.detail ? info.detail : "Could not start re-auth."}</p>`;
                return;
            }
            activeToken    = info.token;
            activeAction   = info.action;
            activeLevel    = info.level || "light";
            phrase         = info.phrase || "";
            voiceChallenge = info.voice_challenge || "";
            _setSub(activeLevel === "strong"
                ? "Verify keystroke + voice, then complete the change."
                : "Verify keystroke to continue.");
            _renderKeystrokeStep();
        } catch (err) {
            console.error(err);
            contentEl.innerHTML = `<p class="text-center text-sm text-red-400 py-6">Server error.</p>`;
        }
    }

    return { start, close };
})();

// Wire dashboard buttons
document.querySelectorAll("[data-action]").forEach(btn => {
    btn.addEventListener("click", () => Dashboard.start(btn.dataset.action));
});
