const API_BASE = String(window.ANDAAZ_API_BASE || "").trim().replace(/\/+$/, "");
const IS_AWS_MODE = Boolean(API_BASE);
const AWS_MAX_UPLOAD_MB = 10;
const AWS_MAX_UPLOAD_BYTES = AWS_MAX_UPLOAD_MB * 1024 * 1024;
const AWS_ALLOWED_EXTS = new Set([".m4a", ".mp3", ".wav", ".ogg", ".webm", ".flac", ".aac", ".amr", ".mp4"]);
const AUTH_TOKEN_KEY = "andaaz_auth_token";

let currentUser = null;

function apiUrl(awsPath, localPath = null) {
  return IS_AWS_MODE ? `${API_BASE}${awsPath}` : `${API_BASE}${localPath || `/api${awsPath}`}`;
}

function getAuthToken() {
  try {
    return window.localStorage.getItem(AUTH_TOKEN_KEY) || "";
  } catch {
    return "";
  }
}

function saveAuthToken(token) {
  if (!token) return;
  try {
    window.localStorage.setItem(AUTH_TOKEN_KEY, token);
  } catch {}
}

function clearAuthToken() {
  try {
    window.localStorage.removeItem(AUTH_TOKEN_KEY);
  } catch {}
}

async function apiFetch(url, options = {}) {
  const headers = new Headers(options.headers || {});
  const token = getAuthToken();
  if (token && !headers.has("Authorization")) {
    headers.set("Authorization", `Bearer ${token}`);
  }
  return fetch(url, { ...options, headers });
}

function resolveAssetUrl(url) {
  if (!url) return "";
  if (/^https?:\/\//i.test(url)) return url;
  return `${API_BASE}${url}`;
}

function syncRecipeQueryParam(recipeId) {
  try {
    const url = new URL(window.location.href);
    if (recipeId) {
      url.searchParams.set("recipe", recipeId);
    } else {
      url.searchParams.delete("recipe");
    }
    window.history.replaceState({}, "", url.toString());
  } catch {}
}

function configureUiForMode() {
  if (!IS_AWS_MODE) return;
  document.querySelector(".optional-json")?.classList.add("hidden");
  const mediaHint = el("media-name");
  if (mediaHint) {
    mediaHint.textContent = "Supports M4A, MP3, WAV, OGG, WebM, FLAC, AAC, AMR, MP4 (max 10 MB, up to 6 min)";
  }
}

let currentPage = "discover";
let lastListPage = "discover";
let currentRecipeId = null;
let currentRecipeData = null;
let currentScale = 1;
let cookingStepIdx = 0;
let recipeRecorder = null;
let recipeStream = null;
let recipeRecordTimer = null;
let recipeRecordStart = 0;
let currentHasAudio = false;
let currentMediaType = null;
let currentRecipeLanguage = null;
let currentStatusFilter = "ALL";
let pollTimer = null;
let searchDebounce = null;
let activeRecorder = null;
let activeRecordBtn = null;
let activeStream = null;
let _checkedRecipeId = null;
let _checkedIngredients = new Set();

const el = (id) => document.getElementById(id);

const MIC_ICON = `<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" y1="19" x2="12" y2="22"/></svg>`;
const SPEAKER_ICON = `<svg viewBox="0 0 24 24" width="17" height="17" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true"><polygon points="11 5 6 9 2 9 2 15 6 15 11 19 11 5"/><path d="M15.54 8.46a5 5 0 0 1 0 7.07"/><path d="M19.07 4.93a10 10 0 0 1 0 14.14"/></svg>`;

function escapeHtml(str) {
  return String(str ?? "")
    .replace(/&/g, "&amp;")
    .replace(/</g, "&lt;")
    .replace(/>/g, "&gt;")
    .replace(/"/g, "&quot;")
    .replace(/'/g, "&#39;");
}

function formatTime(startStr) {
  const sec = Math.max(0, Math.floor(parseFloat(startStr) || 0));
  const m = Math.floor(sec / 60);
  const s = String(sec % 60).padStart(2, "0");
  return `${m}:${s}`;
}

function stateLabel(state) {
  if (state === "FROM_FAMILY_ANSWER") return "From family answer";
  if (state === "UNCLEAR") return "Unclear";
  return "Heard";
}

function initialsFor(title) {
  const words = String(title || "R")
    .trim()
    .split(/\s+/)
    .filter(Boolean);
  if (!words.length) return "R";
  if (words.length === 1) return words[0].slice(0, 2).toUpperCase();
  return (words[0][0] + words[1][0]).toUpperCase();
}

function showToast(msg) {
  const t = el("toast");
  t.textContent = msg;
  t.classList.remove("hidden");
  clearTimeout(t._timer);
  t._timer = setTimeout(() => t.classList.add("hidden"), 3500);
}

function setBanner(msg) {
  const b = el("status-banner");
  if (!msg) {
    b.classList.add("hidden");
    return;
  }
  b.textContent = msg;
  b.classList.remove("hidden");
}

function setBusy(busy) {
  el("submit-btn").disabled = busy;
}

function stopMedia() {
  el("recipe-audio").pause();
  el("recipe-video").pause();
  if (window.speechSynthesis) window.speechSynthesis.cancel();
}

/** Stops playback and clears `src` so stale media streams never linger across recipes. */
function resetMediaElement(mediaEl) {
  mediaEl.pause();
  mediaEl.removeAttribute("src");
  mediaEl.load();
}

const SPEECH_LANG_MAP = {
  en: "en-IN",
  hi: "hi-IN",
  te: "te-IN",
};

const _translationCache = new Map();

function preferredQaLang() {
  const selected = el("qa-language-select")?.value || "auto";
  if (selected !== "auto") return selected;
  return currentRecipeLanguage || "en";
}

async function translateToLang(text, langCode, force = false) {
  if (!text) return text;
  if (!force && langCode === "en" && /^[\x00-\x7F]*$/.test(text)) return text;
  const key = `${langCode}::${force ? "force" : "auto"}::${text}`;
  if (_translationCache.has(key)) return _translationCache.get(key);
  const res = await apiFetch(apiUrl("/translate"), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, targetLang: langCode, force }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok || !data.text) return text;
  _translationCache.set(key, data.text);
  return data.text;
}

const NON_ASCII_QUOTED_RE = /(['‘])([^'’]*[^\x00-\x7F][^'’]*)(['’])/g;
const DEVANAGARI_RE = /[\u0900-\u097F]/;
const TELUGU_RE = /[\u0C00-\u0C7F]/;

function needsQuoteTranslation(quoteText, targetLang) {
  if (!quoteText || targetLang === "auto") return false;
  if (targetLang === "en") return /[^\x00-\x7F]/.test(quoteText);
  if (targetLang === "hi") {
    return !(DEVANAGARI_RE.test(quoteText) && !TELUGU_RE.test(quoteText));
  }
  if (targetLang === "te") {
    return !(TELUGU_RE.test(quoteText) && !DEVANAGARI_RE.test(quoteText));
  }
  return false;
}

async function translateNonAsciiParts(origText, targetLang, wholeTextMode = false) {
  if (!origText || targetLang === "auto") return origText;
  if (!/[^\x00-\x7F]/.test(origText)) return origText;

  if (wholeTextMode) {
    if (!needsQuoteTranslation(origText, targetLang)) return origText;
    const translated = await translateToLang(origText, targetLang, targetLang === "en");
    return translated || origText;
  }

  NON_ASCII_QUOTED_RE.lastIndex = 0;
  const matches = Array.from(origText.matchAll(NON_ASCII_QUOTED_RE));
  if (!matches.length) return origText;

  let result = origText;
  const replaced = new Set();
  for (const m of matches) {
    const fullMatch = m[0];
    if (replaced.has(fullMatch)) continue;
    const openQ = m[1];
    const inner = m[2];
    const closeQ = m[3];
    if (!needsQuoteTranslation(inner, targetLang)) continue;
    const translated = await translateToLang(inner, targetLang, targetLang === "en");
    if (translated && translated !== inner) {
      result = result.replaceAll(fullMatch, `${openQ}${translated}${closeQ}`);
    }
    replaced.add(fullMatch);
  }
  return result;
}

async function applyQuestionTranslations() {
  const selected = el("qa-language-select")?.value || "auto";
  const nodes = Array.from(
    document.querySelectorAll(".question-text[data-orig], .i18n-quote[data-orig]")
  );
  if (!nodes.length) return;
  for (const node of nodes) {
    const orig = node.dataset.orig || "";
    if (!orig) continue;
    if (selected === "auto" || !/[^\x00-\x7F]/.test(orig)) {
      node.textContent = orig;
      continue;
    }
    const wholeMode = node.dataset.mode === "whole";
    const updated = await translateNonAsciiParts(orig, selected, wholeMode);
    if ((el("qa-language-select")?.value || "auto") !== selected) return;
    node.textContent = updated;
  }
}

function speakText(text, langCode = null) {
  if (!window.speechSynthesis || !text) {
    showToast("Speech playback is not supported in this browser.");
    return;
  }
  window.speechSynthesis.cancel();
  const code = langCode || preferredQaLang();
  const targetLocale = SPEECH_LANG_MAP[code] || "en-IN";
  const utter = new SpeechSynthesisUtterance(text);
  utter.lang = targetLocale;
  const voices = window.speechSynthesis.getVoices();
  const match =
    voices.find((v) => v.lang.toLowerCase() === targetLocale.toLowerCase()) ||
    voices.find((v) => v.lang.toLowerCase().startsWith(code));
  if (match) utter.voice = match;
  window.speechSynthesis.speak(utter);
}

window.speakQuestion = async function (btn) {
  const code = preferredQaLang();
  const orig = btn.dataset.text || "";
  let spoken = orig;
  if (code !== "en") {
    btn.disabled = true;
    spoken = await translateToLang(orig, code);
    btn.disabled = false;
  }
  // Only the spoken voice uses the selected language; question text stays in English
  speakText(spoken, code);
};

window.readAllQuestions = async function () {
  const buttons = Array.from(document.querySelectorAll("#questions-list .btn-speak-q"));
  if (!buttons.length) {
    showToast("All questions are already answered.");
    return;
  }
  const code = preferredQaLang();
  const readBtn = el("read-all-btn");
  if (readBtn) readBtn.disabled = true;
  const parts = [];
  for (let i = 0; i < buttons.length; i++) {
    const orig = buttons[i].dataset.text || "";
    const spoken = code === "en" ? orig : await translateToLang(orig, code);
    parts.push(spoken);
  }
  if (readBtn) readBtn.disabled = false;
  speakText(parts.join(". "), code);
};

function blobToBase64(blob) {
  return new Promise((resolve, reject) => {
    const reader = new FileReader();
    reader.onloadend = () => {
      const res = String(reader.result || "");
      const idx = res.indexOf(",");
      resolve(idx >= 0 ? res.slice(idx + 1) : res);
    };
    reader.onerror = () => reject(new Error("Could not read voice recording."));
    reader.readAsDataURL(blob);
  });
}

async function transcribeBlob(blob, language, mode = "transcribe") {
  const ext = blob.type.includes("mp4") ? "mp4" : blob.type.includes("ogg") ? "ogg" : "webm";
  let res;
  if (IS_AWS_MODE) {
    const audioBase64 = await blobToBase64(blob);
    res = await apiFetch(apiUrl("/transcribe"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        audioBase64,
        filename: `voice.${ext}`,
        language: language || "auto",
        mode,
      }),
    });
  } else {
    const fd = new FormData();
    fd.append("audio", blob, `voice.${ext}`);
    fd.append("language", language || "auto");
    fd.append("mode", mode);
    res = await apiFetch(apiUrl("/transcribe"), { method: "POST", body: fd });
  }
  const data = await res.json().catch(() => ({}));
  if (!res.ok) {
    throw new Error(data.detail || "Voice transcription failed.");
  }
  return data;
}

async function toggleVoiceRecording(btn, language, onTranscript, mode = "transcribe") {
  // Second click stops the current recording
  if (activeRecorder && activeRecorder.state === "recording") {
    const wasSameBtn = activeRecordBtn === btn;
    activeRecorder.stop();
    if (wasSameBtn) return;
  }

  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === "undefined") {
    showToast("Microphone recording is not supported in this browser.");
    return;
  }

  try {
    activeStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch {
    showToast("Microphone access denied.");
    return;
  }

  const chunks = [];
  const recorder = new MediaRecorder(activeStream);
  activeRecorder = recorder;
  activeRecordBtn = btn;
  btn.classList.add("is-recording");
  btn.setAttribute("aria-pressed", "true");
  showToast("Listening... tap mic again to stop.");

  recorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) chunks.push(e.data);
  };

  recorder.onstop = async () => {
    btn.classList.remove("is-recording");
    btn.removeAttribute("aria-pressed");
    if (activeStream) {
      activeStream.getTracks().forEach((t) => t.stop());
      activeStream = null;
    }
    activeRecorder = null;
    activeRecordBtn = null;

    if (!chunks.length) return;
    const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
    showToast("Processing voice...");
    btn.disabled = true;
    try {
      const result = await transcribeBlob(blob, language, mode);
      const text = (result.text || "").trim();
      if (!text) {
        showToast("No speech detected. Try again.");
        return;
      }
      onTranscript(text, result);
    } catch (err) {
      showToast(err.message || "Could not transcribe voice clip.");
    } finally {
      btn.disabled = false;
    }
  };

  recorder.start();
}

window.recordQuestionAnswer = function (btn) {
  const form = btn.closest("form");
  const input = form?.querySelector("input[name='answer']");
  if (!input) return;
  const lang = el("qa-language-select")?.value || "auto";
  toggleVoiceRecording(
    btn,
    lang,
    async (text, result) => {
      const englishAnswer = result.translated
        ? text
        : await translateToLang(text, "en", true);
      input.value = englishAnswer || text;
      input.focus();
      showToast("Filled answer in English. Review and tap Save.");
    },
    "translate"
  );
};

function switchPage(page) {
  currentPage = page;
  el("nav-discover").classList.toggle("active", page === "discover");
  el("nav-add").classList.toggle("active", page === "add");

  el("discover-page").classList.toggle("hidden", page !== "discover");
  el("add-page").classList.toggle("hidden", page !== "add");

  if (page === "discover") {
    lastListPage = "discover";
    el("recipe-section").classList.add("hidden");
    syncRecipeQueryParam(null);
    stopMedia();
    loadCuratedRecipes();
  } else if (page === "add") {
    lastListPage = "add";
    el("recipe-section").classList.add("hidden");
    syncRecipeQueryParam(null);
    loadHistory();
  }
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function backFromDetail() {
  clearTimeout(pollTimer);
  stopMedia();
  switchPage(lastListPage || "discover");
}

window.switchPage = switchPage;
window.backFromDetail = backFromDetail;

function renderVisualEvidence(ev, label) {
  if (!ev) return "";
  const thumb = ev.frameUrl
    ? `<img class="frame-thumb" src="${escapeHtml(resolveAssetUrl(ev.frameUrl))}" alt="${escapeHtml(label)}"
            loading="lazy"
            data-start="${escapeHtml(ev.frameTime)}"
            data-label="${escapeHtml(label)}"
            onclick="jumpAudio(this.dataset.start, this.dataset.label)" />`
    : "";
  const notes = [];
  if (ev.gesture) notes.push(`<strong>Gesture:</strong> ${escapeHtml(ev.gesture)}`);
  if (ev.observation) notes.push(`<strong>Seen:</strong> ${escapeHtml(ev.observation)}`);
  if (!thumb && !notes.length) return "";
  const textHtml = notes.length
    ? `<div class="visual-notes">${notes.join(" &middot; ")} <span class="muted">(${formatTime(ev.frameTime)})</span></div>`
    : `<div class="visual-notes muted">Frame at ${formatTime(ev.frameTime)}</div>`;
  return `<div class="visual-evidence">${thumb}${textHtml}</div>`;
}

function jumpAudio(startStr, label) {
  const rawSec = parseFloat(startStr) || 0;
  // Play from 0.5s before the item's timestamp so the listener catches the lead-in
  const sec = Math.max(0, rawSec - 0.5);
  if (!currentHasAudio) {
    if (currentRecipeData?.mediaExpired) {
      showToast("Original audio/video expired after 7 days (recipe & method preserved).");
    } else {
      showToast(`Timestamp is ${formatTime(startStr)} (${rawSec}s) — no media file attached.`);
    }
    return;
  }
  const player = currentMediaType === "video" ? el("recipe-video") : el("recipe-audio");
  el("audio-jump-label").textContent = `Playing from ${formatTime(sec)} — ${label}`;
  if (currentMediaType === "video") {
    el("audio-bar").scrollIntoView({ behavior: "smooth", block: "nearest" });
  }
  const playAt = () => {
    player.currentTime = sec;
    player.play().catch(() => {});
  };
  if (player.readyState >= 1) {
    playAt();
  } else {
    player.addEventListener("loadedmetadata", playAt, { once: true });
    player.load();
  }
}

window.jumpAudio = jumpAudio;

async function checkHealth() {
  try {
    const res = await fetch(apiUrl("/health"));
    const data = await res.json();
    el("model-badge").textContent = `${data.provider} • ${data.model}`;
  } catch {
    el("model-badge").textContent = "Backend offline";
  }
}

function showAuthError(msg) {
  const box = el("auth-error");
  if (!box) return;
  if (!msg) {
    box.classList.add("hidden");
    box.textContent = "";
    return;
  }
  box.textContent = msg;
  box.classList.remove("hidden");
}

function switchAuthTab(tab) {
  const isLogin = tab === "login";
  el("auth-tab-login").classList.toggle("active", isLogin);
  el("auth-tab-register").classList.toggle("active", !isLogin);
  el("login-form").classList.toggle("hidden", !isLogin);
  el("register-form").classList.toggle("hidden", isLogin);
  showAuthError("");
}

window.switchAuthTab = switchAuthTab;

function setAuthenticatedUI(user) {
  currentUser = user;
  const loggedIn = Boolean(user);
  el("auth-page").classList.toggle("hidden", loggedIn);
  el("page-nav").classList.toggle("hidden", !loggedIn);
  el("user-menu").classList.toggle("hidden", !loggedIn);
  if (loggedIn) {
    el("user-badge").textContent = `${user.displayName} (@${user.username})`;
    loadUsersDropdown();
    const initialRecipeParam = new URLSearchParams(window.location.search).get("recipe");
    if (initialRecipeParam) {
      selectRecipe(initialRecipeParam.trim(), "discover");
    } else {
      switchPage("discover");
    }
  } else {
    el("discover-page").classList.add("hidden");
    el("add-page").classList.add("hidden");
    el("recipe-section").classList.add("hidden");
    stopMedia();
    clearTimeout(pollTimer);
  }
}

async function checkAuth() {
  if (IS_AWS_MODE && !getAuthToken()) {
    setAuthenticatedUI(null);
    return;
  }
  try {
    const res = await apiFetch(apiUrl("/auth/me"));
    if (res.ok) {
      const data = await res.json();
      setAuthenticatedUI(data.user);
      return;
    }
  } catch {}
  clearAuthToken();
  setAuthenticatedUI(null);
}

window.logoutUser = async function () {
  try {
    await apiFetch(apiUrl("/auth/logout"), { method: "POST" });
  } catch {}
  clearAuthToken();
  currentRecipeId = null;
  currentRecipeData = null;
  syncRecipeQueryParam(null);
  setAuthenticatedUI(null);
  showToast("Logged out.");
};

async function loadUsersDropdown() {
  const sel = el("filter-user");
  if (!sel) return;
  const prev = sel.value || "all";
  try {
    const res = await apiFetch(apiUrl("/users"));
    const users = await res.json();
    const opts = [
      `<option value="all">All cooks</option>`,
      `<option value="__mine__">My recipes</option>`,
      ...users
        .filter((u) => !currentUser || u.username !== currentUser.username)
        .map(
          (u) =>
            `<option value="${escapeHtml(u.username)}">${escapeHtml(u.displayName)} (@${escapeHtml(u.username)})</option>`
        ),
    ];
    sel.innerHTML = opts.join("");
    if (Array.from(sel.options).some((o) => o.value === prev)) {
      sel.value = prev;
    }
  } catch {}
}

async function loadCuratedRecipes() {
  const q = el("search-input").value.trim();
  const lang = el("filter-language").value;
  const userFilter = el("filter-user")?.value || "all";
  el("clear-search-btn").classList.toggle("hidden", !q);

  const params = new URLSearchParams({ curated_only: "true" });
  if (q) params.set("q", q);
  if (lang && lang !== "all") params.set("language", lang);
  if (userFilter === "__mine__") {
    params.set("scope", "mine");
  } else if (userFilter && userFilter !== "all") {
    params.set("owner", userFilter);
  }
  if (currentStatusFilter && currentStatusFilter !== "ALL") {
    params.set("status", currentStatusFilter);
  }

  try {
    const res = await apiFetch(apiUrl(`/recipes?${params.toString()}`));
    const items = await res.json();
    const grid = el("curated-grid");
    const empty = el("discover-empty");
    const count = el("results-count");

    count.textContent = q
      ? `${items.length} curated recipe${items.length === 1 ? "" : "s"} for “${q}”`
      : `${items.length} curated recipe${items.length === 1 ? "" : "s"}`;

    if (!items.length) {
      grid.innerHTML = "";
      empty.classList.remove("hidden");
      return;
    }

    empty.classList.add("hidden");
    grid.innerHTML = items
      .map((r) => {
        const cover = r.thumbnailUrl
          ? `<img src="${escapeHtml(resolveAssetUrl(r.thumbnailUrl))}" alt="${escapeHtml(r.title)}" loading="lazy" />`
          : `<span class="cover-fallback">${escapeHtml(initialsFor(r.title))}</span>`;
        const preview = r.previewIngredients && r.previewIngredients.length
          ? `Includes ${r.previewIngredients.map(escapeHtml).join(", ")}`
          : "Tap to view ingredients and cooking steps.";
        const statusText = r.status.replace(/_/g, " ");
        const langBadge = r.languageLabel
          ? `<span class="pill pill-muted">${escapeHtml(r.languageLabel)}</span>`
          : "";
        const ownerDisplay = r.ownerName || r.ownerUsername || "Community";
        const youBadge = r.isOwner ? `<span class="owner-you">You</span>` : "";
        const matchTag = r.matchedBy === "user" ? `<span class="match-tag">Cook match</span>` : "";
        return `
          <article class="curated-card" data-id="${escapeHtml(r.recipeId)}" onclick="selectRecipe(this.dataset.id, 'discover')">
            <div class="curated-cover">
              ${cover}
              <span class="pill pill-${escapeHtml(r.status)} cover-badge">${escapeHtml(statusText)}</span>
            </div>
            <div class="curated-body">
              <h3 class="curated-title">${escapeHtml(r.title)}</h3>
              <p class="curated-owner">by <strong>${escapeHtml(ownerDisplay)}</strong> ${youBadge} ${matchTag}</p>
              <p class="curated-preview">${preview}</p>
              <div class="curated-meta">
                <span>${r.ingredientCount} ingredients &middot; ${r.stepCount} steps</span>
                ${langBadge}
              </div>
            </div>
          </article>`;
      })
      .join("");
  } catch {
    el("results-count").textContent = "Could not load recipes.";
  }
}

function historyChipLabel(r) {
  const title = String(r.title || "Untitled Recipe").trim();
  return title.length > 28 ? `${title.slice(0, 27)}…` : title;
}

async function loadHistory() {
  try {
    const res = await apiFetch(apiUrl("/recipes?scope=mine"));
    const items = await res.json();
    const sec = el("history-section");
    const list = el("history-list");
    const clearBtn = el("clear-failed-btn");
    if (!items.length) {
      sec.classList.add("hidden");
      clearBtn?.classList.add("hidden");
      return;
    }
    const failedCount = items.filter((r) => r.status === "FAILED").length;
    if (clearBtn) {
      clearBtn.classList.toggle("hidden", failedCount === 0);
      clearBtn.textContent = `Clear failed (${failedCount})`;
    }
    sec.classList.remove("hidden");
    list.innerHTML = items
      .map(
        (r) => `
        <button class="history-chip ${r.recipeId === currentRecipeId ? "active" : ""} ${r.status === "FAILED" ? "is-failed" : ""}"
                data-id="${escapeHtml(r.recipeId)}"
                title="${escapeHtml(r.title)}"
                onclick="selectRecipe(this.dataset.id, 'add')">
          <span class="history-dot dot-${escapeHtml(r.status)}"></span>
          <span>${escapeHtml(historyChipLabel(r))}</span>
        </button>`
      )
      .join("");
  } catch {}
}

window.clearFailedRecipes = async function () {
  const btn = el("clear-failed-btn");
  if (!window.confirm("Delete all of your failed recipes permanently?")) return;
  if (btn) btn.disabled = true;
  try {
    const res = await apiFetch(apiUrl("/recipes/failed"), { method: "DELETE" });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      showToast(data.detail || "Could not clear failed recipes.");
      return;
    }
    const deletedIds = new Set(data.deletedIds || []);
    const count = Number(data.deletedCount || deletedIds.size || 0);
    if (currentRecipeId && deletedIds.has(currentRecipeId)) {
      currentRecipeId = null;
      currentRecipeData = null;
      syncRecipeQueryParam(null);
      el("recipe-section").classList.add("hidden");
    }
    showToast(count ? `Cleared ${count} failed recipe${count === 1 ? "" : "s"}.` : "No failed recipes to clear.");
    loadHistory();
    loadCuratedRecipes();
  } catch {
    showToast("Could not reach the server.");
  } finally {
    if (btn) btn.disabled = false;
  }
};

window.selectRecipe = async function (recipeId, fromPage = "discover") {
  clearTimeout(pollTimer);
  lastListPage = fromPage;
  currentRecipeId = recipeId;
  if (IS_AWS_MODE) syncRecipeQueryParam(recipeId);
  if (fromPage === "discover") {
    el("discover-page").classList.add("hidden");
    el("add-page").classList.add("hidden");
  }
  await fetchAndRender(recipeId);
  if (fromPage === "add") loadHistory();
  window.scrollTo({ top: 0, behavior: "smooth" });
};

async function fetchAndRender(recipeId) {
  clearTimeout(pollTimer);
  const url = apiUrl(`/recipes/${encodeURIComponent(recipeId)}`);
  let res;
  try {
    res = await apiFetch(url);
  } catch {
    setBanner("Could not reach the server while checking status.");
    return;
  }
  if (!res.ok) {
    const errData = await res.json().catch(() => ({}));
    const msg =
      res.status === 404
        ? errData.detail || `Recipe '${recipeId}' was not found (404).`
        : errData.detail || "Could not load recipe.";
    setBanner("");
    renderRecipe({
      recipeId,
      status: "FAILED",
      title: res.status === 404 ? "Recipe Not Found" : "Could Not Load Recipe",
      audioKey: "",
      ingredients: [],
      steps: [],
      questions: [],
      errorMessage: msg,
    });
    showToast(msg);
    return;
  }
  const recipe = await res.json();
  if (recipeId !== currentRecipeId) return;
  renderRecipe(recipe);

  const pollInterval = IS_AWS_MODE ? 3000 : 1500;
  if (recipe.status === "UPLOADING") {
    setBanner("Uploading audio...");
    pollTimer = setTimeout(() => fetchAndRender(recipeId), pollInterval);
  } else if (recipe.status === "TRANSCRIBING") {
    setBanner("Transcribing audio with Sarvam AI (EN / HI / TE)...");
    pollTimer = setTimeout(() => fetchAndRender(recipeId), pollInterval);
  } else if (recipe.status === "EXTRACTING") {
    const lowerTitle = (recipe.title || "").toLowerCase();
    const msg = lowerTitle.includes("video frames")
      ? "Analyzing video keyframes & gestures..."
      : lowerTitle.includes("support judge")
        ? "Verifying quotes with support judge..."
        : "Extracting & verifying recipe...";
    setBanner(msg);
    pollTimer = setTimeout(() => fetchAndRender(recipeId), pollInterval);
  } else {
    setBanner("");
    if (recipe.notRecipe) {
      showToast(recipe.errorMessage || "Please upload a recipe video or audio clip.");
    }
    loadHistory();
  }
}

/** Multiplies every numeric amount in `qty` by `factor` for recipe scaling. */
function formatScaledQuantity(qty, factor) {
  if (!qty) return null;
  if (factor === 1) return qty;
  return qty.replace(/(\d+(?:\.\d+)?)/g, (numStr) => {
    const val = parseFloat(numStr) * factor;
    if (!Number.isFinite(val)) return numStr;
    return Number.isInteger(val) ? String(val) : String(Math.round(val * 100) / 100);
  });
}

window.setScale = function (factor) {
  const num = parseFloat(factor);
  if (!Number.isFinite(num) || num <= 0 || num > 1000) {
    showToast("Enter a scale value between 0.1 and 1000.");
    return;
  }
  currentScale = Math.round(num * 100) / 100;
  let matchedPreset = false;
  document.querySelectorAll(".scale-btn[data-scale]").forEach((b) => {
    const isMatch = parseFloat(b.dataset.scale) === currentScale;
    b.classList.toggle("active", isMatch);
    if (isMatch) matchedPreset = true;
  });
  const customInput = el("custom-scale-input");
  if (customInput) {
    customInput.value = matchedPreset ? "" : String(currentScale);
  }
  const note = el("scale-note");
  if (note) {
    note.classList.toggle("hidden", currentScale === 1);
    note.textContent = `Scaled to ${currentScale}× — all ingredient quantities are scaled.`;
  }
  if (currentRecipeData) renderRecipe(currentRecipeData);
};

window.applyCustomScale = function (event) {
  event.preventDefault();
  const raw = el("custom-scale-input")?.value?.trim();
  if (!raw) return;
  window.setScale(raw);
};

window.openRenameForm = function () {
  if (!currentRecipeData || !currentRecipeData.isOwner) return;
  const form = el("rename-form");
  const titleRow = document.querySelector(".recipe-title-row");
  const input = el("rename-input");
  if (!form || !input) return;
  input.value = currentRecipeData.title || "";
  if (titleRow) titleRow.classList.add("hidden");
  form.classList.remove("hidden");
  input.focus();
  input.select();
};

window.cancelRenameForm = function () {
  const form = el("rename-form");
  const titleRow = document.querySelector(".recipe-title-row");
  if (form) form.classList.add("hidden");
  if (titleRow) titleRow.classList.remove("hidden");
};

window.submitRename = async function (event) {
  event.preventDefault();
  if (!currentRecipeId) return;
  const input = el("rename-input");
  const newTitle = (input?.value || "").trim();
  if (!newTitle) {
    showToast("Recipe name cannot be empty.");
    return;
  }
  const submitBtn = event.target.querySelector("button[type='submit']");
  if (submitBtn) submitBtn.disabled = true;
  try {
    const res = await apiFetch(apiUrl(`/recipes/${encodeURIComponent(currentRecipeId)}`), {
      method: "PATCH",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ title: newTitle }),
    });
    if (!res.ok) {
      const err = await res.json().catch(() => ({}));
      showToast(err.detail || "Could not rename recipe.");
      return;
    }
    const updated = await res.json();
    window.cancelRenameForm();
    renderRecipe(updated);
    showToast("Recipe name updated.");
    loadHistory();
    loadCuratedRecipes();
  } finally {
    if (submitBtn) submitBtn.disabled = false;
  }
};

window.retryCurrentRecipe = async function () {
  if (!currentRecipeId) return;
  const retryBtn = el("retry-recipe-btn");
  const errRetryBtn = el("error-retry-btn");
  if (retryBtn) retryBtn.disabled = true;
  if (errRetryBtn) errRetryBtn.disabled = true;
  setBanner("Retrying recipe processing...");
  try {
    const res = await apiFetch(apiUrl(`/recipes/${encodeURIComponent(currentRecipeId)}/retry`), {
      method: "POST",
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      setBanner("");
      showToast(data.detail || "Could not retry recipe.");
      return;
    }
    renderRecipe(data);
    loadHistory();
    clearTimeout(pollTimer);
    const pollInterval = IS_AWS_MODE ? 3000 : 1500;
    pollTimer = setTimeout(() => fetchAndRender(currentRecipeId), pollInterval);
    showToast("Retrying recipe...");
  } catch {
    setBanner("");
    showToast("Could not reach the server.");
  } finally {
    if (retryBtn) retryBtn.disabled = false;
    if (errRetryBtn) errRetryBtn.disabled = false;
  }
};

window.copyShareLink = async function () {
  if (!currentRecipeId) return;
  const url = new URL(window.location.href);
  url.searchParams.set("recipe", currentRecipeId);
  try {
    await navigator.clipboard.writeText(url.toString());
    showToast("Recipe link copied to clipboard.");
  } catch {
    showToast("Could not copy link automatically.");
  }
};

window.deleteCurrentRecipe = async function () {
  if (!currentRecipeId) return;
  if (!window.confirm("Delete this recipe and its stored audio/frames permanently?")) return;
  const res = await apiFetch(apiUrl(`/recipes/${encodeURIComponent(currentRecipeId)}`), { method: "DELETE" });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    showToast(err.detail || "Could not delete recipe.");
    return;
  }
  if (IS_AWS_MODE) {
    syncRecipeQueryParam(null);
  }
  currentRecipeId = null;
  currentRecipeData = null;
  showToast("Recipe deleted.");
  switchPage("discover");
};

function renderCookingStep() {
  const steps = currentRecipeData?.steps || [];
  if (!steps.length) return;
  cookingStepIdx = Math.max(0, Math.min(cookingStepIdx, steps.length - 1));
  const st = steps[cookingStepIdx];
  el("cooking-progress").textContent = `Step ${cookingStepIdx + 1} of ${steps.length}`;
  el("cooking-step-text").textContent = st.text;
  el("cooking-quote").textContent = `“${st.quote}”`;
  const cueEl = el("cooking-cue");
  if (st.cue) {
    cueEl.textContent = `Cue: ${st.cue}`;
    cueEl.classList.remove("hidden");
  } else {
    cueEl.classList.add("hidden");
  }
  const visEl = el("cooking-visual");
  if (visEl) {
    if (st.visualEvidence) {
      visEl.innerHTML = renderVisualEvidence(st.visualEvidence, `Step ${cookingStepIdx + 1}`);
      visEl.classList.remove("hidden");
    } else {
      visEl.innerHTML = "";
      visEl.classList.add("hidden");
    }
  }
  el("cooking-play-btn").onclick = () => jumpAudio(st.start, `Step ${cookingStepIdx + 1}`);
  el("cooking-speak-btn").onclick = () => speakText(st.text);
  el("cooking-prev-btn").disabled = cookingStepIdx === 0;
  el("cooking-next-btn").disabled = cookingStepIdx >= steps.length - 1;
}

window.openCookingMode = function () {
  if (!(currentRecipeData?.steps || []).length) return;
  cookingStepIdx = 0;
  renderCookingStep();
  el("cooking-modal").classList.remove("hidden");
};

window.closeCookingMode = function () {
  el("cooking-modal").classList.add("hidden");
  if (window.speechSynthesis) window.speechSynthesis.cancel();
};

window.stepCookingMode = function (delta) {
  cookingStepIdx += delta;
  renderCookingStep();
};

window.toggleRecipeRecording = async function (btn) {
  const label = el("record-recipe-label");
  if (recipeRecorder && recipeRecorder.state === "recording") {
    recipeRecorder.stop();
    return;
  }
  if (!navigator.mediaDevices || !navigator.mediaDevices.getUserMedia || typeof MediaRecorder === "undefined") {
    showToast("Microphone recording is not supported in this browser.");
    return;
  }
  try {
    recipeStream = await navigator.mediaDevices.getUserMedia({ audio: true });
  } catch {
    showToast("Microphone access denied.");
    return;
  }

  const chunks = [];
  const recorder = new MediaRecorder(recipeStream);
  recipeRecorder = recorder;
  recipeRecordStart = Date.now();
  btn.classList.add("btn-recording");
  label.textContent = "Stop (0:00)";
  recipeRecordTimer = setInterval(() => {
    const sec = Math.floor((Date.now() - recipeRecordStart) / 1000);
    label.textContent = `Stop (${formatTime(sec)})`;
    if (sec >= 360 && recorder.state === "recording") recorder.stop();
  }, 500);

  recorder.ondataavailable = (e) => {
    if (e.data && e.data.size > 0) chunks.push(e.data);
  };
  recorder.onstop = () => {
    clearInterval(recipeRecordTimer);
    btn.classList.remove("btn-recording");
    label.textContent = "Record Audio";
    if (recipeStream) {
      recipeStream.getTracks().forEach((t) => t.stop());
      recipeStream = null;
    }
    recipeRecorder = null;
    if (!chunks.length) return;
    const ext = recorder.mimeType.includes("mp4") ? "mp4" : recorder.mimeType.includes("ogg") ? "ogg" : "webm";
    const blob = new Blob(chunks, { type: recorder.mimeType || "audio/webm" });
    const langVal = el("language-select").value;
    if (IS_AWS_MODE) {
      const recordedFile = new File([blob], `recording.${ext}`, { type: blob.type });
      uploadFileToAws(recordedFile, langVal, { isAudioOnly: true });
      return;
    }
    const fd = new FormData();
    fd.append("media", blob, `recording.${ext}`);
    fd.append("language", langVal);
    startJob(fd, "Uploading recorded recipe audio...");
  };
  recorder.start();
};

function renderRecipe(recipe) {
  currentRecipeData = recipe;
  if (recipe.recipeId !== _checkedRecipeId) {
    _checkedRecipeId = recipe.recipeId;
    _checkedIngredients = new Set();
  }
  const isOwner = Boolean(recipe.isOwner);
  const canRetry =
    isOwner &&
    recipe.status === "FAILED" &&
    !recipe.notRecipe &&
    Boolean(recipe.hasAudio);
  const canShare = recipe.status === "READY" && !recipe.notRecipe;
  el("recipe-section").classList.remove("hidden");
  el("recipe-title").textContent = recipe.title;
  el("cooking-mode-btn")?.classList.toggle("hidden", !(recipe.steps && recipe.steps.length));
  el("retry-recipe-btn")?.classList.toggle("hidden", !canRetry);
  el("share-recipe-btn")?.classList.toggle("hidden", !canShare);
  el("delete-recipe-btn")?.classList.toggle("hidden", !isOwner);
  const canRename = isOwner && !recipe.notRecipe && !["UPLOADING", "TRANSCRIBING", "EXTRACTING"].includes(recipe.status);
  el("rename-recipe-btn")?.classList.toggle("hidden", !canRename);
  if (!canRename) window.cancelRenameForm();

  const ownerMeta = el("owner-meta");
  if (ownerMeta) {
    const ownerLabel = recipe.ownerName || recipe.ownerUsername || "Community";
    ownerMeta.innerHTML = isOwner
      ? `Created by <strong>${escapeHtml(ownerLabel)}</strong> <span class="owner-you">You</span>`
      : `Created by <strong>${escapeHtml(ownerLabel)}</strong> <span class="readonly-pill">Read-only</span>`;
    ownerMeta.classList.remove("hidden");
  }

  currentRecipeLanguage = recipe.language || null;
  if (el("qa-language-select") && currentRecipeLanguage && !el("qa-language-select").dataset.userChanged) {
    el("qa-language-select").value = currentRecipeLanguage;
  }
  const srcMeta = el("source-meta");
  if (recipe.mediaExpired && !recipe.notRecipe) {
    srcMeta.textContent = "Original audio/video expired after 7 days (saved recipe & method are preserved).";
    srcMeta.classList.remove("hidden");
  } else {
    srcMeta.classList.add("hidden");
  }

  const statusPill = el("recipe-status");
  statusPill.textContent = recipe.notRecipe ? "NOT A RECIPE" : recipe.status.replace(/_/g, " ");
  statusPill.className = `pill pill-${recipe.status}`;

  currentHasAudio = Boolean(recipe.hasAudio && recipe.audioUrl);
  currentMediaType = recipe.mediaType || (currentHasAudio ? "audio" : null);
  const audioBar = el("audio-bar");
  const audioEl = el("recipe-audio");
  const videoEl = el("recipe-video");
  const mediaTitle = el("media-title");

  if (currentHasAudio && !recipe.notRecipe) {
    audioBar.classList.remove("hidden");
    const targetSrc = resolveAssetUrl(recipe.audioUrl);

    if (currentMediaType === "video") {
      audioBar.classList.add("is-video");
      mediaTitle.textContent = "Original Video";
      resetMediaElement(audioEl);
      audioEl.classList.add("hidden");
      videoEl.classList.remove("hidden");
      if (!videoEl.getAttribute("src") || videoEl.dataset.recipeId !== recipe.recipeId) {
        videoEl.dataset.recipeId = recipe.recipeId;
        videoEl.src = targetSrc;
        el("audio-jump-label").textContent = "Tap Play on any ingredient or step to jump in the video";
      }
    } else {
      audioBar.classList.remove("is-video");
      mediaTitle.textContent = "Original Audio";
      resetMediaElement(videoEl);
      videoEl.classList.add("hidden");
      audioEl.classList.remove("hidden");
      if (!audioEl.getAttribute("src") || audioEl.dataset.recipeId !== recipe.recipeId) {
        audioEl.dataset.recipeId = recipe.recipeId;
        audioEl.src = targetSrc;
        el("audio-jump-label").textContent = "Tap Play on any ingredient or step to jump";
      }
    }
  } else {
    audioBar.classList.add("hidden");
    audioBar.classList.remove("is-video");
    resetMediaElement(audioEl);
    resetMediaElement(videoEl);
  }

  const notRecipeBox = el("not-recipe-box");
  const errBox = el("error-box");
  const qCard = el("questions-card");
  const recipeCols = el("recipe-columns");

  if (recipe.notRecipe) {
    el("not-recipe-text").textContent =
      recipe.errorMessage || "This does not appear to be a recipe video or audio. Please upload a recipe video.";
    notRecipeBox.classList.remove("hidden");
    errBox.classList.add("hidden");
    qCard.classList.add("hidden");
    recipeCols.classList.add("hidden");
    el("curated-final-card")?.classList.add("hidden");
    if (el("curated-final-body")) el("curated-final-body").innerHTML = "";
    el("recipe-stats").innerHTML = recipe.languageLabel
      ? `<span class="pill pill-muted">Language: ${escapeHtml(recipe.languageLabel)}</span>`
      : "";
    return;
  }

  notRecipeBox.classList.add("hidden");

  if (recipe.status === "FAILED") {
    const errText = el("error-text");
    const errActions = el("error-actions");
    const msg = recipe.errorMessage || "Something went wrong while processing this clip.";
    if (errText) {
      errText.textContent = msg;
    } else {
      errBox.textContent = msg;
    }
    if (errActions) {
      const actionBtns = [];
      if (canRetry) {
        actionBtns.push(
          `<button type="button" id="error-retry-btn" class="btn btn-primary btn-sm" onclick="retryCurrentRecipe()">Retry</button>`
        );
      }
      errActions.innerHTML = actionBtns.join("");
      errActions.classList.toggle("hidden", actionBtns.length === 0);
    }
    errBox.classList.remove("hidden");
    qCard.classList.add("hidden");
    recipeCols.classList.add("hidden");
    el("curated-final-card")?.classList.add("hidden");
    if (el("curated-final-body")) el("curated-final-body").innerHTML = "";
    el("recipe-stats").innerHTML = "";
    return;
  }

  errBox.classList.add("hidden");
  recipeCols.classList.remove("hidden");

  const allItems = [...(recipe.ingredients || []), ...(recipe.steps || [])];
  const heard = allItems.filter((i) => i.state === "HEARD").length;
  const unclear = allItems.filter((i) => i.state === "UNCLEAR").length;
  const family = allItems.filter((i) => i.state === "FROM_FAMILY_ANSWER").length;
  const langPill = recipe.languageLabel
    ? `<span class="pill pill-muted">Language: ${escapeHtml(recipe.languageLabel)}</span>`
    : "";
  el("recipe-stats").innerHTML = `
    ${langPill}
    <span class="pill pill-HEARD">${heard} Heard</span>
    <span class="pill pill-UNCLEAR">${unclear} Unclear</span>
    <span class="pill pill-FROM_FAMILY_ANSWER">${family} From family answer</span>
  `;

  const qList = el("questions-list");
  if (recipe.questions && recipe.questions.length && (isOwner || recipe.questions.some((q) => q.answer))) {
    qCard.classList.remove("hidden");
    qList.innerHTML = recipe.questions
      .map((q) => {
        if (q.answer) {
          return `
            <div class="question-item">
              <div class="question-text" data-orig="${escapeHtml(q.text)}">${escapeHtml(q.text)}</div>
              <div class="answered-note">Answered: ${escapeHtml(q.answer)}</div>
            </div>`;
        }
        if (!isOwner) return "";
        return `
          <div class="question-item">
            <div class="question-row-top">
              <div><strong class="question-text" data-orig="${escapeHtml(q.text)}">${escapeHtml(q.text)}</strong></div>
              <button type="button" class="btn btn-icon btn-speak-q"
                      data-text="${escapeHtml(q.text)}"
                      title="Listen to question"
                      aria-label="Listen to question"
                      onclick="speakQuestion(this)">${SPEAKER_ICON}</button>
            </div>
            <form class="question-form" data-qid="${escapeHtml(q.id)}" onsubmit="submitAnswer(event, this.dataset.qid)">
              <input type="text" name="answer" maxlength="200" placeholder="Type or speak cook's answer (EN / HI / TE, max 200 chars)" required />
              <button type="button" class="btn btn-icon" title="Answer by voice" aria-label="Answer by voice" onclick="recordQuestionAnswer(this)">${MIC_ICON}</button>
              <button type="submit" class="btn btn-primary">Save</button>
            </form>
          </div>`;
      })
      .join("");
  } else {
    qCard.classList.add("hidden");
  }

  const openQuestionFor = (targetType, targetIndex) =>
    isOwner
      ? (recipe.questions || []).find(
          (q) => !q.answer && q.targetType === targetType && q.targetIndex === targetIndex
        )
      : null;

  const renderInlineQuestion = (q) => {
    if (!q) return "";
    return `
      <div class="inline-question">
        <div class="question-row-top">
          <span class="inline-q-text question-text" data-orig="${escapeHtml(q.text)}">${escapeHtml(q.text)}</span>
          <button type="button" class="btn btn-icon btn-speak-q"
                  data-text="${escapeHtml(q.text)}"
                  title="Listen to question"
                  aria-label="Listen to question"
                  onclick="speakQuestion(this)">${SPEAKER_ICON}</button>
        </div>
        <form class="question-form" data-qid="${escapeHtml(q.id)}" onsubmit="submitAnswer(event, this.dataset.qid)">
          <input type="text" name="answer" maxlength="200" placeholder="Type or speak answer (max 200 chars)" required />
          <button type="button" class="btn btn-icon" title="Answer by voice" aria-label="Answer by voice" onclick="recordQuestionAnswer(this)">${MIC_ICON}</button>
          <button type="submit" class="btn btn-primary">Save</button>
        </form>
      </div>`;
  };

  const ingList = el("ingredients-list");
  ingList.innerHTML = (recipe.ingredients || []).length
    ? recipe.ingredients
        .map((ing, idx) => {
          const shownQty = formatScaledQuantity(ing.quantity, currentScale);
          const inlineQ = renderInlineQuestion(openQuestionFor("ingredient", idx));
          return `
        <li class="item-card">
          <div class="item-top">
            <div>
              <strong>${escapeHtml(ing.name)}</strong> —
              ${
                shownQty
                  ? `<span class="qty">${escapeHtml(shownQty)}</span>`
                  : `<span class="qty-missing">[not said]</span>`
              }
            </div>
            <span class="pill pill-${escapeHtml(ing.state)}">${stateLabel(ing.state)}</span>
          </div>
          <div class="quote">
            <span>Heard: &ldquo;<span class="i18n-quote" data-mode="whole" data-orig="${escapeHtml(ing.heardAs)}">${escapeHtml(ing.heardAs)}</span>&rdquo;</span>
            <span class="play-group">
              <button type="button" class="btn-play"
                      data-start="${escapeHtml(ing.start)}"
                      data-label="${escapeHtml(ing.name)}"
                      onclick="jumpAudio(this.dataset.start, this.dataset.label)">
                &#9654; ${formatTime(ing.start)}
              </button>
            </span>
          </div>
          ${renderVisualEvidence(ing.visualEvidence, ing.name)}
          ${inlineQ}
        </li>`;
        })
        .join("")
    : `<li class="muted">No ingredients extracted yet.</li>`;

  const stepsList = el("steps-list");
  const primarySteps = recipe.steps || [];
  const curatedSteps = (recipe.curatedRecipe && Array.isArray(recipe.curatedRecipe.steps))
    ? recipe.curatedRecipe.steps
    : [];

  if (primarySteps.length) {
    stepsList.innerHTML = primarySteps
      .map(
        (st, idx) => `
        <li class="item-card">
          <div class="item-top">
            <div><strong>Step ${idx + 1}.</strong> ${escapeHtml(st.text)}</div>
            <span class="pill pill-${escapeHtml(st.state)}">${stateLabel(st.state)}</span>
          </div>
          ${st.cue ? `<div class="cue-tag">Cue: ${escapeHtml(st.cue)}</div>` : ""}
          <div class="quote">
            <span>&ldquo;<span class="i18n-quote" data-mode="whole" data-orig="${escapeHtml(st.quote)}">${escapeHtml(st.quote)}</span>&rdquo;</span>
            <span class="play-group">
              <button type="button" class="btn-play"
                      data-start="${escapeHtml(st.start)}"
                      data-label="Step ${idx + 1}"
                      onclick="jumpAudio(this.dataset.start, this.dataset.label)">
                &#9654; Hear it (${formatTime(st.start)})
              </button>
            </span>
          </div>
          ${renderVisualEvidence(st.visualEvidence, `Step ${idx + 1}`)}
          ${renderInlineQuestion(openQuestionFor("step", idx))}
        </li>`
      )
      .join("");
  } else if (curatedSteps.length) {
    stepsList.innerHTML = curatedSteps
      .map(
        (st, idx) => `
        <li class="item-card">
          <div class="item-top">
            <div><strong>Step ${idx + 1}.</strong> ${escapeHtml(st.text)}</div>
          </div>
          ${st.cue ? `<div class="cue-tag">Cue: ${escapeHtml(st.cue)}</div>` : ""}
        </li>`
      )
      .join("");
  } else {
    stepsList.innerHTML = `<li class="muted">No steps extracted yet.</li>`;
  }

  renderCuratedFinalRecipe(recipe);
  applyQuestionTranslations();
}

function renderCuratedFinalRecipe(recipe) {
  const card = el("curated-final-card");
  const body = el("curated-final-body");
  if (!card || !body) return;

  const allAnswered = (recipe.questions || []).every((q) => Boolean(q.answer));
  const curated = recipe.curatedRecipe || null;
  const curatedIngs = (curated && curated.ingredients && curated.ingredients.length)
    ? curated.ingredients
    : (recipe.ingredients || []);
  const curatedSteps = (curated && curated.steps && curated.steps.length)
    ? curated.steps
    : (recipe.steps || []);
  const hasContent = curatedIngs.length > 0 || curatedSteps.length > 0;

  if (recipe.status !== "READY" || !allAnswered || !hasContent) {
    card.classList.add("hidden");
    body.innerHTML = "";
    return;
  }

  const curatedTitle = (curated && curated.title) ? curated.title : recipe.title;
  const ingHtml = curatedIngs.length
    ? `<ul class="curated-final-list curated-check-list">${curatedIngs
        .map((ing, idx) => {
          const shownQty = formatScaledQuantity(ing.quantity, currentScale);
          const checked = _checkedIngredients.has(idx);
          return `<li class="curated-check-item ${checked ? "is-checked" : ""}">
            <label class="curated-check-label">
              <input type="checkbox" ${checked ? "checked" : ""} onchange="toggleCuratedIngredient(${idx}, this.checked)" />
              <span class="curated-check-text"><strong>${escapeHtml(ing.name)}</strong>${
                shownQty ? ` — ${escapeHtml(shownQty)}` : ""
              }</span>
            </label>
          </li>`;
        })
        .join("")}</ul>`
    : `<p class="muted">No ingredients listed.</p>`;

  const stepsHtml = curatedSteps.length
    ? `<ol class="curated-final-steps">${curatedSteps
        .map(
          (st) => `<li>${escapeHtml(st.text)}${
            st.cue ? ` <span class="muted">(Cue: ${escapeHtml(st.cue)})</span>` : ""
          }</li>`
        )
        .join("")}</ol>`
    : `<p class="muted">No steps listed.</p>`;

  body.innerHTML = `
    <h4 class="curated-final-title">${escapeHtml(curatedTitle)}</h4>
    <div class="curated-final-grid">
      <div>
        <h5>Ingredients</h5>
        ${ingHtml}
      </div>
      <div>
        <h5>Method</h5>
        ${stepsHtml}
      </div>
    </div>
  `;
  card.classList.remove("hidden");
}

window.toggleCuratedIngredient = function (idx, isChecked) {
  if (isChecked) {
    _checkedIngredients.add(idx);
  } else {
    _checkedIngredients.delete(idx);
  }
  const items = document.querySelectorAll("#curated-final-body .curated-check-item");
  if (items[idx]) items[idx].classList.toggle("is-checked", isChecked);
};

window.downloadCuratedMarkdown = function () {
  const recipe = currentRecipeData;
  if (!recipe) return;
  const curated = recipe.curatedRecipe || null;
  const curatedTitle = (curated && curated.title) ? curated.title : recipe.title;
  const curatedIngs = (curated && curated.ingredients && curated.ingredients.length)
    ? curated.ingredients
    : (recipe.ingredients || []);
  const curatedSteps = (curated && curated.steps && curated.steps.length)
    ? curated.steps
    : (recipe.steps || []);
  const lines = [`# ${curatedTitle}`];
  if (recipe.ownerName || recipe.ownerUsername) {
    lines.push("", `_Created by ${recipe.ownerName || recipe.ownerUsername}_`);
  }
  if (currentScale !== 1) {
    lines.push("", `**Scale:** ${currentScale}x`);
  }
  lines.push("", "## Ingredients");
  for (const ing of curatedIngs) {
    const qty = formatScaledQuantity(ing.quantity, currentScale);
    lines.push(qty ? `- **${ing.name}** — ${qty}` : `- **${ing.name}**`);
  }
  lines.push("", "## Method");
  curatedSteps.forEach((st, i) => {
    const cuePart = st.cue ? ` _(Cue: ${st.cue})_` : "";
    lines.push(`${i + 1}. ${st.text}${cuePart}`);
  });
  const slug = String(curatedTitle || "recipe")
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-+|-+$/g, "") || "recipe";
  const blob = new Blob([lines.join("\n") + "\n"], { type: "text/markdown;charset=utf-8" });
  const link = document.createElement("a");
  link.href = URL.createObjectURL(blob);
  link.download = `${slug}.md`;
  document.body.appendChild(link);
  link.click();
  document.body.removeChild(link);
  setTimeout(() => URL.revokeObjectURL(link.href), 1000);
  showToast(`Downloaded ${slug}.md`);
};

window.copyCuratedRecipe = async function () {
  const recipe = currentRecipeData;
  if (!recipe) return;
  const curated = recipe.curatedRecipe || null;
  const curatedTitle = (curated && curated.title) ? curated.title : recipe.title;
  const curatedIngs = (curated && curated.ingredients && curated.ingredients.length)
    ? curated.ingredients
    : (recipe.ingredients || []);
  const curatedSteps = (curated && curated.steps && curated.steps.length)
    ? curated.steps
    : (recipe.steps || []);
  const lines = [curatedTitle, "", "Ingredients:"];
  for (const ing of curatedIngs) {
    const qty = formatScaledQuantity(ing.quantity, currentScale);
    lines.push(qty ? `- ${ing.name}: ${qty}` : `- ${ing.name}`);
  }
  lines.push("", "Method:");
  curatedSteps.forEach((st, i) => {
    const cuePart = st.cue ? ` (Cue: ${st.cue})` : "";
    lines.push(`${i + 1}. ${st.text}${cuePart}`);
  });
  try {
    await navigator.clipboard.writeText(lines.join("\n"));
    showToast("Curated recipe copied to clipboard.");
  } catch {
    showToast("Could not copy automatically — select the text to copy.");
  }
};

window.submitAnswer = async function (event, questionId) {
  event.preventDefault();
  const input = event.target.querySelector("input[name='answer']");
  const rawAnswer = input.value.trim();
  if (!rawAnswer || !currentRecipeId) return;

  // Translate any dictated Hindi/Telugu/Hinglish/Tenglish answer into clean English via Sarvam AI / Ollama
  input.disabled = true;
  let answer = rawAnswer;
  try {
    const translated = await translateToLang(rawAnswer, "en", true);
    if (translated) {
      answer = translated;
      input.value = translated;
    }
  } finally {
    input.disabled = false;
  }

  const res = await apiFetch(apiUrl(`/recipes/${encodeURIComponent(currentRecipeId)}/answers`), {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ questionId, answer }),
  });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    showToast(err.detail || "Could not save answer.");
    return;
  }
  const updated = await res.json();
  renderRecipe(updated);
  loadHistory();
  showToast("Recipe updated from family answer.");
};

/**
 * Extracts up to `maxFrames` JPEG keyframes from a local video file using an offscreen
 * `<video>` + `<canvas>` so AWS Mode has thumbnails and visual evidence without server ffmpeg.
 * Returns `{ hasVideo: false, frames: [] }` for audio-only files.
 */
async function extractVideoFramesAws(file, maxFrames = 6) {
  const name = String(file?.name || "").toLowerCase();
  const mime = String(file?.type || "").toLowerCase();
  if (mime.startsWith("audio/")) {
    return { hasVideo: false, frames: [] };
  }
  const maybeVideo = mime.startsWith("video/") || name.endsWith(".mp4") || name.endsWith(".webm");
  if (!maybeVideo || typeof document === "undefined") {
    return { hasVideo: false, frames: [] };
  }

  return new Promise((resolve) => {
    const video = document.createElement("video");
    video.muted = true;
    video.playsInline = true;
    video.preload = "auto";
    const objUrl = URL.createObjectURL(file);
    let settled = false;

    const finish = (res) => {
      if (settled) return;
      settled = true;
      clearTimeout(hardTimer);
      try {
        video.removeAttribute("src");
        video.load();
      } catch {}
      URL.revokeObjectURL(objUrl);
      resolve(res);
    };

    const hardTimer = setTimeout(() => finish({ hasVideo: mime.startsWith("video/"), frames: [] }), 6500);

    video.onerror = () => finish({ hasVideo: mime.startsWith("video/"), frames: [] });
    video.onloadedmetadata = async () => {
      const vw = video.videoWidth || 0;
      const vh = video.videoHeight || 0;
      const dur = video.duration;
      if (vw <= 0 || vh <= 0) {
        finish({ hasVideo: false, frames: [] });
        return;
      }
      if (!Number.isFinite(dur) || dur <= 0) {
        finish({ hasVideo: true, frames: [] });
        return;
      }

      const targetW = Math.min(640, vw);
      const targetH = Math.max(1, Math.round((vh * targetW) / vw));
      const canvas = document.createElement("canvas");
      canvas.width = targetW;
      canvas.height = targetH;
      const ctx = canvas.getContext("2d");
      if (!ctx) {
        finish({ hasVideo: true, frames: [] });
        return;
      }

      const count = dur <= 2 ? 1 : Math.min(maxFrames, Math.max(2, Math.ceil(dur / 25)));
      const timestamps = [];
      if (count === 1) {
        timestamps.push(Math.min(0.5, dur * 0.5));
      } else {
        const startT = Math.min(0.5, dur * 0.08);
        const endT = Math.max(startT, dur * 0.92);
        const step = (endT - startT) / (count - 1);
        for (let i = 0; i < count; i++) {
          timestamps.push(startT + i * step);
        }
      }

      const frames = [];
      for (const tSec of timestamps) {
        if (settled) break;
        const captured = await new Promise((resSeek) => {
          const seekTimer = setTimeout(() => resSeek(null), 1500);
          video.onseeked = () => {
            clearTimeout(seekTimer);
            try {
              ctx.drawImage(video, 0, 0, targetW, targetH);
              canvas.toBlob(
                (blob) => {
                  if (!blob || blob.size <= 200 || blob.size > 500 * 1024) {
                    resSeek(null);
                    return;
                  }
                  const ms = Math.round(tSec * 1000);
                  resSeek({ blob, filename: `frame_${ms}.jpg` });
                },
                "image/jpeg",
                0.78
              );
            } catch {
              resSeek(null);
            }
          };
          try {
            video.currentTime = tSec;
          } catch {
            clearTimeout(seekTimer);
            resSeek(null);
          }
        });
        if (captured) frames.push(captured);
      }
      finish({ hasVideo: true, frames });
    };

    video.src = objUrl;
  });
}

async function uploadFileToAws(file, language, options = {}) {
  const name = String(file?.name || "");
  const dotIdx = name.lastIndexOf(".");
  const ext = dotIdx >= 0 ? name.slice(dotIdx).toLowerCase() : "";
  if (!AWS_ALLOWED_EXTS.has(ext)) {
    const msg = `Unsupported format '${ext || "unknown"}'. Allowed: M4A, MP3, WAV, OGG, WebM, FLAC, AAC, AMR, MP4.`;
    setBanner(msg);
    showToast(msg);
    return;
  }
  if (!file.size || file.size <= 0) {
    const msg = "Selected file is empty.";
    setBanner(msg);
    showToast(msg);
    return;
  }
  if (file.size > AWS_MAX_UPLOAD_BYTES) {
    const sizeMb = (file.size / (1024 * 1024)).toFixed(1);
    const msg = `File is ${sizeMb} MB, which exceeds the ${AWS_MAX_UPLOAD_MB} MB upload limit.`;
    setBanner(msg);
    showToast(msg);
    return;
  }

  setBusy(true);
  const { isAudioOnly = false } = options;
  let hasVideo = false;
  let frames = [];
  if (!isAudioOnly && (ext === ".mp4" || ext === ".webm" || String(file.type || "").startsWith("video/"))) {
    setBanner("Inspecting video & capturing keyframes...");
    const probed = await extractVideoFramesAws(file);
    hasVideo = probed.hasVideo;
    frames = probed.frames;
  }

  setBanner("Creating secure upload link...");
  try {
    const createRes = await apiFetch(apiUrl("/recipes"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        filename: name,
        sizeBytes: file.size,
        contentType: file.type || "application/octet-stream",
        language: language || "auto",
        hasVideo,
      }),
    });
    const created = await createRes.json().catch(() => ({}));
    if (!createRes.ok) {
      const msg = created.detail || "Could not start upload.";
      setBanner(msg);
      showToast(msg);
      return;
    }

    setBanner(hasVideo ? "Uploading video & keyframes directly to S3..." : "Uploading audio directly to S3...");
    const s3Form = new FormData();
    Object.entries(created.uploadFields || {}).forEach(([k, v]) => s3Form.append(k, String(v)));
    s3Form.append("file", file);

    const s3Res = await fetch(created.uploadUrl, { method: "POST", body: s3Form });
    if (!s3Res.ok) {
      const msg = "Direct S3 upload failed. Confirm file is under 10 MB and try again.";
      setBanner(msg);
      showToast(msg);
      return;
    }

    const uploadedFrameKeys = [];
    if (frames.length && created.frameUploadUrl && created.frameUploadFields) {
      const prefix = created.frameKeyPrefix || `frames/${created.recipeId}/`;
      const uploads = await Promise.allSettled(
        frames.map(async (fr) => {
          const ff = new FormData();
          Object.entries(created.frameUploadFields).forEach(([k, v]) => ff.append(k, String(v)));
          ff.append("file", fr.blob, fr.filename);
          const upRes = await fetch(created.frameUploadUrl, { method: "POST", body: ff });
          if (!upRes.ok) throw new Error("Frame upload failed");
          return `${prefix}${fr.filename}`;
        })
      );
      for (const item of uploads) {
        if (item.status === "fulfilled" && item.value) {
          uploadedFrameKeys.push(item.value);
        }
      }
    }

    setBanner("Starting speech-to-text & extraction...");
    const procRes = await apiFetch(apiUrl(`/recipes/${encodeURIComponent(created.recipeId)}/process`), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        language: language || "auto",
        hasVideo,
        frameKeys: uploadedFrameKeys,
      }),
    });
    const procData = await procRes.json().catch(() => ({}));
    if (!procRes.ok) {
      const msg = procData.detail || "Could not start transcription.";
      setBanner(msg);
      showToast(msg);
      return;
    }

    lastListPage = "add";
    currentRecipeId = created.recipeId;
    syncRecipeQueryParam(created.recipeId);
    renderRecipe(procData);
    clearTimeout(pollTimer);
    pollTimer = setTimeout(() => fetchAndRender(currentRecipeId), 3000);
  } catch {
    setBanner("Could not reach the server. Check your connection and API URL.");
    showToast("Could not reach the server.");
  } finally {
    setBusy(false);
  }
}

async function startJob(formData, initialMsg) {
  setBusy(true);
  setBanner(initialMsg);

  try {
    const res = await apiFetch(apiUrl("/recipes", "/api/recipes"), { method: "POST", body: formData });
    const data = await res.json();
    if (!res.ok) {
      setBanner("");
      showToast(data.detail || "Request failed.");
      return;
    }
    lastListPage = "add";
    currentRecipeId = data.recipeId;
    renderRecipe(data);
    clearTimeout(pollTimer);
    pollTimer = setTimeout(() => fetchAndRender(currentRecipeId), 1500);
  } catch {
    setBanner("");
    showToast("Could not reach the server.");
  } finally {
    setBusy(false);
  }
}

el("search-input").addEventListener("input", () => {
  clearTimeout(searchDebounce);
  searchDebounce = setTimeout(loadCuratedRecipes, 180);
});

el("clear-search-btn").addEventListener("click", () => {
  el("search-input").value = "";
  loadCuratedRecipes();
});

el("voice-search-btn").addEventListener("click", (e) => {
  const btn = e.currentTarget;
  const langFilter = el("filter-language").value;
  const lang = langFilter && langFilter !== "all" ? langFilter : "auto";
  toggleVoiceRecording(
    btn,
    lang,
    async (text, result) => {
      const query = result.translated
        ? text
        : await translateToLang(text, "en", true);
      el("search-input").value = query || text;
      loadCuratedRecipes();
      showToast(`Searching for “${query || text}”`);
    },
    "translate"
  );
});

el("search-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  clearTimeout(searchDebounce);
  const input = el("search-input");
  const raw = input.value.trim();
  if (raw && !/^[\x00-\x7F]*$/.test(raw)) {
    const englishQuery = await translateToLang(raw, "en", true);
    if (englishQuery) input.value = englishQuery;
  }
  loadCuratedRecipes();
});

el("qa-language-select").addEventListener("change", (e) => {
  e.target.dataset.userChanged = "1";
  applyQuestionTranslations();
});

el("filter-user")?.addEventListener("change", loadCuratedRecipes);
el("filter-language").addEventListener("change", loadCuratedRecipes);

el("login-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  showAuthError("");
  const username = el("login-username").value.trim();
  const password = el("login-password").value;
  const btn = el("login-submit-btn");
  btn.disabled = true;
  try {
    const res = await fetch(apiUrl("/auth/login"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ username, password }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      showAuthError(data.detail || "Invalid username or password.");
      return;
    }
    saveAuthToken(data.token);
    el("login-password").value = "";
    setAuthenticatedUI(data.user);
    showToast(`Welcome back, ${data.user.displayName}!`);
  } catch {
    showAuthError("Could not reach the server.");
  } finally {
    btn.disabled = false;
  }
});

el("register-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  showAuthError("");
  const displayName = el("register-display-name").value.trim();
  const username = el("register-username").value.trim();
  const password = el("register-password").value;
  const btn = el("register-submit-btn");
  btn.disabled = true;
  try {
    const res = await fetch(apiUrl("/auth/register"), {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ displayName, username, password }),
    });
    const data = await res.json().catch(() => ({}));
    if (!res.ok) {
      showAuthError(data.detail || "Could not create account.");
      return;
    }
    saveAuthToken(data.token);
    el("register-password").value = "";
    setAuthenticatedUI(data.user);
    showToast(`Account created for ${data.user.displayName}!`);
  } catch {
    showAuthError("Could not reach the server.");
  } finally {
    btn.disabled = false;
  }
});

el("status-filters").addEventListener("click", (e) => {
  const btn = e.target.closest(".filter-chip");
  if (!btn) return;
  currentStatusFilter = btn.dataset.status || "ALL";
  document.querySelectorAll("#status-filters .filter-chip").forEach((c) => {
    c.classList.toggle("active", c === btn);
  });
  loadCuratedRecipes();
});

el("media-input").addEventListener("change", (e) => {
  el("media-name").textContent =
    e.target.files[0]?.name ||
    (IS_AWS_MODE
      ? "Supports M4A, MP3, WAV, OGG, WebM, FLAC, AAC, AMR, MP4 (max 10 MB, up to 6 min)"
      : "Supports M4A, MP3, WAV, OGG, WebM, FLAC, AMR, MP4, MOV");
});

el("json-input").addEventListener("change", (e) => {
  el("json-name").textContent =
    e.target.files[0]?.name || "Skip local Whisper by attaching a pre-generated Transcribe JSON";
});

el("upload-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const mediaFile = el("media-input").files[0];
  const jsonFile = el("json-input").files[0];
  const langVal = el("language-select").value;
  if (IS_AWS_MODE) {
    if (!mediaFile) {
      showToast("Select an audio/video clip (max 10 MB) or tap Record Audio.");
      return;
    }
    uploadFileToAws(mediaFile, langVal);
    return;
  }
  const fd = new FormData();
  if (!mediaFile && !jsonFile) {
    showToast("Select an audio/video clip or open the optional Transcribe JSON box.");
    return;
  }
  if (mediaFile) fd.append("media", mediaFile);
  if (jsonFile) fd.append("transcript", jsonFile);
  fd.append("language", langVal);
  startJob(fd, "Uploading and starting pipeline...");
});

document.addEventListener("keydown", (e) => {
  const modal = el("cooking-modal");
  if (!modal || modal.classList.contains("hidden")) return;
  if (e.key === "Escape") {
    window.closeCookingMode();
  } else if (e.key === "ArrowLeft") {
    window.stepCookingMode(-1);
  } else if (e.key === "ArrowRight") {
    window.stepCookingMode(1);
  }
});

configureUiForMode();
checkHealth();
checkAuth();
