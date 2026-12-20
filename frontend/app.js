const API_BASE = String(window.ANDAAZ_API_BASE || "").trim().replace(/\/+$/, "");
const IS_AWS_MODE = Boolean(API_BASE);
const AWS_MAX_UPLOAD_MB = 10;
const AWS_MAX_UPLOAD_BYTES = AWS_MAX_UPLOAD_MB * 1024 * 1024;
const AWS_ALLOWED_EXTS = new Set([".m4a", ".mp3", ".wav", ".ogg", ".webm", ".flac", ".aac", ".amr", ".mp4"]);
const AWS_STORAGE_KEY = "andaaz_aws_recipes";

function resolveAssetUrl(url) {
  if (!url) return "";
  if (/^https?:\/\//i.test(url)) return url;
  return `${API_BASE}${url}`;
}

function getAwsRecipeIds() {
  try {
    const raw = window.localStorage.getItem(AWS_STORAGE_KEY);
    const parsed = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? parsed.filter((id) => typeof id === "string" && id.length > 0) : [];
  } catch {
    return [];
  }
}

function saveAwsRecipeId(recipeId) {
  if (!IS_AWS_MODE || !recipeId) return;
  try {
    const existing = getAwsRecipeIds().filter((id) => id !== recipeId);
    existing.unshift(recipeId);
    window.localStorage.setItem(AWS_STORAGE_KEY, JSON.stringify(existing.slice(0, 20)));
  } catch {}
}

function removeAwsRecipeId(recipeId) {
  if (!IS_AWS_MODE || !recipeId) return;
  try {
    const next = getAwsRecipeIds().filter((id) => id !== recipeId);
    window.localStorage.setItem(AWS_STORAGE_KEY, JSON.stringify(next));
  } catch {}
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
  const ytForm = el("youtube-form");
  if (ytForm) {
    ytForm.classList.add("hidden");
    const next = ytForm.nextElementSibling;
    if (next && next.classList.contains("divider")) next.classList.add("hidden");
  }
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
let currentYoutubeUrl = null;
let currentRecipeLanguage = null;
let currentStatusFilter = "ALL";
let pollTimer = null;
let searchDebounce = null;
let activeRecorder = null;
let activeRecordBtn = null;
let activeStream = null;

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

function youtubeTimeLink(startStr) {
  if (!currentYoutubeUrl) return "";
  const sec = Math.max(0, Math.floor(parseFloat(startStr) || 0));
  const sep = currentYoutubeUrl.includes("?") ? "&" : "?";
  return `<a class="yt-jump" href="${escapeHtml(currentYoutubeUrl)}${sep}t=${sec}" target="_blank" rel="noopener">YT &#8599;</a>`;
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
  el("yt-btn").disabled = busy;
  el("submit-btn").disabled = busy;
}

function stopMedia() {
  const audioEl = el("recipe-audio");
  const videoEl = el("recipe-video");
  audioEl.pause();
  videoEl.pause();
  if (window.speechSynthesis) window.speechSynthesis.cancel();
}

const SPEECH_LANG_MAP = {
  en: "en-IN",
  hi: "hi-IN",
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
  const translateUrl = IS_AWS_MODE ? `${API_BASE}/translate` : `${API_BASE}/api/translate`;
  const res = await fetch(translateUrl, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ text, targetLang: langCode, force }),
  });
  const data = await res.json().catch(() => ({}));
  if (!res.ok || !data.text) return text;
  _translationCache.set(key, data.text);
  return data.text;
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
    res = await fetch(`${API_BASE}/transcribe`, {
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
    res = await fetch(`${API_BASE}/api/transcribe`, { method: "POST", body: fd });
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
    showToast(`Timestamp is ${formatTime(startStr)} (${rawSec}s) — no media file attached.`);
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
    const endpoint = IS_AWS_MODE ? `${API_BASE}/health` : `${API_BASE}/api/health`;
    const res = await fetch(endpoint);
    const data = await res.json();
    el("model-badge").textContent = `${data.provider} • ${data.model}`;
  } catch {
    el("model-badge").textContent = "Backend offline";
  }
}

async function loadAwsRecipeSummaries() {
  const ids = getAwsRecipeIds();
  if (!ids.length) return [];
  const results = await Promise.all(
    ids.map(async (id) => {
      try {
        const res = await fetch(`${API_BASE}/recipes/${encodeURIComponent(id)}`);
        if (res.status === 404) {
          removeAwsRecipeId(id);
          return null;
        }
        if (!res.ok) return null;
        return await res.json();
      } catch {
        return null;
      }
    })
  );
  return results.filter(Boolean).map((r) => ({
    recipeId: r.recipeId,
    title: r.title || "Untitled Recipe",
    status: r.status,
    questionCount: (r.questions || []).filter((qItem) => !qItem.answer).length,
    ingredientCount: (r.ingredients || []).length,
    stepCount: (r.steps || []).length,
    previewIngredients: (r.ingredients || []).slice(0, 4).map((i) => i.name),
    thumbnailUrl: null,
    language: r.language || null,
    languageLabel: r.languageLabel || null,
    notRecipe: Boolean(r.notRecipe),
    _raw: r,
  }));
}

async function loadCuratedRecipes() {
  const q = el("search-input").value.trim();
  const lang = el("filter-language").value;
  el("clear-search-btn").classList.toggle("hidden", !q);

  try {
    let items = [];
    if (IS_AWS_MODE) {
      const allItems = await loadAwsRecipeSummaries();
      const query = q.toLowerCase();
      items = allItems.filter((item) => {
        if (item.notRecipe || !["READY", "NEEDS_ANSWERS"].includes(item.status)) return false;
        if (lang && lang !== "all" && item.language !== lang) return false;
        if (currentStatusFilter && currentStatusFilter !== "ALL" && item.status !== currentStatusFilter) return false;
        if (query) {
          const r = item._raw || {};
          const hay = [
            item.title,
            ...(r.ingredients || []).map((i) => `${i.name} ${i.heardAs}`),
            ...(r.steps || []).map((s) => `${s.text} ${s.quote}`),
          ]
            .join(" ")
            .toLowerCase();
          if (!hay.includes(query)) return false;
        }
        return true;
      });
    } else {
      const params = new URLSearchParams({ curated_only: "true" });
      if (q) params.set("q", q);
      if (lang && lang !== "all") params.set("language", lang);
      if (currentStatusFilter && currentStatusFilter !== "ALL") {
        params.set("status", currentStatusFilter);
      }
      const res = await fetch(`${API_BASE}/api/recipes?${params.toString()}`);
      items = await res.json();
    }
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
          ? `<img src="${escapeHtml(r.thumbnailUrl)}" alt="${escapeHtml(r.title)}" loading="lazy" />`
          : `<span class="cover-fallback">${escapeHtml(initialsFor(r.title))}</span>`;
        const preview = r.previewIngredients && r.previewIngredients.length
          ? `Includes ${r.previewIngredients.map(escapeHtml).join(", ")}`
          : "Tap to view ingredients and cooking steps.";
        const statusText = r.status.replace(/_/g, " ");
        const langBadge = r.languageLabel
          ? `<span class="pill pill-muted">${escapeHtml(r.languageLabel)}</span>`
          : "";
        return `
          <article class="curated-card" data-id="${escapeHtml(r.recipeId)}" onclick="selectRecipe(this.dataset.id, 'discover')">
            <div class="curated-cover">
              ${cover}
              <span class="pill pill-${escapeHtml(r.status)} cover-badge">${escapeHtml(statusText)}</span>
            </div>
            <div class="curated-body">
              <h3 class="curated-title">${escapeHtml(r.title)}</h3>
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

async function loadHistory() {
  try {
    let items = [];
    if (IS_AWS_MODE) {
      items = await loadAwsRecipeSummaries();
    } else {
      const res = await fetch(`${API_BASE}/api/recipes`);
      items = await res.json();
    }
    const sec = el("history-section");
    const list = el("history-list");
    if (!items.length) {
      sec.classList.add("hidden");
      return;
    }
    sec.classList.remove("hidden");
    list.innerHTML = items
      .map(
        (r) => `
        <button class="history-chip ${r.recipeId === currentRecipeId ? "active" : ""}"
                data-id="${escapeHtml(r.recipeId)}"
                onclick="selectRecipe(this.dataset.id, 'add')">
          ${escapeHtml(r.title)}
        </button>`
      )
      .join("");
  } catch {}
}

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
  const url = IS_AWS_MODE
    ? `${API_BASE}/recipes/${encodeURIComponent(recipeId)}`
    : `${API_BASE}/api/recipes/${encodeURIComponent(recipeId)}`;
  let res;
  try {
    res = await fetch(url);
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
      blocked: [],
      errorMessage: msg,
    });
    showToast(msg);
    return;
  }
  const recipe = await res.json();
  if (recipeId !== currentRecipeId) return;
  if (IS_AWS_MODE) saveAwsRecipeId(recipeId);
  renderRecipe(recipe);

  const pollInterval = IS_AWS_MODE ? 3000 : 1500;
  if (recipe.status === "UPLOADING") {
    setBanner(IS_AWS_MODE ? "Uploading audio..." : "Downloading video/audio from YouTube...");
    pollTimer = setTimeout(() => fetchAndRender(recipeId), pollInterval);
  } else if (recipe.status === "TRANSCRIBING") {
    setBanner("Transcribing audio with Sarvam AI (EN / HI)...");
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
      showToast("Please upload a recipe video or audio clip.");
    }
    loadHistory();
  }
}

function formatScaledQuantity(qty, factor, state) {
  if (!qty) return null;
  if (state !== "HEARD" || factor === 1) return qty;
  return qty.replace(/(\d+(?:\.\d+)?)/, (numStr) => {
    const val = parseFloat(numStr) * factor;
    if (!Number.isFinite(val)) return numStr;
    return Number.isInteger(val) ? String(val) : String(Math.round(val * 100) / 100);
  });
}

window.setScale = function (factor) {
  currentScale = factor;
  document.querySelectorAll(".scale-btn").forEach((b) => {
    b.classList.toggle("active", parseFloat(b.dataset.scale) === factor);
  });
  el("scale-note")?.classList.toggle("hidden", factor === 1);
  if (currentRecipeData) renderRecipe(currentRecipeData);
};

window.deleteCurrentRecipe = async function () {
  if (!currentRecipeId) return;
  if (!window.confirm("Delete this recipe and its stored audio/frames permanently?")) return;
  const delUrl = IS_AWS_MODE
    ? `${API_BASE}/recipes/${encodeURIComponent(currentRecipeId)}`
    : `${API_BASE}/api/recipes/${encodeURIComponent(currentRecipeId)}`;
  const res = await fetch(delUrl, { method: "DELETE" });
  if (!res.ok) {
    const err = await res.json().catch(() => ({}));
    showToast(err.detail || "Could not delete recipe.");
    return;
  }
  if (IS_AWS_MODE) {
    removeAwsRecipeId(currentRecipeId);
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
    visEl.innerHTML = "";
    visEl.classList.add("hidden");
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
      uploadFileToAws(recordedFile, langVal);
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
  el("recipe-section").classList.remove("hidden");
  el("recipe-title").textContent = recipe.title;
  el("cooking-mode-btn")?.classList.toggle("hidden", !(recipe.steps && recipe.steps.length));

  currentYoutubeUrl = recipe.youtubeUrl || null;
  currentRecipeLanguage = recipe.language || null;
  if (el("qa-language-select") && currentRecipeLanguage && !el("qa-language-select").dataset.userChanged) {
    el("qa-language-select").value = currentRecipeLanguage;
  }
  const srcMeta = el("source-meta");
  if (currentYoutubeUrl) {
    const label = recipe.sourceTitle || currentYoutubeUrl;
    srcMeta.innerHTML = `Source video: <a href="${escapeHtml(currentYoutubeUrl)}" target="_blank" rel="noopener">${escapeHtml(label)} &#8599;</a>`;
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
      audioEl.pause();
      audioEl.removeAttribute("src");
      audioEl.load();
      audioEl.classList.add("hidden");
      videoEl.classList.remove("hidden");
      if (videoEl.getAttribute("src") !== targetSrc) {
        videoEl.src = targetSrc;
        el("audio-jump-label").textContent = "Tap Play on any ingredient or step to jump in the video";
      }
    } else {
      audioBar.classList.remove("is-video");
      mediaTitle.textContent = "Original Audio";
      videoEl.pause();
      videoEl.removeAttribute("src");
      videoEl.load();
      videoEl.classList.add("hidden");
      audioEl.classList.remove("hidden");
      if (audioEl.getAttribute("src") !== targetSrc) {
        audioEl.src = targetSrc;
        el("audio-jump-label").textContent = "Tap Play on any ingredient or step to jump";
      }
    }
  } else {
    audioBar.classList.add("hidden");
    audioBar.classList.remove("is-video");
    audioEl.pause();
    audioEl.removeAttribute("src");
    audioEl.load();
    videoEl.pause();
    videoEl.removeAttribute("src");
    videoEl.load();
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
    el("recipe-stats").innerHTML = recipe.languageLabel
      ? `<span class="pill pill-muted">Language: ${escapeHtml(recipe.languageLabel)}</span>`
      : "";
    return;
  }

  notRecipeBox.classList.add("hidden");

  if (recipe.status === "FAILED") {
    errBox.textContent = recipe.errorMessage || "Something went wrong while processing this clip.";
    errBox.classList.remove("hidden");
    qCard.classList.add("hidden");
    recipeCols.classList.add("hidden");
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
  if (recipe.questions && recipe.questions.length) {
    qCard.classList.remove("hidden");
    qList.innerHTML = recipe.questions
      .map((q) => {
        if (q.answer) {
          return `
            <div class="question-item">
              <div>${escapeHtml(q.text)}</div>
              <div class="answered-note">Answered: ${escapeHtml(q.answer)}</div>
            </div>`;
        }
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
              <input type="text" name="answer" maxlength="200" placeholder="Type or speak cook's answer (EN / HI, max 200 chars)" required />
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
    (recipe.questions || []).find(
      (q) => !q.answer && q.targetType === targetType && q.targetIndex === targetIndex
    );

  const renderInlineQuestion = (q) => {
    if (!q) return "";
    return `
      <div class="inline-question">
        <div class="question-row-top">
          <span class="inline-q-text">${escapeHtml(q.text)}</span>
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
          const shownQty = formatScaledQuantity(ing.quantity, currentScale, ing.state);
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
            <span>Heard: &ldquo;${escapeHtml(ing.heardAs)}&rdquo;</span>
            <span class="play-group">
              <button type="button" class="btn-play"
                      data-start="${escapeHtml(ing.start)}"
                      data-label="${escapeHtml(ing.name)}"
                      onclick="jumpAudio(this.dataset.start, this.dataset.label)">
                &#9654; ${formatTime(ing.start)}
              </button>
              ${youtubeTimeLink(ing.start)}
            </span>
          </div>
          ${inlineQ}
        </li>`;
        })
        .join("")
    : `<li class="muted">No ingredients extracted yet.</li>`;

  const stepsList = el("steps-list");
  stepsList.innerHTML = (recipe.steps || []).length
    ? recipe.steps
        .map(
          (st, idx) => `
        <li class="item-card">
          <div class="item-top">
            <div><strong>Step ${idx + 1}.</strong> ${escapeHtml(st.text)}</div>
            <span class="pill pill-${escapeHtml(st.state)}">${stateLabel(st.state)}</span>
          </div>
          ${st.cue ? `<div class="cue-tag">Cue: ${escapeHtml(st.cue)}</div>` : ""}
          <div class="quote">
            <span>&ldquo;${escapeHtml(st.quote)}&rdquo;</span>
            <span class="play-group">
              <button type="button" class="btn-play"
                      data-start="${escapeHtml(st.start)}"
                      data-label="Step ${idx + 1}"
                      onclick="jumpAudio(this.dataset.start, this.dataset.label)">
                &#9654; Hear it (${formatTime(st.start)})
              </button>
              ${youtubeTimeLink(st.start)}
            </span>
          </div>
          ${renderInlineQuestion(openQuestionFor("step", idx))}
        </li>`
        )
        .join("")
    : `<li class="muted">No steps extracted yet.</li>`;

  const blockedCard = el("blocked-card");
  const blockedList = el("blocked-list");
  if (blockedCard && blockedList) {
    const blocked = recipe.blocked || [];
    if (blocked.length) {
      blockedCard.classList.remove("hidden");
      blockedList.innerHTML = blocked
        .map(
          (b) => `
        <li class="item-card">
          <div class="item-top">
            <div><strong>${escapeHtml(b.name)}</strong></div>
            <span class="pill pill-FAILED">${escapeHtml(b.itemType)}</span>
          </div>
          ${b.quote ? `<div class="quote"><span>Quote: &ldquo;${escapeHtml(b.quote)}&rdquo;</span></div>` : ""}
          <div class="blocked-reason">Blocked: ${escapeHtml(b.reason)}</div>
        </li>`
        )
        .join("");
    } else {
      blockedCard.classList.add("hidden");
      blockedList.innerHTML = "";
    }
  }

  renderCuratedFinalRecipe(recipe);
}

function renderCuratedFinalRecipe(recipe) {
  const card = el("curated-final-card");
  const body = el("curated-final-body");
  if (!card || !body) return;

  const allAnswered = (recipe.questions || []).every((q) => Boolean(q.answer));
  const hasContent = (recipe.ingredients || []).length > 0 || (recipe.steps || []).length > 0;

  if (recipe.status !== "READY" || !allAnswered || !hasContent) {
    card.classList.add("hidden");
    body.innerHTML = "";
    return;
  }

  const ingHtml = (recipe.ingredients || []).length
    ? `<ul class="curated-final-list">${recipe.ingredients
        .map((ing) => {
          const shownQty = formatScaledQuantity(ing.quantity, currentScale, ing.state);
          return `<li><strong>${escapeHtml(ing.name)}</strong>${
            shownQty ? ` — ${escapeHtml(shownQty)}` : ""
          }</li>`;
        })
        .join("")}</ul>`
    : `<p class="muted">No ingredients listed.</p>`;

  const stepsHtml = (recipe.steps || []).length
    ? `<ol class="curated-final-steps">${recipe.steps
        .map(
          (st) => `<li>${escapeHtml(st.text)}${
            st.cue ? ` <span class="muted">(Cue: ${escapeHtml(st.cue)})</span>` : ""
          }</li>`
        )
        .join("")}</ol>`
    : `<p class="muted">No steps listed.</p>`;

  body.innerHTML = `
    <h4 class="curated-final-title">${escapeHtml(recipe.title)}</h4>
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

window.copyCuratedRecipe = async function () {
  const recipe = currentRecipeData;
  if (!recipe) return;
  const lines = [recipe.title, "", "Ingredients:"];
  for (const ing of recipe.ingredients || []) {
    const qty = formatScaledQuantity(ing.quantity, currentScale, ing.state);
    lines.push(qty ? `- ${ing.name}: ${qty}` : `- ${ing.name}`);
  }
  lines.push("", "Method:");
  (recipe.steps || []).forEach((st, i) => {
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

  const answerEndpoint = IS_AWS_MODE
    ? `${API_BASE}/recipes/${encodeURIComponent(currentRecipeId)}/answers`
    : `${API_BASE}/api/recipes/${encodeURIComponent(currentRecipeId)}/answers`;
  const res = await fetch(answerEndpoint, {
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

async function uploadFileToAws(file, language) {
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
  setBanner("Creating secure upload link...");
  try {
    const createRes = await fetch(`${API_BASE}/recipes`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        filename: name,
        sizeBytes: file.size,
        contentType: file.type || "application/octet-stream",
        language: language || "auto",
      }),
    });
    const created = await createRes.json().catch(() => ({}));
    if (!createRes.ok) {
      const msg = created.detail || "Could not start upload.";
      setBanner(msg);
      showToast(msg);
      return;
    }

    setBanner("Uploading audio directly to S3...");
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

    setBanner("Starting speech-to-text & extraction...");
    const procRes = await fetch(`${API_BASE}/recipes/${encodeURIComponent(created.recipeId)}/process`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ language: language || "auto" }),
    });
    const procData = await procRes.json().catch(() => ({}));
    if (!procRes.ok) {
      const msg = procData.detail || "Could not start transcription.";
      setBanner(msg);
      showToast(msg);
      return;
    }

    saveAwsRecipeId(created.recipeId);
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
    const res = await fetch(`${API_BASE}/api/recipes`, { method: "POST", body: formData });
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
});

el("filter-language").addEventListener("change", loadCuratedRecipes);

el("status-filters").addEventListener("click", (e) => {
  const btn = e.target.closest(".filter-chip");
  if (!btn) return;
  currentStatusFilter = btn.dataset.status || "ALL";
  document.querySelectorAll("#status-filters .filter-chip").forEach((c) => {
    c.classList.toggle("active", c === btn);
  });
  loadCuratedRecipes();
});

el("youtube-form").addEventListener("submit", (e) => {
  e.preventDefault();
  if (IS_AWS_MODE) {
    showToast("YouTube download is only available in local mode. Upload an audio file below.");
    return;
  }
  const url = el("youtube-input").value.trim();
  if (!url) return;
  const fd = new FormData();
  fd.append("youtube_url", url);
  fd.append("language", el("language-select").value);
  startJob(fd, "Downloading video/audio from YouTube...");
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
    showToast("Select an audio/video clip, open the optional Transcribe JSON box, or paste a YouTube link above.");
    return;
  }
  if (mediaFile) fd.append("media", mediaFile);
  if (jsonFile) fd.append("transcript", jsonFile);
  fd.append("language", langVal);
  startJob(fd, "Uploading and starting pipeline...");
});

configureUiForMode();
checkHealth();
const initialRecipeParam = new URLSearchParams(window.location.search).get("recipe");
if (initialRecipeParam) {
  selectRecipe(initialRecipeParam.trim(), "discover");
} else if (IS_AWS_MODE && getAwsRecipeIds().length === 0) {
  switchPage("add");
} else {
  loadCuratedRecipes();
}
