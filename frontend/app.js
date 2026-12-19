const API_BASE = "";

let currentRecipeId = null;
let currentHasAudio = false;
let currentMediaType = null;
let currentYoutubeUrl = null;
let pollTimer = null;

const el = (id) => document.getElementById(id);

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
  el("demo-btn").disabled = busy;
}

function jumpAudio(startStr, label) {
  const sec = parseFloat(startStr) || 0;
  if (!currentHasAudio) {
    showToast(`Timestamp is ${formatTime(startStr)} (${sec}s) — no media file attached.`);
    return;
  }
  const player = currentMediaType === "video" ? el("recipe-video") : el("recipe-audio");
  el("audio-jump-label").textContent = `Playing from ${formatTime(startStr)} — ${label}`;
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

async function checkHealth() {
  try {
    const res = await fetch(`${API_BASE}/api/health`);
    const data = await res.json();
    el("model-badge").textContent = `${data.provider} • ${data.model}`;
  } catch {
    el("model-badge").textContent = "Backend offline";
  }
}

async function loadHistory() {
  try {
    const res = await fetch(`${API_BASE}/api/recipes`);
    const items = await res.json();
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
                onclick="selectRecipe(this.dataset.id)">
          ${escapeHtml(r.title)}
        </button>`
      )
      .join("");
  } catch {}
}

window.selectRecipe = async function (recipeId) {
  clearTimeout(pollTimer);
  currentRecipeId = recipeId;
  await fetchAndRender(recipeId);
  loadHistory();
};

async function fetchAndRender(recipeId) {
  clearTimeout(pollTimer);
  const res = await fetch(`${API_BASE}/api/recipes/${recipeId}`);
  if (!res.ok) return;
  const recipe = await res.json();
  if (recipeId !== currentRecipeId) return;
  renderRecipe(recipe);

  if (recipe.status === "UPLOADING") {
    setBanner("Downloading audio from YouTube...");
    pollTimer = setTimeout(() => fetchAndRender(recipeId), 1500);
  } else if (recipe.status === "TRANSCRIBING") {
    setBanner("Transcribing audio locally with Whisper (EN / HI / TE)...");
    pollTimer = setTimeout(() => fetchAndRender(recipeId), 1500);
  } else if (recipe.status === "EXTRACTING") {
    setBanner("Extracting & verifying recipe with Ollama...");
    pollTimer = setTimeout(() => fetchAndRender(recipeId), 1500);
  } else {
    setBanner("");
    if (recipe.notRecipe) {
      showToast("Please upload a recipe video or audio clip.");
    }
    loadHistory();
  }
}

function renderRecipe(recipe) {
  el("recipe-section").classList.remove("hidden");
  el("recipe-title").textContent = recipe.title;

  currentYoutubeUrl = recipe.youtubeUrl || null;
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
    const targetSrc = `${API_BASE}${recipe.audioUrl}`;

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
            <div><strong>${escapeHtml(q.text)}</strong></div>
            <form class="question-form" data-qid="${escapeHtml(q.id)}" onsubmit="submitAnswer(event, this.dataset.qid)">
              <input type="text" name="answer" placeholder="Type cook's answer (e.g. 2 tbsp)" required />
              <button type="submit" class="btn btn-primary">Save</button>
            </form>
          </div>`;
      })
      .join("");
  } else {
    qCard.classList.add("hidden");
  }

  const ingList = el("ingredients-list");
  ingList.innerHTML = (recipe.ingredients || []).length
    ? recipe.ingredients
        .map(
          (ing) => `
        <li class="item-card">
          <div class="item-top">
            <div>
              <strong>${escapeHtml(ing.name)}</strong> —
              ${
                ing.quantity
                  ? `<span class="qty">${escapeHtml(ing.quantity)}</span>`
                  : `<span class="qty-missing">amount not specified</span>`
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
                      onclick="handlePlay(this.dataset.start, this.dataset.label)">
                &#9654; ${formatTime(ing.start)}
              </button>
              ${youtubeTimeLink(ing.start)}
            </span>
          </div>
        </li>`
        )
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
                      onclick="handlePlay(this.dataset.start, this.dataset.label)">
                &#9654; Hear it (${formatTime(st.start)})
              </button>
              ${youtubeTimeLink(st.start)}
            </span>
          </div>
        </li>`
        )
        .join("")
    : `<li class="muted">No steps extracted yet.</li>`;
}

window.handlePlay = (startStr, label) => jumpAudio(startStr, label);

window.submitAnswer = async function (event, questionId) {
  event.preventDefault();
  const input = event.target.querySelector("input[name='answer']");
  const answer = input.value.trim();
  if (!answer || !currentRecipeId) return;

  const res = await fetch(`${API_BASE}/api/recipes/${currentRecipeId}/answers`, {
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
    currentRecipeId = data.recipeId;
    renderRecipe(data);
    clearTimeout(pollTimer);
    pollTimer = setTimeout(() => fetchAndRender(currentRecipeId), 1500);
  } catch {
    setBanner("");
    showToast("Could not reach local FastAPI server.");
  } finally {
    setBusy(false);
  }
}

el("youtube-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const url = el("youtube-input").value.trim();
  if (!url) return;
  const fd = new FormData();
  fd.append("youtube_url", url);
  fd.append("language", el("language-select").value);
  startJob(fd, "Downloading audio from YouTube...");
});

el("media-input").addEventListener("change", (e) => {
  el("media-name").textContent =
    e.target.files[0]?.name || "Supports MP4, MOV, WebM, MKV, M4A, MP3, WAV";
});
el("json-input").addEventListener("change", (e) => {
  el("json-name").textContent =
    e.target.files[0]?.name || "Skip local Whisper by attaching a pre-generated Transcribe JSON";
});

el("upload-form").addEventListener("submit", (e) => {
  e.preventDefault();
  const fd = new FormData();
  const mediaFile = el("media-input").files[0];
  const jsonFile = el("json-input").files[0];
  if (!mediaFile && !jsonFile) {
    showToast("Select an audio/video clip, open the optional Transcribe JSON box, or paste a YouTube link above.");
    return;
  }
  if (mediaFile) fd.append("media", mediaFile);
  if (jsonFile) fd.append("transcript", jsonFile);
  fd.append("language", el("language-select").value);
  startJob(fd, "Uploading and starting pipeline...");
});

el("demo-btn").addEventListener("click", () => {
  const fd = new FormData();
  fd.append("use_demo", "true");
  startJob(fd, "Running demo recipe with Ollama...");
});

checkHealth();
loadHistory();