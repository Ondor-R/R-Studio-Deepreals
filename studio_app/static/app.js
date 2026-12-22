const state = {
  mode: "image", // image | video
  faceSourceMode: "photos", // photos | dfm
  forgeMode: "a", // a | c1 | a_c1
  session: null,
  characters: [],
  anglePacks: [],
  checkpoints: [],
  pretrainedModels: [],
  settings: null,
  selectedTargetImages: new Set(),
  detectedFaces: [],
  pollTimer: null,
};

const $ = (sel) => document.querySelector(sel);
const $$ = (sel) => Array.from(document.querySelectorAll(sel));

async function api(url, opts = {}) {
  const res = await fetch(url, opts);
  const data = await res.json().catch(() => ({}));
  if (!res.ok) throw new Error(data.detail || `HTTP ${res.status}`);
  return data;
}

/* ==================== INIT & NAVIGATION ==================== */
function switchTab(tabName) {
  $$("#main-tabs .tab-btn").forEach((b) => b.classList.toggle("active", b.dataset.tab === tabName));
  $$(".tab-panel").forEach((p) => p.classList.toggle("active", p.id === `tab-${tabName}`));
  if (tabName === "outputs") loadOutputs();
  if (tabName === "settings") loadSettings(false);
}

function openGuideSection(targetId) {
  switchTab("guide");
  if (!targetId) return;
  const el = document.getElementById(targetId);
  if (!el) return;
  setTimeout(() => {
    el.scrollIntoView({ behavior: "smooth", block: "center" });
    el.classList.remove("dict-flash");
    void el.offsetWidth;
    el.classList.add("dict-flash");
    setTimeout(() => el.classList.remove("dict-flash"), 1800);
  }, 40);
}

function initLandingIntro() {
  if ("scrollRestoration" in history) {
    history.scrollRestoration = "manual";
  }
  window.scrollTo(0, 0);

  if (!document.body.classList.contains("is-landing")) return;

  let exited = false;
  let absorbUntil = 0;

  const absorbMomentum = (e) => {
    if (Date.now() < absorbUntil) {
      e.preventDefault();
      window.scrollTo(0, 0);
    } else {
      window.removeEventListener("wheel", absorbMomentum, { passive: false });
      window.removeEventListener("touchmove", absorbMomentum, { passive: false });
    }
  };

  const exitLanding = (e) => {
    if (exited) return;
    if (e && e.type === "keydown") {
      if (!["Space", "ArrowDown", "PageDown", "Enter"].includes(e.code)) return;
      e.preventDefault();
    }
    if (e && (e.type === "wheel" || e.type === "touchmove")) {
      e.preventDefault();
      absorbUntil = Date.now() + 450;
      window.addEventListener("wheel", absorbMomentum, { passive: false });
      window.addEventListener("touchmove", absorbMomentum, { passive: false });
    }
    exited = true;
    document.body.classList.remove("is-landing");
    window.scrollTo(0, 0);

    window.removeEventListener("wheel", exitLanding, { passive: false });
    window.removeEventListener("touchmove", exitLanding, { passive: false });
    window.removeEventListener("keydown", exitLanding);
    document.removeEventListener("click", exitLanding, true);
  };

  window.addEventListener("wheel", exitLanding, { passive: false });
  window.addEventListener("touchmove", exitLanding, { passive: false });
  window.addEventListener("keydown", exitLanding);
  document.addEventListener("click", exitLanding, true);
}

function initTopbarScrollShadow() {
  const topbar = $(".topbar");
  if (!topbar) return;
  const update = () => {
    topbar.classList.toggle("is-scrolled", window.scrollY > 0);
  };
  update();
  window.addEventListener("scroll", update, { passive: true });
}

function initTabs() {
  initLandingIntro();
  initTopbarScrollShadow();
  $$("#main-tabs .tab-btn").forEach((btn) => {
    btn.addEventListener("click", () => switchTab(btn.dataset.tab));
  });

  $$("[data-guide]").forEach((btn) => {
    btn.addEventListener("click", (e) => {
      e.preventDefault();
      e.stopPropagation();
      openGuideSection(btn.dataset.guide);
    });
  });

  $$("[data-jump]").forEach((btn) => {
    btn.addEventListener("click", () => openGuideSection(btn.dataset.jump));
  });

  $$("#output-mode-switch .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      $$("#output-mode-switch .seg-btn").forEach((b) => b.classList.remove("active"));
      btn.classList.add("active");
      state.mode = btn.dataset.mode;
      $("#mode-image-panel").classList.toggle("hidden", state.mode !== "image");
      $("#mode-video-panel").classList.toggle("hidden", state.mode !== "video");
      $("#wrap-stabilize").classList.toggle("hidden", state.mode !== "video");
      $("#wrap-stab-str").classList.toggle("hidden", state.mode !== "video");
      const titleBtn = $("#title-output-target");
      if (titleBtn) titleBtn.dataset.guide = state.mode === "image" ? "dict-image-studio" : "dict-video-subjects";
    });
  });

  $$("#face-source-mode .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setFaceSourceMode(btn.dataset.srcmode));
  });

  $$("#forge-mode-switch .seg-btn").forEach((btn) => {
    btn.addEventListener("click", () => setForgeMode(btn.dataset.forgemode));
  });
}

function setForgeMode(mode) {
  state.forgeMode = mode;
  $$("#forge-mode-switch .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.forgemode === mode));
  $("#forge-panel-a").classList.toggle("hidden", mode === "c1");
  $("#forge-panel-c1").classList.toggle("hidden", mode === "a");
  $("#forge-a-actions")?.classList.toggle("hidden", mode !== "a");
  $("#forge-c1-source-wrap")?.classList.toggle("hidden", mode === "a_c1");
  const c1Btn = $("#btn-run-forge-c1");
  if (c1Btn) c1Btn.textContent = mode === "a_c1" ? "Generate Angles & Train (.dfm)" : "Train Character (.dfm)";
}

function trainFromAnglePack(relPath, packName) {
  switchTab("studio");
  setForgeMode("c1");
  refreshPrimaryBatchOptions();
  if ($("#forge-c1-source")) $("#forge-c1-source").value = relPath;
  if ($("#inp-forge-char-name") && packName) $("#inp-forge-char-name").value = packName;
  $("#studio-band-forge")?.scrollIntoView({ behavior: "smooth", block: "start" });
}

function setFaceSourceMode(mode) {
  state.faceSourceMode = mode === "dfm" ? "dfm" : "photos";
  $$("#face-source-mode .seg-btn").forEach((b) => b.classList.toggle("active", b.dataset.srcmode === state.faceSourceMode));
  $("#source-mode-photos").classList.toggle("hidden", state.faceSourceMode !== "photos");
  $("#source-mode-dfm").classList.toggle("hidden", state.faceSourceMode !== "dfm");
}

function useCharacterInStudio(relPath) {
  switchTab("studio");
  setFaceSourceMode("dfm");
  if ($("#dfm-character-select")) $("#dfm-character-select").value = relPath;
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function useAnglePackInStudio(relPath) {
  switchTab("studio");
  setFaceSourceMode("photos");
  refreshPrimaryBatchOptions();
  if ($("#primary-batch")) {
    $("#primary-batch").value = relPath;
    renderSourceThumbs();
  }
  window.scrollTo({ top: 0, behavior: "smooth" });
}

function bindSliders() {
  const pairs = [
    ["#dfm-morph", "#lbl-dfm-morph", (v) => v],
    ["#forge-a-yaw", "#lbl-forge-yaw", (v) => v],
    ["#forge-a-pitch", "#lbl-forge-pitch", (v) => v],
    ["#forge-a-minid", "#lbl-forge-minid", (v) => Number(v).toFixed(2)],
    ["#img-size", "#lbl-img-size", (v) => v],
    ["#vid-ref-dist", "#lbl-ref-dist", (v) => Number(v).toFixed(2)],
    ["#fx-acc-scale", "#lbl-acc-scale", (v) => Number(v).toFixed(2)],
    ["#fx-acc-x", "#lbl-acc-x", (v) => Number(v).toFixed(2)],
    ["#fx-acc-y", "#lbl-acc-y", (v) => Number(v).toFixed(2)],
    ["#enhancer-blend", "#lbl-enh-blend", (v) => v],
    ["#stab-strength", "#lbl-stab-str", (v) => Number(v).toFixed(2)],
    ["#set-def-blend", "#lbl-set-blend", (v) => v],
    ["#set-def-size", "#lbl-set-size", (v) => v],
    ["#set-def-stab", "#lbl-set-stab", (v) => Number(v).toFixed(2)],
    ["#set-def-expr-factor", "#lbl-set-expr-factor", (v) => v],
    ["#set-def-fx-smooth", "#lbl-set-fx-smooth", (v) => Number(v).toFixed(2)],
    ["#set-def-dfm-morph", "#lbl-set-dfm-morph", (v) => v],
  ];
  pairs.forEach(([inp, lbl, fmt]) => {
    const el = $(inp);
    if (el) el.addEventListener("input", () => { if ($(lbl)) $(lbl).textContent = fmt(el.value); });
  });
}

function setupDropzone(zoneSel, inputSel, onFiles) {
  const zone = $(zoneSel);
  const input = $(inputSel);
  if (!zone || !input) return;

  async function handlePicked(fileList) {
    const arr = Array.from(fileList || []);
    if (!arr.length) return;
    const span = zone.querySelector("span");
    const origText = span ? span.textContent : "";
    if (span) span.textContent = `Uploading ${arr.length} file(s)...`;
    zone.classList.add("uploading");
    try {
      await onFiles(arr);
    } catch (err) {
      alert("Upload failed: " + (err?.message || err));
    } finally {
      zone.classList.remove("uploading");
      if (span) span.textContent = origText;
    }
  }

  zone.addEventListener("click", (e) => {
    if (e.target === input) return;
    input.click();
  });
  input.addEventListener("change", () => {
    const arr = Array.from(input.files || []);
    input.value = "";
    if (arr.length) handlePicked(arr);
  });
  ["dragenter", "dragover"].forEach((ev) => {
    zone.addEventListener(ev, (e) => {
      e.preventDefault();
      e.stopPropagation();
      zone.classList.add("dragover");
    });
  });
  ["dragleave", "drop"].forEach((ev) => {
    zone.addEventListener(ev, (e) => {
      e.preventDefault();
      e.stopPropagation();
      zone.classList.remove("dragover");
    });
  });
  zone.addEventListener("drop", (e) => {
    if (e.dataTransfer?.files?.length) handlePicked(e.dataTransfer.files);
  });
}

async function uploadToSession(slot, batchName, files) {
  const fd = new FormData();
  fd.append("slot", slot);
  fd.append("batch_name", batchName || "");
  for (const f of files) fd.append("files", f);
  const res = await api("/api/session/upload", { method: "POST", body: fd });
  await loadSession();
  return res;
}

/* ==================== LOAD STATUS & TEMPORARY SESSION ==================== */
async function loadStatus() {
  try {
    const s = await api("/api/status");
    const pills = Object.values(s.tools).map(
      (t) => `<span class="pill ${t.ready ? "ok" : "err"}"><span class="status-dot"></span><span class="status-text">${t.name}</span></span>`
    );
    $("#status-pills").innerHTML = pills.join("");
  } catch (e) {
    $("#status-pills").innerHTML = `<span class="pill err"><span class="status-dot"></span><span class="status-text">Offline Error</span></span>`;
  }
}

function fillSelect(sel, items, emptyLabel = null, valueKey = "rel_path", textFn = (x) => x.name) {
  const el = $(sel);
  const prev = el.value;
  el.innerHTML = "";
  if (emptyLabel !== null) {
    const opt = document.createElement("option");
    opt.value = "";
    opt.textContent = emptyLabel;
    el.appendChild(opt);
  }
  for (const item of items) {
    const opt = document.createElement("option");
    opt.value = typeof item === "string" ? item : item[valueKey];
    opt.textContent = typeof item === "string" ? item : textFn(item);
    el.appendChild(opt);
  }
  if (prev && Array.from(el.options).some((o) => o.value === prev)) el.value = prev;
}

function refreshPrimaryBatchOptions() {
  const batches = state.session?.face_batches || [];
  const packs = state.anglePacks || [];
  const combined = [
    ...batches.map((b) => ({ rel_path: b.rel_path, label: `${b.label} (${b.count})` })),
    ...packs.map((p) => ({ rel_path: p.rel_path, label: `[3D Angle Pack] ${p.name} (${p.count})` })),
  ];
  if (combined.length) {
    fillSelect("#primary-batch", combined, null, "rel_path", (x) => x.label);
  } else {
    fillSelect("#primary-batch", [], "(Empty — drop face photos →)");
  }
  const forgeVids = state.session?.forge_videos || [];
  if ($("#forge-a-source")) {
    if (batches.length) {
      fillSelect(
        "#forge-a-source",
        [...batches.map((b) => ({ rel_path: b.rel_path, label: `${b.label} (${b.count} photo(s))` })), { rel_path: "__none__", label: "(None — Training Video(s) only)" }],
        null,
        "rel_path",
        (b) => b.label
      );
    } else if (forgeVids.length) {
      fillSelect("#forge-a-source", [], "(Using Training Video(s) only)");
    } else {
      fillSelect("#forge-a-source", [], "(Upload Face Source photos or Training Videos)");
    }
  }
  if ($("#forge-c1-source")) {
    const c1Sources = [
      ...packs.map((p) => ({ rel_path: p.rel_path, label: `[3D Angle Pack] ${p.name} (${p.count})` })),
      ...batches.map((b) => ({ rel_path: b.rel_path, label: `[Session Photos] ${b.label} (${b.count})` })),
    ];
    if (c1Sources.length) {
      fillSelect(
        "#forge-c1-source",
        [...c1Sources, { rel_path: "__none__", label: "(None — Training Video(s) only)" }],
        null,
        "rel_path",
        (x) => x.label
      );
    } else if (forgeVids.length) {
      fillSelect("#forge-c1-source", [], "(Using Training Video(s) only)");
    } else {
      fillSelect("#forge-c1-source", [], "(Upload photos, 3D Angle Pack, or Training Video(s))");
    }
  }
}

async function loadSession() {
  const ses = await api("/api/session");
  state.session = ses;

  refreshPrimaryBatchOptions();
  renderSourceThumbs();

  if (ses.target_videos.length) {
    fillSelect("#target-video-select", ses.target_videos, null, "rel_path", (v) => `${v.name} (${v.size_mb} MB)`);
    $("#btn-del-video").classList.remove("hidden");
  } else {
    fillSelect("#target-video-select", [], "(Empty — drop a video on the left)");
    $("#btn-del-video").classList.add("hidden");
  }

  fillSelect("#fx-acc-type", ses.accessory_types, null, "id", (t) => t.label);

  const validTargets = new Set(ses.target_images.map((i) => i.rel_path));
  for (const p of Array.from(state.selectedTargetImages)) {
    if (!validTargets.has(p)) state.selectedTargetImages.delete(p);
  }
  renderTargetImagePicker(ses.target_images);

  renderSingleSlot("clothes", ses.clothes);
  renderSingleSlot("poses", ses.pose);
  renderSingleSlot("extra_ref", ses.extra_ref);
  renderSingleSlot("accessories", ses.accessory);
  renderHairRefThumbs(ses.hair_refs || []);
  renderForgeVideos(ses.forge_videos || []);
}

function renderForgeVideos(videos) {
  const box = $("#forge-videos-list");
  if (!box) return;
  if (!videos.length) {
    box.innerHTML = `<span class="muted small">No training videos uploaded — using photo batch / angle pack only.</span>`;
    return;
  }
  box.innerHTML = videos.map((v) => `
    <span class="forge-vid-pill" title="${v.name}">
      <span>${v.name} <span class="muted">(${v.size_mb} MB)</span></span>
      <button type="button" class="vid-del-btn" data-path="${v.rel_path}" title="Remove video">✕</button>
    </span>
  `).join("");
  $$("#forge-videos-list .vid-del-btn").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await api(`/api/file?path=${encodeURIComponent(btn.dataset.path)}`, { method: "DELETE" });
      await loadSession();
    });
  });
}

async function loadCharacters() {
  try {
    const data = await api("/api/characters");
    state.characters = data.characters || [];
    state.anglePacks = data.angle_packs || [];
    state.checkpoints = data.checkpoints || [];
    state.pretrainedModels = data.pretrained_models || [];
    if ($("#lbl-generic-dst-count")) {
      $("#lbl-generic-dst-count").textContent = String(data.generic_dst_count || 0);
    }
    if ($("#forge-c1-pretrained")) {
      fillSelect(
        "#forge-c1-pretrained",
        state.pretrainedModels,
        "None — Train from Scratch",
        "name",
        (m) => m.label
      );
      syncPretrainedSelectionUI();
    }

    if (state.characters.length) {
      fillSelect("#dfm-character-select", state.characters, null, "rel_path", (c) => `${c.stem}.dfm (${c.size_mb} MB)`);
    } else {
      fillSelect("#dfm-character-select", [], "(No saved .dfm characters — import or train in Character Forge)");
    }
    refreshPrimaryBatchOptions();
    renderForgeVault();
    if (state.detectedFaces.length) renderDetectedSubjects();
  } catch (e) {
    console.error("Failed to load characters:", e);
  }
}

function syncPretrainedSelectionUI() {
  const sel = $("#forge-c1-pretrained");
  const infoEl = $("#forge-c1-pretrained-info");
  const resEl = $("#forge-c1-res");
  if (!sel || !infoEl || !resEl) return;
  const chosen = (state.pretrainedModels || []).find((m) => m.name === sel.value);
  if (!chosen) {
    resEl.disabled = false;
    infoEl.innerHTML = `Training from scratch (LR 1.5e-4). Select a pretrained base above for faster convergence and sharper results.`;
    return;
  }
  resEl.value = String(chosen.resolution);
  resEl.disabled = true;
  const itersM = (chosen.iterations / 1_000_000).toFixed(1);
  const tip = chosen.arch_type === "dfl_amp"
    ? "Best for reusable characters across many videos (morph slider supported · auto batch ≤ 6)."
    : "Best for maximum 1-to-1 detail and a lighter, faster .dfm file.";
  infoEl.innerHTML = `<strong>${chosen.arch_label}</strong> · ${chosen.resolution}px ${chosen.face_type} · ${itersM}M pretrained iters (${chosen.weight_mb} MB) · Auto LR 5e-5. ${tip}`;
}

async function importDfmFile(file, customName = "") {
  if (!file) return;
  const fd = new FormData();
  fd.append("file", file);
  fd.append("name", customName || "");
  try {
    const res = await api("/api/characters/import-dfm", { method: "POST", body: fd });
    await loadCharacters();
    if (res.imported?.rel_path) {
      $("#dfm-character-select").value = res.imported.rel_path;
      setFaceSourceMode("dfm");
    }
    if ($("#inp-forge-char-name")) $("#inp-forge-char-name").value = "";
  } catch (e) {
    alert("Failed to import .dfm: " + e.message);
  }
}

function renderForgeVault() {
  const box = $("#forge-vault-list");
  if (!box) return;
  const chars = state.characters || [];
  const packs = state.anglePacks || [];
  const ckpts = state.checkpoints || [];
  if (!chars.length && !packs.length && !ckpts.length) {
    box.innerHTML = `<div class="muted small">No saved .dfm characters, 3D angle packs, or training checkpoints yet.</div>`;
    return;
  }

  const charHtml = chars.map((c) => `
    <div class="vault-chip">
      <div class="vault-chip-head">
        <span class="vault-chip-name" title="${c.name}">${c.stem}</span>
        <span class="phase-pill">.DFM</span>
      </div>
      <div class="muted small">${c.size_mb} MB · ${c.meta?.resolution ? `${c.meta.resolution}px · ${c.meta.iterations || 0} iters` : "outputs/characters"}</div>
      <div class="inline-controls">
        <button type="button" class="btn btn-sm btn-accent btn-use-dfm" data-path="${c.rel_path}">Use in Studio</button>
        <button type="button" class="btn btn-sm btn-danger btn-del-dfm" data-path="${c.rel_path}">Delete</button>
      </div>
    </div>
  `).join("");

  const packHtml = packs.map((p) => `
    <div class="vault-chip">
      <div class="vault-chip-head">
        <span class="vault-chip-name" title="${p.name}">${p.name}</span>
        <span class="phase-pill">ANGLE PACK</span>
      </div>
      <div class="muted small">${p.count} aligned photo(s) · outputs/angle_packs</div>
      <div class="inline-controls">
        <button type="button" class="btn btn-sm btn-accent btn-use-pack" data-path="${p.rel_path}">Use in Studio</button>
        <button type="button" class="btn btn-sm btn-secondary btn-train-pack" data-path="${p.rel_path}" data-name="${p.name}">Train .dfm</button>
        <button type="button" class="btn btn-sm btn-danger btn-del-pack" data-path="${p.rel_path}">Delete</button>
      </div>
    </div>
  `).join("");

  const ckptHtml = ckpts.map((k) => `
    <div class="vault-chip">
      <div class="vault-chip-head">
        <span class="vault-chip-name" title="${k.name}">${k.name}</span>
        <span class="phase-pill">CHECKPOINT</span>
      </div>
      <div class="muted small">Iter ${k.iteration.toLocaleString()} · ${k.resolution}px · ${k.size_mb} MB</div>
      <div class="inline-controls">
        <button type="button" class="btn btn-sm btn-accent btn-export-ckpt" data-path="${k.rel_path}">Export .dfm</button>
        <button type="button" class="btn btn-sm btn-secondary btn-resume-ckpt" data-name="${k.name}" data-res="${k.resolution}">Resume</button>
        <button type="button" class="btn btn-sm btn-danger btn-del-ckpt" data-path="${k.rel_path}">Delete</button>
      </div>
    </div>
  `).join("");

  box.innerHTML = charHtml + packHtml + ckptHtml;

  $$("#forge-vault-list .btn-use-dfm").forEach((btn) => {
    btn.addEventListener("click", () => useCharacterInStudio(btn.dataset.path));
  });
  $$("#forge-vault-list .btn-use-pack").forEach((btn) => {
    btn.addEventListener("click", () => useAnglePackInStudio(btn.dataset.path));
  });
  $$("#forge-vault-list .btn-train-pack").forEach((btn) => {
    btn.addEventListener("click", () => trainFromAnglePack(btn.dataset.path, btn.dataset.name));
  });
  $$("#forge-vault-list .btn-del-dfm").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!confirm(`Delete character ${btn.dataset.path}?`)) return;
      await api(`/api/characters?path=${encodeURIComponent(btn.dataset.path)}`, { method: "DELETE" });
      await loadCharacters();
    });
  });
  $$("#forge-vault-list .btn-del-pack").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!confirm(`Delete angle pack ${btn.dataset.path}?`)) return;
      await api(`/api/angle-packs?path=${encodeURIComponent(btn.dataset.path)}`, { method: "DELETE" });
      await loadCharacters();
    });
  });
  $$("#forge-vault-list .btn-export-ckpt").forEach((btn) => {
    btn.addEventListener("click", async () => {
      btn.disabled = true;
      btn.textContent = "Exporting...";
      try {
        const res = await api("/api/checkpoints/export", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ checkpoint_path: btn.dataset.path }),
        });
        await loadCharacters();
        alert(`Exported ${res.exported.name} (${res.exported.size_mb} MB) to outputs/characters!`);
      } catch (e) {
        alert("Export failed: " + e.message);
      } finally {
        btn.disabled = false;
        btn.textContent = "Export .dfm";
      }
    });
  });
  $$("#forge-vault-list .btn-resume-ckpt").forEach((btn) => {
    btn.addEventListener("click", () => {
      setForgeMode("c1");
      if ($("#inp-forge-char-name")) $("#inp-forge-char-name").value = btn.dataset.name;
      if ($("#forge-c1-res")) $("#forge-c1-res").value = btn.dataset.res || "224";
      if ($("#forge-c1-resume")) $("#forge-c1-resume").checked = true;
      $("#studio-band-forge")?.scrollIntoView({ behavior: "smooth", block: "start" });
    });
  });
  $$("#forge-vault-list .btn-del-ckpt").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!confirm(`Delete checkpoint ${btn.dataset.path}?`)) return;
      await api(`/api/checkpoints?path=${encodeURIComponent(btn.dataset.path)}`, { method: "DELETE" });
      await loadCharacters();
    });
  });
}

function renderHairRefThumbs(items) {
  const strip = $("#hair-ref-thumbs");
  if (!items.length) {
    strip.innerHTML = "";
    return;
  }
  strip.innerHTML = items.map((f) => `
    <div class="thumb-item">
      <img src="${f.url}" loading="lazy" title="${f.name}" />
      <button class="thumb-del" data-path="${f.rel_path}" title="Remove hair reference">✕</button>
    </div>
  `).join("");
  $$("#hair-ref-thumbs .thumb-del").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await api(`/api/file?path=${encodeURIComponent(btn.dataset.path)}`, { method: "DELETE" });
      await loadSession();
    });
  });
}

function renderSingleSlot(slotKey, item) {
  const dz = $(`#dz-${slotKey}`);
  const prev = $(`#prev-${slotKey}`);
  if (!item) {
    dz.classList.remove("hidden");
    prev.classList.add("hidden");
    prev.innerHTML = "";
    return;
  }
  dz.classList.add("hidden");
  prev.classList.remove("hidden");
  prev.innerHTML = `
    <img src="${item.url}" alt="${item.name}" />
    <div class="slot-meta">
      <div class="slot-name" title="${item.name}">${item.name}</div>
      <div class="inline-controls">
        <button class="btn btn-sm btn-secondary slot-replace" data-slot="${slotKey}">Replace</button>
        <button class="btn btn-sm btn-danger slot-clear" data-path="${item.rel_path}">✕</button>
      </div>
    </div>
  `;
  prev.querySelector(".slot-replace").addEventListener("click", () => $(`#inp-${slotKey}`).click());
  prev.querySelector(".slot-clear").addEventListener("click", async () => {
    await api(`/api/file?path=${encodeURIComponent(item.rel_path)}`, { method: "DELETE" });
    await loadSession();
  });
}

function renderSourceThumbs() {
  const batchId = $("#primary-batch").value;
  const batch = state.session?.face_batches.find((b) => b.rel_path === batchId);
  const pack = state.anglePacks?.find((p) => p.rel_path === batchId);
  const strip = $("#source-batch-thumbs");
  if (pack) {
    strip.innerHTML = pack.thumbs.map((u) => `<div class="thumb-item"><img src="${u}" loading="lazy" /></div>`).join("") +
      `<span class="muted small" style="align-self:center;">3D Angle Pack (${pack.count} aligned images)</span>`;
    return;
  }
  if (!batch || !batch.files.length) {
    strip.innerHTML = `<span class="muted small">Empty session — drop face photo(s) above to get started.</span>`;
    return;
  }
  strip.innerHTML = batch.files.map((f) => `
    <div class="thumb-item">
      <img src="${f.url}" loading="lazy" title="${f.name}" />
      <button class="thumb-del" data-path="${f.rel_path}" title="Remove photo">✕</button>
    </div>
  `).join("");

  $$("#source-batch-thumbs .thumb-del").forEach((btn) => {
    btn.addEventListener("click", async () => {
      await api(`/api/file?path=${encodeURIComponent(btn.dataset.path)}`, { method: "DELETE" });
      await loadSession();
    });
  });
}

function renderTargetImagePicker(images) {
  const grid = $("#target-image-picker");
  if (!images.length) {
    grid.innerHTML = `<div class="muted small">Empty — drop target image(s) on the left.</div>`;
    return;
  }
  grid.innerHTML = images.map((im) => {
    const sel = state.selectedTargetImages.has(im.rel_path) ? "selected" : "";
    return `
      <div class="asset-tile ${sel}" data-path="${im.rel_path}">
        <img src="${im.url}" loading="lazy" />
        <button class="del-btn" data-del="${im.rel_path}" title="Remove">✕</button>
        <div class="tile-name" title="${im.name}">${im.name}</div>
      </div>`;
  }).join("");

  $$("#target-image-picker .asset-tile").forEach((tile) => {
    tile.addEventListener("click", (e) => {
      if (e.target.classList.contains("del-btn")) return;
      const p = tile.dataset.path;
      if (state.selectedTargetImages.has(p)) state.selectedTargetImages.delete(p);
      else state.selectedTargetImages.add(p);
      tile.classList.toggle("selected");
    });
  });

  $$("#target-image-picker .del-btn").forEach((btn) => {
    btn.addEventListener("click", async (e) => {
      e.stopPropagation();
      await api(`/api/file?path=${encodeURIComponent(btn.dataset.del)}`, { method: "DELETE" });
      state.selectedTargetImages.delete(btn.dataset.del);
      await loadSession();
    });
  });
}

/* ==================== VIDEO SUBJECT DETECTION ==================== */
async function detectSubjects() {
  const videoPath = $("#target-video-select").value;
  if (!videoPath) return alert("Upload a target video first.");
  const frameNum = parseInt($("#detect-frame-num").value || "0", 10);
  const btn = $("#btn-detect-faces");
  btn.disabled = true;
  btn.textContent = "Detecting...";
  try {
    const data = await api("/api/video/detect-faces", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ video_path: videoPath, frame_number: frameNum }),
    });
    state.detectedFaces = data.faces || [];
    if (typeof data.frame_number === "number") {
      $("#detect-frame-num").value = data.frame_number;
    }
    if (state.detectedFaces.length > 1) {
      $("#vid-single-lock").checked = false;
    }
    $("#detect-preview-wrap").classList.remove("hidden");
    $("#detect-preview-img").src = data.preview_url + "&t=" + Date.now();
    const autoTag = data.auto_found ? " · auto-found first face frame" : "";
    $("#detect-meta").textContent = `Frame ${data.frame_number} / ${data.total_frames} · ${data.width}×${data.height} @ ${data.fps} fps · ${state.detectedFaces.length} face(s)${autoTag}`;
    renderDetectedSubjects();
  } catch (e) {
    alert("Face detection failed: " + e.message);
  } finally {
    btn.disabled = false;
    btn.textContent = "Detect Subjects in Frame";
  }
}

function renderDetectedSubjects() {
  const container = $("#subjects-list");
  if (!state.detectedFaces.length) {
    container.innerHTML = `<div class="empty-hint">No faces detected in that frame. Try another frame number.</div>`;
    return;
  }
  const batches = state.session?.face_batches || [];
  const chars = state.characters || [];
  const defaultVal =
    state.faceSourceMode === "dfm" && $("#dfm-character-select")?.value
      ? `dfm:${$("#dfm-character-select").value}`
      : ($("#primary-batch").value ? `batch:${$("#primary-batch").value}` : "");

  const optParts = [];
  for (const b of batches) {
    const v = `batch:${b.rel_path}`;
    optParts.push(`<option value="${v}" ${v === defaultVal ? "selected" : ""}>[Photos] ${b.label} (${b.count})</option>`);
  }
  for (const c of chars) {
    const v = `dfm:${c.rel_path}`;
    optParts.push(`<option value="${v}" ${v === defaultVal ? "selected" : ""}>[Character .dfm] ${c.stem} (${c.size_mb} MB)</option>`);
  }
  const opts = optParts.length
    ? optParts.join("")
    : `<option value="">(Upload face photos or select a .dfm character above first)</option>`;

  container.innerHTML = state.detectedFaces.map((f, idx) => `
      <div class="subject-row" data-pos="${f.position}">
        <input type="checkbox" class="subj-enable" ${idx === 0 ? "checked" : ""} />
        <img src="${f.thumb_url}" alt="Face #${f.position}" />
        <div class="subject-info">
          <strong>Subject #${f.position}</strong>
          <div class="muted small">score ${f.score}</div>
          <select class="subj-batch">${opts}</select>
        </div>
      </div>`).join("");
}

/* ==================== RUN PIPELINE ==================== */
async function runPipeline() {
  const enhModel = $("#enhancer-model").value;
  const ses = state.session;
  const useDfm = state.faceSourceMode === "dfm";
  const payload = {
    job_type: state.mode === "image" ? "image_pipeline" : "video_pipeline",
    source_batch: useDfm ? null : ($("#primary-batch").value || null),
    dfm_model: useDfm ? ($("#dfm-character-select").value || null) : null,
    dfm_morph: parseInt($("#dfm-morph").value || "100", 10),
    swapper: $("#swapper-model").value,
    enhancer: enhModel === "none" ? "gpen_bfr_512" : enhModel,
    no_enhance: enhModel === "none",
    enhancer_blend: parseInt($("#enhancer-blend").value, 10),
    restore_expr: $("#chk-restore-expr").checked,
    expr_factor: parseInt(state.settings?.default_expr_factor ?? 80, 10),
    occluder: $("#occluder-model").value,
    accessory_path: ses?.accessory?.rel_path || null,
    accessory_type: $("#fx-acc-type").value || "eyes",
    accessory_scale: parseFloat($("#fx-acc-scale").value),
    accessory_x_offset: parseFloat($("#fx-acc-x").value),
    accessory_y_offset: parseFloat($("#fx-acc-y").value),
    accessory_occlusion: $("#fx-acc-occ").checked,
    fx_smooth: parseFloat(state.settings?.default_fx_smooth ?? 0.65),
    stabilize: $("#chk-stabilize").checked,
    stab_strength: parseFloat($("#stab-strength").value),
    stab_radius: parseInt(state.settings?.default_stab_radius ?? 2, 10),
    output_name: $("#output-name").value,
  };

  if (state.mode === "image") {
    payload.target_images = Array.from(state.selectedTargetImages);
    if (!payload.target_images.length) return alert("Upload and select at least one target image.");
    payload.clothes_path = ses?.clothes?.rel_path || null;
    payload.pose_path = ses?.pose?.rel_path || null;
    payload.hair_ref_paths = (ses?.hair_refs || []).map((h) => h.rel_path);
    payload.ref_path = ses?.extra_ref?.rel_path || null;
    payload.edit_size = parseInt($("#img-size").value, 10);
    payload.use_lora = $("#img-use-lora").checked;
    payload.apply_faceswap = $("#img-apply-faceswap").checked;
  } else {
    payload.target_video = $("#target-video-select").value;
    if (!payload.target_video) return alert("Upload a target video first.");
    payload.video_mode = $("#video-output-bucket").value;
    payload.reference_frame = parseInt($("#detect-frame-num").value || "0", 10);
    payload.single_subject_lock = $("#vid-single-lock").checked;
    payload.ref_distance = parseFloat($("#vid-ref-dist").value);

    const rows = $$("#subjects-list .subject-row");
    if (rows.length) {
      payload.subjects = rows
        .filter((r) => r.querySelector(".subj-enable").checked && r.querySelector(".subj-batch").value)
        .map((r) => {
          const val = r.querySelector(".subj-batch").value;
          const pos = parseInt(r.dataset.pos, 10);
          if (val.startsWith("dfm:")) return { position: pos, dfm_model: val.slice(4) };
          return { position: pos, source_batch: val.startsWith("batch:") ? val.slice(6) : val };
        });
    }
  }

  try {
    await api("/api/jobs/run", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    startPolling();
  } catch (e) {
    alert(e.message);
  }
}

/* ==================== JOB POLLING ==================== */
function startPolling() {
  if (state.pollTimer) clearInterval(state.pollTimer);
  pollJob();
  state.pollTimer = setInterval(pollJob, 1200);
}

async function pollJob() {
  try {
    const j = await api("/api/jobs/current");
    const badge = $("#job-status-badge");
    badge.textContent = j.status.toUpperCase();
    badge.className = `badge ${j.status}`;
    $("#job-title").textContent = j.title || "Ready to run";
    $("#job-step").textContent = j.step_label || "Drop your files on the left to start";
    $("#job-elapsed").textContent = `${j.elapsed_sec}s`;

    const pct = j.status === "completed"
      ? 100
      : (j.step_total > 0 ? Math.min(95, Math.round((j.step_index / j.step_total) * 100)) : 0);
    $("#job-progress").style.width = `${pct}%`;

    const cancelBtn = $("#btn-cancel-job");
    cancelBtn.classList.toggle("hidden", j.status !== "running");

    const consoleEl = $("#job-console");
    consoleEl.textContent = j.logs.length ? j.logs.join("\n") : "Waiting for job...";
    consoleEl.scrollTop = consoleEl.scrollHeight;

    const livePrev = $("#job-live-preview");
    if (livePrev) {
      if (j.status === "running" && j.live_preview_url) {
        livePrev.classList.remove("hidden");
        livePrev.innerHTML = `
          <div class="latest-card">
            <img src="${j.live_preview_url}" alt="Live training preview" />
            <div class="latest-meta"><span class="muted small">Live Training Preview (auto-refreshes)</span></div>
          </div>`;
      } else {
        livePrev.classList.add("hidden");
        livePrev.innerHTML = "";
      }
    }

    const latestEl = $("#job-latest-outputs");
    if (j.outputs && j.outputs.length) {
      const last = j.outputs[j.outputs.length - 1];
      latestEl.innerHTML = `
        <div class="latest-card">
          ${last.kind === "video"
            ? `<video src="${last.url}" controls></video>`
            : `<img src="${last.url}" alt="${last.name}" />`}
          <div class="latest-meta">
            <span>${last.name} (${last.size_mb} MB)</span>
            <a class="btn btn-sm btn-secondary" href="${last.url}" target="_blank">Open</a>
          </div>
        </div>`;
    } else {
      latestEl.innerHTML = "";
    }

    if (j.status !== "running" && state.pollTimer) {
      clearInterval(state.pollTimer);
      state.pollTimer = null;
      if (j.status === "completed") {
        await loadSession();
        await loadCharacters();
        loadOutputs();
      }
    }
  } catch (_) {}
}

/* ==================== OUTPUTS GALLERY ==================== */
async function loadOutputs() {
  const data = await api("/api/outputs");
  if (data.outputs_dir) $("#outputs-dir-label").textContent = data.outputs_dir;
  const filter = $("#outputs-filter").value;
  const mediaList = (data.outputs || []).filter((o) => filter === "all" || o.kind === filter);
  const chars = data.characters || [];
  const packs = data.angle_packs || [];
  const grid = $("#outputs-grid");

  const sections = [];

  if (filter === "all" || filter === "characters") {
    if (chars.length || filter === "characters") {
      const cards = chars.length
        ? chars.map((c) => `
          <div class="out-card">
            ${c.preview_url
              ? `<img src="${c.preview_url}" loading="lazy" />`
              : `<div class="char-preview-placeholder"><span class="dfm-tag">.DFM</span><span class="muted small">Reusable Character</span></div>`}
            <div class="out-card-body">
              <div class="out-name">${c.stem}.dfm</div>
              <div class="muted small">Outputs · Characters · ${c.size_mb} MB</div>
              <div class="inline-controls">
                <button type="button" class="btn btn-sm btn-accent btn-out-use-dfm" data-path="${c.rel_path}">Use in Studio</button>
                <button type="button" class="btn btn-sm btn-danger btn-out-del-dfm" data-path="${c.rel_path}">Delete</button>
              </div>
            </div>
          </div>`).join("")
        : `<div class="muted small">No saved .dfm characters yet. Import or train one in Studio → Character Forge.</div>`;
      sections.push(`
        <div class="outputs-group-title">Saved Characters (.dfm) <span class="outputs-group-count">${chars.length}</span></div>
        <div class="outputs-grid">${cards}</div>
      `);
    }
  }

  if (filter === "all" || filter === "angle_packs") {
    if (packs.length || filter === "angle_packs") {
      const cards = packs.length
        ? packs.map((p) => `
          <div class="out-card">
            <div class="pack-thumbs-grid">
              ${p.thumbs.slice(0, 6).map((u) => `<img src="${u}" loading="lazy" />`).join("")}
            </div>
            <div class="out-card-body">
              <div class="out-name">${p.name}</div>
              <div class="muted small">Outputs · Angle Packs · ${p.count} photo(s)</div>
              <div class="inline-controls">
                <button type="button" class="btn btn-sm btn-accent btn-out-use-pack" data-path="${p.rel_path}">Use in Studio</button>
                <button type="button" class="btn btn-sm btn-danger btn-out-del-pack" data-path="${p.rel_path}">Delete</button>
              </div>
            </div>
          </div>`).join("")
        : `<div class="muted small">No saved 3D Angle Packs yet. Generate one in Studio → Character Forge.</div>`;
      sections.push(`
        <div class="outputs-group-title">3D Angle Packs <span class="outputs-group-count">${packs.length}</span></div>
        <div class="outputs-grid">${cards}</div>
      `);
    }
  }

  if (filter === "all" || filter === "video" || filter === "image") {
    const label = filter === "video" ? "Videos" : (filter === "image" ? "Images" : "Rendered Videos & Images");
    const cards = mediaList.length
      ? mediaList.map((o) => `
        <div class="out-card">
          ${o.kind === "video" ? `<video src="${o.url}" controls preload="metadata"></video>` : `<img src="${o.url}" loading="lazy" />`}
          <div class="out-card-body">
            <div class="out-name">${o.name}</div>
            <div class="muted small">${o.source} · ${o.size_mb} MB</div>
            <div class="inline-controls">
              <a class="btn btn-sm btn-secondary" href="${o.url}" target="_blank">Open</a>
              ${o.kind === "video" ? `<button type="button" class="btn btn-sm btn-primary btn-deflicker" data-path="${o.rel_path}">Deflicker</button>` : ""}
              <button type="button" class="btn btn-sm btn-danger btn-del-out" data-path="${o.rel_path}">Delete</button>
            </div>
          </div>
        </div>`).join("")
      : `<div class="muted small">No ${label.toLowerCase()} yet.</div>`;
    sections.push(`
      <div class="outputs-group-title">${label} <span class="outputs-group-count">${mediaList.length}</span></div>
      <div class="outputs-grid">${cards}</div>
    `);
  }

  grid.innerHTML = sections.join("");

  $$(".btn-out-use-dfm").forEach((btn) => {
    btn.addEventListener("click", () => useCharacterInStudio(btn.dataset.path));
  });

  $$(".btn-out-use-pack").forEach((btn) => {
    btn.addEventListener("click", () => useAnglePackInStudio(btn.dataset.path));
  });

  $$(".btn-out-del-dfm").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!confirm(`Delete character ${btn.dataset.path}?`)) return;
      try {
        await api(`/api/characters?path=${encodeURIComponent(btn.dataset.path)}`, { method: "DELETE" });
        await loadCharacters();
        loadOutputs();
      } catch (e) { alert(e.message); }
    });
  });

  $$(".btn-out-del-pack").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!confirm(`Delete angle pack ${btn.dataset.path}?`)) return;
      try {
        await api(`/api/angle-packs?path=${encodeURIComponent(btn.dataset.path)}`, { method: "DELETE" });
        await loadCharacters();
        loadOutputs();
      } catch (e) { alert(e.message); }
    });
  });

  $$(".btn-deflicker").forEach((btn) => {
    btn.addEventListener("click", async () => {
      try {
        await api("/api/jobs/run", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ job_type: "stabilize_only", stabilize_input: btn.dataset.path }),
        });
        $$("#main-tabs .tab-btn")[0].click();
        startPolling();
      } catch (e) { alert(e.message); }
    });
  });

  $$(".btn-del-out").forEach((btn) => {
    btn.addEventListener("click", async () => {
      if (!confirm(`Delete ${btn.dataset.path}?`)) return;
      try {
        await api(`/api/file?path=${encodeURIComponent(btn.dataset.path)}`, { method: "DELETE" });
        loadOutputs();
      } catch (e) { alert(e.message); }
    });
  });
}

/* ==================== SETTINGS ==================== */
function renderPathCheck(elId, ok) {
  const el = $(elId);
  if (!el) return;
  el.textContent = ok ? "OK" : "MISSING";
  el.className = `path-status ${ok ? "ok" : "err"}`;
}

function applyDefaultsToStudio(cfg) {
  state.settings = cfg;
  $("#swapper-model").value = cfg.default_swapper;
  $("#enhancer-model").value = cfg.default_enhancer;
  $("#enhancer-blend").value = cfg.default_enhancer_blend;
  $("#lbl-enh-blend").textContent = cfg.default_enhancer_blend;
  $("#occluder-model").value = cfg.default_occluder;
  $("#chk-restore-expr").checked = !!cfg.default_restore_expr;
  $("#chk-stabilize").checked = !!cfg.default_stabilize;
  $("#stab-strength").value = cfg.default_stab_strength;
  $("#lbl-stab-str").textContent = Number(cfg.default_stab_strength).toFixed(2);
  $("#img-size").value = cfg.default_edit_size;
  $("#lbl-img-size").textContent = cfg.default_edit_size;
  $("#img-use-lora").checked = !!cfg.default_use_lora;
  if ($("#dfm-morph") && cfg.default_dfm_morph !== undefined) {
    $("#dfm-morph").value = cfg.default_dfm_morph;
    $("#lbl-dfm-morph").textContent = cfg.default_dfm_morph;
  }
  if ($("#forge-c1-iters") && cfg.default_forge_iters !== undefined) {
    $("#forge-c1-iters").value = String(cfg.default_forge_iters);
  }
  if ($("#forge-c1-bs") && cfg.default_forge_batch_size !== undefined) {
    $("#forge-c1-bs").value = String(cfg.default_forge_batch_size);
  }
  if ($("#forge-c1-twostage") && cfg.default_forge_two_stage !== undefined) {
    $("#forge-c1-twostage").checked = !!cfg.default_forge_two_stage;
  }
}

async function loadSettings(applyToStudio = false) {
  try {
    const data = await api("/api/settings");
    const cfg = data.settings;
    state.settings = cfg;
    const chk = data.checks || {};

    $("#settings-file-path").textContent = data.settings_file || "settings.json";
    $("#outputs-dir-label").textContent = cfg.outputs_dir;

    $("#set-outputs-dir").value = cfg.outputs_dir;
    $("#set-characters-dir").value = cfg.characters_dir;
    $("#set-angle-packs-dir").value = cfg.angle_packs_dir;
    $("#set-checkpoints-dir").value = cfg.checkpoints_dir;
    $("#set-session-dir").value = cfg.session_dir;
    $("#set-temp-dir").value = cfg.temp_dir;
    $("#set-tool1-dir").value = cfg.tool1_dir;
    $("#set-tool2-dir").value = cfg.tool2_dir;
    $("#set-tool3-dir").value = cfg.tool3_dir;
    $("#set-tool5-dir").value = cfg.tool5_dir;

    renderPathCheck("#chk-outputs-dir", chk.outputs_dir);
    renderPathCheck("#chk-characters-dir", chk.characters_dir);
    renderPathCheck("#chk-angle-packs-dir", chk.angle_packs_dir);
    renderPathCheck("#chk-checkpoints-dir", chk.checkpoints_dir);
    renderPathCheck("#chk-session-dir", chk.session_dir);
    renderPathCheck("#chk-temp-dir", chk.temp_dir);
    renderPathCheck("#chk-tool1-dir", chk.tool1_dir);
    renderPathCheck("#chk-tool2-dir", chk.tool2_dir);
    renderPathCheck("#chk-tool3-dir", chk.tool3_dir);
    renderPathCheck("#chk-tool5-dir", chk.tool5_dir);

    $("#set-auto-clear").checked = !!cfg.auto_clear_session_on_startup;
    $("#set-auto-browser").checked = !!cfg.auto_open_browser;

    $("#set-def-swapper").value = cfg.default_swapper;
    $("#set-def-enhancer").value = cfg.default_enhancer;
    $("#set-def-blend").value = cfg.default_enhancer_blend;
    $("#lbl-set-blend").textContent = cfg.default_enhancer_blend;
    $("#set-def-occluder").value = cfg.default_occluder;
    $("#set-def-size").value = cfg.default_edit_size;
    $("#lbl-set-size").textContent = cfg.default_edit_size;
    $("#set-def-stab").value = cfg.default_stab_strength;
    $("#lbl-set-stab").textContent = Number(cfg.default_stab_strength).toFixed(2);
    $("#set-def-expr").checked = !!cfg.default_restore_expr;
    $("#set-def-lora").checked = !!cfg.default_use_lora;
    $("#set-def-stabilize").checked = !!cfg.default_stabilize;

    if ($("#set-def-threads")) $("#set-def-threads").value = String(cfg.default_threads ?? 4);
    if ($("#set-def-vram")) $("#set-def-vram").value = cfg.default_vram_strategy || "tolerant";
    if ($("#set-def-expr-factor")) {
      $("#set-def-expr-factor").value = cfg.default_expr_factor ?? 80;
      $("#lbl-set-expr-factor").textContent = cfg.default_expr_factor ?? 80;
    }
    if ($("#set-def-fx-smooth")) {
      $("#set-def-fx-smooth").value = cfg.default_fx_smooth ?? 0.65;
      $("#lbl-set-fx-smooth").textContent = Number(cfg.default_fx_smooth ?? 0.65).toFixed(2);
    }
    if ($("#set-def-stab-radius")) $("#set-def-stab-radius").value = String(cfg.default_stab_radius ?? 2);
    if ($("#set-def-dfm-morph")) {
      $("#set-def-dfm-morph").value = cfg.default_dfm_morph ?? 100;
      $("#lbl-set-dfm-morph").textContent = cfg.default_dfm_morph ?? 100;
    }
    if ($("#set-def-forge-iters")) $("#set-def-forge-iters").value = String(cfg.default_forge_iters ?? 15000);
    if ($("#set-def-forge-bs")) $("#set-def-forge-bs").value = String(cfg.default_forge_batch_size ?? 8);
    if ($("#set-def-forge-twostage")) $("#set-def-forge-twostage").checked = cfg.default_forge_two_stage !== false;

    if (applyToStudio) applyDefaultsToStudio(cfg);
  } catch (e) {
    console.error("Failed to load settings:", e);
  }
}

async function saveSettingsFromUI() {
  const msg = $("#settings-save-msg");
  msg.textContent = "Saving...";
  msg.className = "save-msg";
  const payload = {
    outputs_dir: $("#set-outputs-dir").value.trim(),
    characters_dir: $("#set-characters-dir").value.trim(),
    angle_packs_dir: $("#set-angle-packs-dir").value.trim(),
    checkpoints_dir: $("#set-checkpoints-dir").value.trim(),
    session_dir: $("#set-session-dir").value.trim(),
    temp_dir: $("#set-temp-dir").value.trim(),
    tool1_dir: $("#set-tool1-dir").value.trim(),
    tool2_dir: $("#set-tool2-dir").value.trim(),
    tool3_dir: $("#set-tool3-dir").value.trim(),
    tool5_dir: $("#set-tool5-dir").value.trim(),
    auto_clear_session_on_startup: $("#set-auto-clear").checked,
    auto_open_browser: $("#set-auto-browser").checked,
    default_swapper: $("#set-def-swapper").value,
    default_enhancer: $("#set-def-enhancer").value,
    default_enhancer_blend: parseInt($("#set-def-blend").value, 10),
    default_occluder: $("#set-def-occluder").value,
    default_edit_size: parseInt($("#set-def-size").value, 10),
    default_stab_strength: parseFloat($("#set-def-stab").value),
    default_restore_expr: $("#set-def-expr").checked,
    default_use_lora: $("#set-def-lora").checked,
    default_stabilize: $("#set-def-stabilize").checked,
    default_threads: parseInt($("#set-def-threads")?.value || "4", 10),
    default_vram_strategy: $("#set-def-vram")?.value || "tolerant",
    default_expr_factor: parseInt($("#set-def-expr-factor")?.value || "80", 10),
    default_fx_smooth: parseFloat($("#set-def-fx-smooth")?.value || "0.65"),
    default_stab_radius: parseInt($("#set-def-stab-radius")?.value || "2", 10),
    default_dfm_morph: parseInt($("#set-def-dfm-morph")?.value || "100", 10),
    default_forge_iters: parseInt($("#set-def-forge-iters")?.value || "15000", 10),
    default_forge_batch_size: parseInt($("#set-def-forge-bs")?.value || "8", 10),
    default_forge_two_stage: $("#set-def-forge-twostage")?.checked ?? true,
  };
  try {
    const data = await api("/api/settings", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(payload),
    });
    await loadSettings(true);
    await loadStatus();
    await loadSession();
    await loadCharacters();
    msg.textContent = "Saved to settings.json and applied!";
    msg.className = "save-msg ok";
    setTimeout(() => { msg.textContent = ""; }, 3500);
  } catch (e) {
    msg.textContent = "Error: " + e.message;
    msg.className = "save-msg err";
  }
}

/* ==================== WIRE ALL EVENTS ==================== */
window.addEventListener("DOMContentLoaded", async () => {
  initTabs();
  bindSliders();
  await loadSettings(true);
  await loadStatus();
  await loadSession();
  await loadCharacters();
  pollJob();

  $("#btn-save-settings").addEventListener("click", saveSettingsFromUI);
  $("#btn-reset-settings").addEventListener("click", async () => {
    if (!confirm("Reset all storage paths and default presets back to Deepreals defaults?")) return;
    try {
      await api("/api/settings/reset", { method: "POST" });
      await loadSettings(true);
      await loadStatus();
      await loadSession();
      await loadCharacters();
      const msg = $("#settings-save-msg");
      msg.textContent = "Reset to default settings!";
      msg.className = "save-msg ok";
      setTimeout(() => { msg.textContent = ""; }, 3000);
    } catch (e) { alert(e.message); }
  });

  $$(".btn-browse").forEach((btn) => {
    btn.addEventListener("click", async () => {
      const inp = $(btn.dataset.target);
      btn.disabled = true;
      btn.textContent = "...";
      try {
        const res = await api("/api/settings/browse-folder", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ initial_dir: inp.value, title: btn.dataset.title || "Select Folder" }),
        });
        if (!res.cancelled && res.path) inp.value = res.path;
      } catch (e) {
        alert(e.message);
      } finally {
        btn.disabled = false;
        btn.textContent = "Browse...";
      }
    });
  });

  $("#primary-batch").addEventListener("change", renderSourceThumbs);
  $("#btn-detect-faces").addEventListener("click", detectSubjects);
  $("#btn-run-pipeline").addEventListener("click", runPipeline);
  $("#btn-cancel-job").addEventListener("click", () => api("/api/jobs/cancel", { method: "POST" }).then(pollJob));
  $("#btn-refresh-outputs").addEventListener("click", loadOutputs);
  $("#outputs-filter").addEventListener("change", loadOutputs);

  $("#btn-clear-session").addEventListener("click", async () => {
    if (!confirm("Clear all temporary inputs from this session? (Outputs in D:\\Deepreals\\outputs are NOT deleted.)")) return;
    try {
      await api("/api/session/clear", { method: "POST" });
      state.selectedTargetImages.clear();
      state.detectedFaces = [];
      $("#detect-preview-wrap").classList.add("hidden");
      $("#subjects-list").innerHTML = `<div class="empty-hint">Upload a video and click <strong>Detect Subjects in Frame</strong> to pick 1 or multiple people and assign a face batch to each.</div>`;
      await loadSession();
    } catch (e) { alert(e.message); }
  });

  $("#btn-add-batch").addEventListener("click", async () => {
    const nextNum = (state.session?.face_batches.filter((b) => !b.is_curated).length || 0) + 1;
    const name = prompt("New temporary face batch name:", `Subject_${nextNum}`);
    if (!name || !name.trim()) return;
    const res = await api("/api/session/create-batch", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ name: name.trim() }),
    });
    await loadSession();
    $("#primary-batch").value = res.rel_path;
    renderSourceThumbs();
  });

  $("#btn-prepare-batch").addEventListener("click", async () => {
    const cur = $("#primary-batch").value;
    if (!cur) return alert("Drop face photos first.");
    try {
      await api("/api/jobs/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ job_type: "prepare", source_batch: cur }),
      });
      startPolling();
    } catch (e) { alert(e.message); }
  });

  $("#btn-cut-clip").addEventListener("click", async () => {
    const vid = $("#target-video-select").value;
    if (!vid) return alert("Upload a target video first.");
    try {
      await api("/api/jobs/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_type: "cut_clip",
          target_video: vid,
          start_time: $("#cut-start").value,
          duration: parseInt($("#cut-dur").value || "10", 10),
        }),
      });
      startPolling();
    } catch (e) { alert(e.message); }
  });

  $("#btn-del-video").addEventListener("click", async () => {
    const vid = $("#target-video-select").value;
    if (!vid) return;
    await api(`/api/file?path=${encodeURIComponent(vid)}`, { method: "DELETE" });
    await loadSession();
  });

  setupDropzone("#dz-source", "#inp-source-upload", async (files) => {
    const cur = $("#primary-batch").value;
    let batchName = "Subject_1";
    const found = state.session?.face_batches.find((b) => b.rel_path === cur && !b.is_curated);
    if (found) batchName = found.name;
    const res = await uploadToSession("face_batch", batchName, files);
    if (res.dir) {
      $("#primary-batch").value = res.dir;
      renderSourceThumbs();
    }
  });

  setupDropzone("#dz-target-image", "#inp-target-image", async (files) => {
    const res = await uploadToSession("target_images", "", files);
    res.saved.forEach((s) => state.selectedTargetImages.add(s.rel_path));
    await loadSession();
  });

  setupDropzone("#dz-target-video", "#inp-target-video", async (files) => {
    const res = await uploadToSession("target_videos", "", files);
    if (res.saved[0]) $("#target-video-select").value = res.saved[0].rel_path;
  });

  ["clothes", "poses", "hair_refs", "extra_ref", "accessories"].forEach((slotKey) => {
    setupDropzone(`#dz-${slotKey}`, `#inp-${slotKey}`, async (files) => {
      await uploadToSession(slotKey, "", files);
    });
  });

  setupDropzone("#dz-import-dfm", "#inp-import-dfm", async (files) => {
    if (files[0]) await importDfmFile(files[0]);
  });

  setupDropzone("#dz-forge-import-dfm", "#inp-forge-import-dfm", async (files) => {
    if (files[0]) await importDfmFile(files[0], $("#inp-forge-char-name")?.value || "");
  });

  setupDropzone("#dz-forge-videos", "#inp-forge-videos", async (files) => {
    await uploadToSession("forge_videos", "", files);
  });

  $("#btn-extract-dst")?.addEventListener("click", () => $("#inp-extract-dst-video")?.click());
  $("#inp-extract-dst-video")?.addEventListener("change", async (e) => {
    const files = e.target.files;
    if (!files || !files.length) return;
    try {
      const up = await uploadToSession("generic_dst_videos", "", [files[0]]);
      const vidPath = up.saved?.[0]?.rel_path;
      if (!vidPath) return;
      await api("/api/jobs/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_type: "forge_extract_dst",
          dst_video: vidPath,
          forge_video_step: parseFloat($("#forge-vid-step")?.value || "0.5"),
          forge_video_max_frames: parseInt($("#forge-vid-max")?.value || "240", 10),
        }),
      });
      window.scrollTo({ top: 0, behavior: "smooth" });
      startPolling();
    } catch (err) {
      alert(err.message);
    } finally {
      e.target.value = "";
    }
  });

  $("#btn-refresh-vault")?.addEventListener("click", loadCharacters);
  $("#forge-c1-pretrained")?.addEventListener("change", syncPretrainedSelectionUI);

  $("#btn-run-forge-a")?.addEventListener("click", async () => {
    const rawSrc = $("#forge-a-source")?.value || "";
    const srcBatch = (!rawSrc || rawSrc === "__none__") ? null : rawSrc;
    const forgeVideos = (state.session?.forge_videos || []).map((v) => v.rel_path);
    if (!srcBatch && !forgeVideos.length) {
      return alert("Upload Face Source photo(s), drop Training Video(s), or combine both first.");
    }
    try {
      await api("/api/jobs/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_type: "forge_angles",
          source_batch: srcBatch,
          forge_videos: forgeVideos,
          forge_video_step: parseFloat($("#forge-vid-step")?.value || "0.35"),
          forge_video_max_frames: parseInt($("#forge-vid-max")?.value || "120", 10),
          forge_name: $("#inp-forge-char-name")?.value || "",
          forge_angle_count: parseInt($("#forge-a-angles").value || "72", 10),
          forge_yaw_max: parseFloat($("#forge-a-yaw").value || "48"),
          forge_pitch_max: parseFloat($("#forge-a-pitch").value || "20"),
          forge_expressions: $("#forge-a-expr").checked,
          forge_lighting_aug: $("#forge-a-light").checked,
          forge_min_id: parseFloat($("#forge-a-minid").value || "0.45"),
        }),
      });
      window.scrollTo({ top: 0, behavior: "smooth" });
      startPolling();
    } catch (e) {
      alert(e.message);
    }
  });

  $("#btn-run-forge-c1")?.addEventListener("click", async () => {
    const isChained = state.forgeMode === "a_c1";
    const rawSrc = isChained
      ? ($("#forge-a-source")?.value || "")
      : ($("#forge-c1-source")?.value || "");
    const src = (!rawSrc || rawSrc === "__none__") ? null : rawSrc;
    const forgeVideos = (state.session?.forge_videos || []).map((v) => v.rel_path);
    if (!src && !forgeVideos.length) {
      return alert("Select a Photo Batch / 3D Angle Pack, upload Training Video(s), or combine both first.");
    }
    try {
      await api("/api/jobs/run", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          job_type: isChained ? "forge_a_to_c1" : "forge_train",
          source_batch: src,
          forge_videos: forgeVideos,
          forge_video_step: parseFloat($("#forge-vid-step")?.value || "0.35"),
          forge_video_max_frames: parseInt($("#forge-vid-max")?.value || "240", 10),
          forge_name: $("#inp-forge-char-name")?.value || "",
          forge_angle_count: parseInt($("#forge-a-angles").value || "72", 10),
          forge_yaw_max: parseFloat($("#forge-a-yaw").value || "48"),
          forge_pitch_max: parseFloat($("#forge-a-pitch").value || "20"),
          forge_expressions: $("#forge-a-expr").checked,
          forge_lighting_aug: $("#forge-a-light").checked,
          forge_min_id: parseFloat($("#forge-a-minid").value || "0.45"),
          forge_resolution: parseInt($("#forge-c1-res").value || "224", 10),
          forge_iters: parseInt($("#forge-c1-iters").value || "20000", 10),
          forge_batch_size: parseInt($("#forge-c1-bs").value || "8", 10),
          forge_pretrained: $("#forge-c1-pretrained")?.value || null,
          forge_two_stage: $("#forge-c1-twostage")?.checked ?? true,
          forge_resume: $("#forge-c1-resume").checked,
        }),
      });
      window.scrollTo({ top: 0, behavior: "smooth" });
      startPolling();
    } catch (e) {
      alert(e.message);
    }
  });
});
