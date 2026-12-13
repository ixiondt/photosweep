"use strict";
// The Videos tab: the short clips in the library, shortest first, to watch and
// then keep or delete. Uses api, toast, announce, fmt, $, baseName, fmtBytes,
// openNextcloud, refreshSummary, closeOnBackdrop, CHECK_SVG and state.summary
// from app.js. A clip is played from a browser-playable copy the server makes
// the first time it is asked for (clips.py), so an iPhone HEVC clip plays in
// any browser.

const Videos = (() => {
  const PAGE = 120;
  const PLAY_SVG = '<svg viewBox="0 0 20 20" aria-hidden="true"><path d="M6 4.5v11l9-5.5z" fill="currentColor"/></svg>';
  const v = {
    items: [], total: 0, done: false, loading: false, pending: null, gen: 0,
    cut: null, kind: "all", kept: 0, year: "all",
    selected: new Set(), anchor: null, index: -1, built: false, observer: null,
  };
  const root = () => $("videos");

  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };
  const secs = (d) => (d < 10 ? `${d.toFixed(1)} s` : `${Math.round(d)} s`);
  const info = () => (state.summary && state.summary.videos) || {};

  // ------------------------------------------------------------ controls ---
  function build() {
    if (v.built) return;
    v.built = true;
    const bar = el("div", "videos-controls");
    bar.append(
      seg("vid-len", "Length", []),
      seg("vid-kind", "Which clips", [["all", "All"], ["live", "Live Photo clips"], ["clip", "Other clips"]]),
      seg("vid-show", "Show", [["0", "To review"], ["1", "Kept"]]),
    );
    const pick = el("label", "pick");
    const sr = el("span", "sr-only", "Year");
    const sel = el("select");
    sel.id = "vid-year";
    sel.addEventListener("change", () => { v.year = sel.value; reset(); });
    pick.append(sr, sel);
    // Select all takes every clip these choices show, loaded or not. Unlike
    // Similar on Duplicates (no bulk select there), a short clip is its own
    // thing to judge, and the owner asked for it: "all the ones under 2 s".
    const all = el("button", "btn btn-text", "Select all");
    all.type = "button";
    all.id = "vid-all";
    all.hidden = true;
    all.addEventListener("click", selectAll);
    bar.append(pick, all);
    const status = el("p", "people-status");
    status.id = "vid-status";
    status.setAttribute("role", "status");
    const grid = el("ul", "grid");
    grid.id = "vid-grid";
    const sentinel = el("div");
    sentinel.id = "vid-sentinel";
    const empty = el("div", "empty");
    empty.id = "vid-empty";
    empty.hidden = true;
    root().replaceChildren(bar, status, grid, sentinel, empty);
    $("vid-kind").addEventListener("click", (e) => pickSeg(e, "kind"));
    $("vid-show").addEventListener("click", (e) => pickSeg(e, "kept"));
    $("vid-len").addEventListener("click", (e) => pickSeg(e, "cut"));
    v.observer = new IntersectionObserver((es) => { if (es.some((x) => x.isIntersecting)) load(); },
      { rootMargin: "600px" });
    v.observer.observe(sentinel);

    $("vbar-clear").addEventListener("click", clearSel);
    $("vbar-keep").addEventListener("click", () => keep(Array.from(v.selected)));
    $("vbar-delete").addEventListener("click", askDelete);
    $("vconfirm-cancel").addEventListener("click", () => $("vconfirm").close());
    $("vconfirm-ok").addEventListener("click", doDelete);
    $("vp-prev").addEventListener("click", () => step(-1));
    $("vp-next").addEventListener("click", () => step(1));
    $("vp-select").addEventListener("click", toggleCurrent);
    $("vp-keep").addEventListener("click", keepCurrent);
    $("vp-close").addEventListener("click", () => $("vplayer").close());
    $("vplayer").addEventListener("close", () => { const x = $("vp-video"); x.pause(); x.removeAttribute("src"); x.load(); });
    $("vplayer").addEventListener("keydown", onKey);
    $("vp-video").addEventListener("error", () => { $("vp-note").textContent = "This clip could not be played."; });
    closeOnBackdrop($("vplayer"));
    closeOnBackdrop($("vconfirm"));
  }

  function seg(id, label, choices) {
    const g = el("div", "seg");
    g.id = id;
    g.setAttribute("role", "group");
    g.setAttribute("aria-label", label);
    fillSeg(g, choices);
    return g;
  }
  function fillSeg(g, choices) {
    g.replaceChildren(...choices.map(([value, text]) => {
      const b = el("button", null, text);
      b.type = "button";
      b.dataset.value = value;
      return b;
    }));
  }
  function pickSeg(e, key) {
    const b = e.target.closest("button");
    if (!b) return;
    v[key] = key === "kept" ? Number(b.dataset.value) : key === "cut" ? Number(b.dataset.value) : b.dataset.value;
    reset();
  }
  function pressSegs() {
    const on = { "vid-kind": v.kind, "vid-show": String(v.kept), "vid-len": String(v.cut) };
    for (const [id, value] of Object.entries(on)) {
      for (const b of $(id).querySelectorAll("button")) b.setAttribute("aria-pressed", String(b.dataset.value === value));
    }
  }
  function lengths() {
    const max = info().maxS || 5;
    const cuts = [1, 2, 3].filter((x) => x < max);
    return [...cuts, max].map((x) => [String(x), `Up to ${fmt(x)} s`]);
  }

  // ---------------------------------------------------------------- list ---
  function reset() {
    v.gen += 1;
    v.loading = false;
    v.items = [];
    v.total = 0;
    v.done = false;
    v.selected.clear();
    v.anchor = null;
    $("vid-grid").replaceChildren();
    $("vid-empty").hidden = true;
    pressSegs();
    syncBar();
    renderAll();
    load();
  }

  // Returns the page fetch in flight, so Select all can wait for it.
  function load() {
    if (root().hidden || v.done) return Promise.resolve();
    if (v.loading) return v.pending || Promise.resolve();
    v.loading = true;
    v.pending = fetchPage(v.gen);
    return v.pending;
  }

  async function fetchPage(gen) {
    try {
      const q = new URLSearchParams({ offset: v.items.length, limit: PAGE, kind: v.kind, kept: v.kept, year: v.year, max_s: v.cut });
      const data = await api(`/api/videos?${q}`);
      if (gen !== v.gen) return;
      const start = v.items.length;
      v.items.push(...data.items);
      v.total = data.total;
      v.done = data.items.length < PAGE;
      $("vid-grid").append(...data.items.map((item, i) => tile(item, start + i)));
      renderCounts(data);
      renderEmpty();
      renderAll();
    } catch (err) {
      if (gen === v.gen) toast(`Could not load videos: ${err.message}`);
    } finally {
      if (gen === v.gen) v.loading = false;
    }
  }

  function renderCounts(data) {
    const k = data.kinds;
    const names = { all: "All", live: "Live Photo clips", clip: "Other clips" };
    for (const b of $("vid-kind").querySelectorAll("button")) b.textContent = `${names[b.dataset.value]} ${fmt(k[b.dataset.value])}`;
    const sel = $("vid-year");
    const keys = Object.keys(data.years).filter((y) => y !== "none").sort().reverse();
    const all = Object.values(data.years).reduce((a, b) => a + b, 0);
    const opts = [["all", `All years (${fmt(all)})`], ...keys.map((y) => [y, `${y} (${fmt(data.years[y])})`])];
    if (data.years.none) opts.push(["none", `No date (${fmt(data.years.none)})`]);
    if (v.year !== "all" && !opts.some(([value]) => value === v.year)) opts.push([v.year, `${v.year} (0)`]);
    sel.replaceChildren(...opts.map(([value, text]) => { const o = el("option", null, text); o.value = value; return o; }));
    sel.value = v.year;
  }

  function renderAll() {
    const b = $("vid-all");
    b.hidden = v.total === 0;
    b.textContent = `Select all ${fmt(v.total)}`;
  }

  // Loads the pages not yet shown, then selects every clip in the list.
  async function selectAll() {
    const b = $("vid-all");
    const gen = v.gen;
    b.disabled = true;
    b.textContent = "Selecting…";
    try {
      while (!v.done && gen === v.gen) {
        const before = v.items.length;
        await load();
        if (v.items.length === before && !v.done) throw new Error("Could not load the rest of the list.");
      }
      if (gen !== v.gen) return;
      v.items.forEach((_, i) => setSel(i, true));
      v.anchor = null;
      syncBar();
      toast(`Selected all ${fmt(v.selected.size)} ${v.kept ? "kept " : ""}clips up to ${fmt(v.cut)} s.`);
    } catch (err) {
      toast(err.message);
    } finally {
      b.disabled = false;
      renderAll();
    }
  }

  function renderStatus() {
    const s = info();
    let line = "";
    if (s.tools === false) line = "ffmpeg is not installed on the server, so videos cannot be measured or played. Install it and restart the scan.";
    else if (s.pending) line = `Measuring videos: ${fmt(s.pending)} still to look at. Short ones appear here as they are measured.`;
    $("vid-status").textContent = line;
    $("vid-status").hidden = !line;
  }

  function renderEmpty() {
    const none = v.items.length === 0;
    $("vid-empty").hidden = !none;
    if (!none) return;
    $("vid-empty").replaceChildren(
      el("p", "empty-title", v.kept ? "No kept videos" : "No short videos here"),
      el("p", "empty-body", v.kept ? "Videos you keep are listed here, and never come back to review."
        : `Nothing up to ${fmt(v.cut)} seconds with these choices.`));
  }

  function tile(item, index) {
    const li = el("li", "tile");
    li.dataset.id = item.id;
    const name = baseName(item.rel);
    const hit = el("button", "tile-hit");
    hit.type = "button";
    hit.setAttribute("aria-label", `Play ${name}, ${secs(item.duration)}${item.live_of ? ", Live Photo clip" : ""}`);
    hit.append(el("span", "fallback", name));
    if (item.poster === 1) {
      const img = el("img");
      img.loading = "lazy";
      img.decoding = "async";
      img.alt = "";
      img.src = `/vposter/${item.id}`;
      img.addEventListener("error", () => img.remove());
      hit.append(img);
    }
    const badge = el("span", "badge", secs(item.duration));
    if (item.live_of) badge.append(el("span", "hint", "Live"));
    const play = el("span", "vid-play");
    play.innerHTML = PLAY_SVG;
    hit.append(el("span", "scrim"), play, badge);
    hit.title = item.rel;
    hit.addEventListener("click", () => openPlayer(index));
    const check = el("button", "check");
    check.type = "button";
    check.setAttribute("aria-label", `Select ${name}`);
    check.setAttribute("aria-pressed", "false");
    check.innerHTML = CHECK_SVG;
    check.addEventListener("click", (e) => onCheck(index, e.shiftKey));
    li.append(hit, check);
    if (v.selected.has(item.id)) mark(li, true);
    return li;
  }

  // ----------------------------------------------------------- selection ---
  function mark(li, on) {
    li.classList.toggle("selected", on);
    li.querySelector(".check").setAttribute("aria-pressed", String(on));
  }
  function setSel(index, on) {
    const item = v.items[index];
    if (!item) return;
    if (on) v.selected.add(item.id); else v.selected.delete(item.id);
    const li = $("vid-grid").querySelector(`[data-id="${item.id}"]`);
    if (li) mark(li, on);
  }
  function onCheck(index, shift) {
    const on = !v.selected.has(v.items[index].id);
    if (shift && v.anchor != null) {
      const [a, b] = [Math.min(v.anchor, index), Math.max(v.anchor, index)];
      for (let i = a; i <= b; i++) setSel(i, on);
    } else {
      setSel(index, on);
    }
    v.anchor = index;
    syncBar();
  }
  function clearSel() {
    v.items.forEach((_, i) => setSel(i, false));
    v.selected.clear();
    v.anchor = null;
    syncBar();
  }
  function syncBar() {
    const n = v.selected.size;
    $("vbar-count").textContent = fmt(n);
    $("vbar").hidden = n === 0 || root().hidden;
    $("vbar-keep").textContent = v.kept ? "Un-keep" : "Keep";
    announce(n ? `${n} selected` : "");
  }

  function removeIds(ids) {
    const gone = new Set(ids);
    const current = v.items[v.index];
    v.items = v.items.filter((x) => !gone.has(x.id));
    v.total = Math.max(0, v.total - ids.length);
    for (const id of ids) v.selected.delete(id);
    const grid = $("vid-grid");
    grid.replaceChildren(...v.items.map((item, i) => tile(item, i)));
    if (current && !gone.has(current.id)) v.index = v.items.indexOf(current);
    v.anchor = null;
    syncBar();
    renderEmpty();
    if (v.items.length < PAGE / 2 && !v.done) load();
  }

  // ---------------------------------------------------------- keep, delete ---
  async function keep(ids, quiet) {
    if (!ids.length) return false;
    const done = [];
    try {
      for (let i = 0; i < ids.length; i += DELETE_CHUNK) {
        const chunk = ids.slice(i, i + DELETE_CHUNK);
        await api("/api/videos/keep", { ids: chunk, keep: !v.kept });
        done.push(...chunk);
      }
      removeIds(done);
      if (!quiet) toast(v.kept ? `${fmt(ids.length)} back to review.` : `Kept ${fmt(ids.length)}. They will not come back here.`);
      refreshSummary();
      return true;
    } catch (err) {
      if (done.length) { removeIds(done); refreshSummary(); }
      toast(err.message);
      return false;
    }
  }

  function askDelete() {
    if (!state.summary || !state.summary.nextcloudReady) { openNextcloud(); return; }
    const picked = v.items.filter((x) => v.selected.has(x.id));
    const live = picked.filter((x) => x.live_of).length;
    $("vconfirm-count").textContent = fmt(v.selected.size);
    $("vconfirm-live").hidden = live === 0;
    $("vconfirm-live").textContent = live
      ? `${fmt(live)} ${live === 1 ? "is the moving part of a Live Photo" : "are the moving parts of Live Photos"}. The photo itself stays, and shows as a still from now on.`
      : "";
    $("vconfirm").showModal();
  }

  async function doDelete() {
    const ok = $("vconfirm-ok");
    ok.disabled = true;
    ok.textContent = "Deleting…";
    const ids = Array.from(v.selected);
    const done = [];
    let failed = 0;
    try {
      // The server takes DELETE_CHUNK at a time; each chunk is its own request,
      // so what went before a failed one is already gone and is counted.
      for (let i = 0; i < ids.length; i += DELETE_CHUNK) {
        if (ids.length > DELETE_CHUNK) ok.textContent = `Deleting… ${fmt(i)} of ${fmt(ids.length)}`;
        const chunk = ids.slice(i, i + DELETE_CHUNK);
        const res = await api("/api/videos/delete", { ids: chunk });
        const bad = new Set(res.failedIds);
        failed += res.failed;
        done.push(...chunk.filter((id) => !bad.has(id)));
      }
    } catch (err) {
      toast(err.message);
      if (err.code === "NEXTCLOUD_NOT_CONFIGURED") openNextcloud();
    } finally {
      ok.disabled = false;
      ok.textContent = "Move to Deleted files";
      $("vconfirm").close();
    }
    if (done.length) removeIds(done);
    if (done.length || failed) {
      toast(`Moved ${fmt(done.length)} to Deleted files.${failed ? ` ${fmt(failed)} could not be deleted and are still selected.` : ""}`);
    }
    if ($("vplayer").open) { if (v.items.length) showCurrent(); else $("vplayer").close(); }
    refreshSummary();
  }

  // -------------------------------------------------------------- player ---
  function openPlayer(index) {
    v.index = index;
    showCurrent();
    if (!$("vplayer").open) $("vplayer").showModal();
  }

  function showCurrent() {
    if (v.index >= v.items.length) v.index = v.items.length - 1;
    const item = v.items[v.index];
    if (!item) { $("vplayer").close(); return; }
    const video = $("vp-video");
    $("vp-note").textContent = "";
    video.src = `/video/${item.id}`;
    video.play().catch(() => { video.muted = true; video.play().catch(() => {}); });
    $("vp-cat").textContent = item.live_of ? "Live Photo clip" : "Video";
    $("vp-name").textContent = baseName(item.rel);
    const rows = [["Folder", item.rel.includes("/") ? item.rel.slice(0, item.rel.lastIndexOf("/")) : "(top)"],
      ["Length", secs(item.duration)]];
    if (item.width && item.height) rows.push(["Size", `${item.width} × ${item.height}`]);
    rows.push(["File size", fmtBytes(item.size)], ["Sound", item.audio ? "yes" : "none"]);
    if (item.year) rows.push(["Year", String(item.year)]);
    if (item.live_of) rows.push(["Photo", baseName(item.live_of)]);
    $("vp-meta").replaceChildren(...rows.flatMap(([k, val]) => [el("dt", null, k), el("dd", null, val)]));
    const on = v.selected.has(item.id);
    $("vp-select").setAttribute("aria-pressed", String(on));
    $("vp-select").textContent = on ? "Selected to delete" : "Select to delete";
    $("vp-keep").textContent = v.kept ? "Un-keep" : "Keep";
    $("vp-prev").disabled = v.index <= 0;
    $("vp-next").disabled = v.index >= v.items.length - 1;
    warm(v.items[v.index + 1]);
  }

  // Ask for the next clip now, so it is ready (copied or re-encoded) by the
  // time it is wanted. One byte is enough to make the server build it.
  function warm(item) {
    if (!item) return;
    fetch(`/video/${item.id}`, { headers: { Range: "bytes=0-0" } })
      .catch((err) => console.warn("warm", err.message));
  }

  function step(delta) {
    const next = v.index + delta;
    if (next < 0 || next >= v.items.length) return;
    v.index = next;
    showCurrent();
    if (next >= v.items.length - 5) load();
  }

  function toggleCurrent() {
    const item = v.items[v.index];
    if (!item) return;
    setSel(v.index, !v.selected.has(item.id));
    v.anchor = v.index;
    syncBar();
    showCurrent();
  }

  async function keepCurrent() {
    const item = v.items[v.index];
    if (!item) return;
    const index = v.index;
    if (await keep([item.id], true)) {
      announce(v.kept ? "Back to review" : "Kept");
      v.index = Math.min(index, v.items.length - 1);
      if (v.items.length) showCurrent(); else $("vplayer").close();
    }
  }

  function onKey(e) {
    if (e.target.tagName === "BUTTON" && (e.key === " " || e.key === "Enter")) return;
    if (e.key === "ArrowRight") { e.preventDefault(); step(1); }
    else if (e.key === "ArrowLeft") { e.preventDefault(); step(-1); }
    else if (e.key === "x" || e.key === "X") { e.preventDefault(); toggleCurrent(); }
    else if (e.key === "k" || e.key === "K") { e.preventDefault(); keepCurrent(); }
    else if (e.key === " ") {
      e.preventDefault();
      const video = $("vp-video");
      if (video.paused) video.play().catch(() => {}); else video.pause();
    }
  }

  // ---------------------------------------------------------------- tab ---
  function open() {
    build();
    root().hidden = false;
    if (v.cut == null) v.cut = info().maxS || 5;
    fillSeg($("vid-len"), lengths());
    if (!lengths().some(([value]) => Number(value) === v.cut)) v.cut = info().maxS || 5;
    renderStatus();
    reset();
  }

  function close() {
    if (!v.built) return;
    root().hidden = true;
    v.gen += 1;
    $("vbar").hidden = true;
  }

  return { open, close, status: () => { if (v.built && !root().hidden) renderStatus(); } };
})();
