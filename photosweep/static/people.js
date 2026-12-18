"use strict";
// The People tab: groups of look-alike faces to name, the people named so far,
// and the faces the machine thinks are theirs. Uses api, toast, announce, fmt
// and $ from app.js. The server never names a face by itself; every name here
// is the owner's click.

const People = (() => {
  const GROUPS = 24;
  const FACES = 120;
  const PHOTOS = 200;       // shown at a time in each part of a photo review
  const BULK_PEOPLE = 5;    // named people before "select the clear ones" is offered
  const CLEAR = 50;         // and how alike, in percent, a clear one must be
  const home = { data: null, groups: [], total: 0, loading: false };
  // the open list: kind is group, person or guess; picked holds face ids
  let list = null;
  let review = null;  // the open photo review: what to delete, nothing chosen for you
  let gen = 0;
  let rsync = null;        // the "sync names to Nextcloud" state, or null when off
  let syncPolling = false;

  const el = (tag, cls, text) => {
    const n = document.createElement(tag);
    if (cls) n.className = cls;
    if (text != null) n.textContent = text;
    return n;
  };
  const button = (cls, text, fn) => {
    const b = el("button", `btn ${cls}`, text);
    b.type = "button";
    b.addEventListener("click", fn);
    return b;
  };
  const plural = (n, one, many) => `${fmt(n)} ${n === 1 ? one : many}`;

  function faceImg(id) {
    const img = el("img");
    img.loading = "lazy";
    img.decoding = "async";
    img.alt = "";
    img.src = `/face/${id}`;
    img.addEventListener("error", () => img.remove());
    return img;
  }

  // One failed write: say why; a group rebuilt under the page is redrawn.
  async function act(btn, fn) {
    btn.disabled = true;
    try {
      await fn();
    } catch (err) {
      toast(err.message);
      if (err.code === "NEXTCLOUD_NOT_CONFIGURED") openNextcloud();
      if (err.code === "GROUP_CHANGED" || err.code === "NOT_FOUND") { list = null; await loadHome(); }
    } finally {
      btn.disabled = false;
    }
  }

  // ---------------------------------------------------------------- home ---
  async function loadHome() {
    const mine = ++gen;
    try {
      const [data, page] = await Promise.all([api("/api/people"), api(`/api/people/groups?limit=${GROUPS}`)]);
      if (mine !== gen) return;
      Object.assign(home, { data, groups: page.groups, total: page.total });
      renderHome();
      loadSync();
    } catch (err) {
      if (mine === gen) toast(`Could not load People: ${err.message}`);
    }
  }

  // ---- sync names to Nextcloud Recognize (off unless the host says enabled) ---
  async function loadSync() {
    try {
      rsync = await api("/api/people/recognize-sync");
      renderSync();
      if (rsync.running && !syncPolling) pollSync();
    } catch { /* non-critical: the button just stays hidden */ }
  }

  function syncSummary(d) {
    if (!d || d.matched == null) return "";
    return `${plural(d.matched, "named face matches", "named faces match")} a face Nextcloud found; `
      + `${plural(d.changes ?? 0, "of them changes", "of them change")} person in Nextcloud and `
      + `${plural(d.new_clusters ?? 0, "new person is", "new people are")} created there. `
      + `${fmt(d.unmatched)} named here weren't detected by Nextcloud and can't be sent.`
      + (d.max_changes != null ? ` The host allows ${fmt(d.max_changes)} changes and ${fmt(d.max_new_clusters)} new people per sync.` : "");
  }

  function renderSync() {
    const prev = document.getElementById("rsync");
    if (prev) prev.remove();
    if (!rsync || !rsync.enabled) return;
    const root = $("people");
    if (!root) return;
    const sec = el("section", "people-section");
    sec.id = "rsync";
    sec.append(el("h3", null, "Nextcloud Photos"));
    const p = el("p", "people-status");
    if (rsync.running) {
      p.textContent = "Syncing names to Nextcloud… this can take a minute.";
      sec.append(p);
      root.prepend(sec);
      return;
    }
    const last = (rsync.result && rsync.result.status === "ok" && rsync.result) || rsync.host;
    if (last && last.status === "ok" && last.named_total != null) {
      p.textContent = `${plural(last.named_total, "person is", "people are")} named in Nextcloud Photos`
        + (last.cleaned ? `, ${plural(last.cleaned, "stale face", "stale faces")} cleaned.` : ".");
    } else {
      p.textContent = "Send the names you've set here to Nextcloud Photos → People.";
    }
    const go = button("btn-secondary", "Preview sync", () => act(go, async () => {
      const old = sec.querySelector(".rsync-preview");
      if (old) old.remove();   // a failed preview must not leave an older one to confirm
      const d = await api("/api/people/recognize-sync", { action: "preview" });
      showPreview(sec, d);
    }));
    sec.append(p, go);
    root.prepend(sec);
  }

  function showPreview(sec, d) {
    const old = sec.querySelector(".rsync-preview");
    if (old) old.remove();
    const box = el("div", "rsync-preview");
    box.append(el("p", "people-status", syncSummary(d)));
    if (!d.matched) {
      box.append(el("p", "people-status", "Nothing to sync."));
      sec.append(box);
      return;
    }
    box.append(el("p", "people-status",
      "Nothing changes in Nextcloud until you press Sync now. One preview allows one sync, within 50 minutes."));
    const run = button("btn-primary", "Sync now", () => act(run, async () => {
      box.remove();   // one preview, one sync: a refusal below means preview again
      await api("/api/people/recognize-sync", { action: "sync", map_sha256: d.map_sha256 });
      rsync = { enabled: true, running: true };
      renderSync();
      pollSync();
    }));
    box.append(run);
    sec.append(box);
  }

  async function pollSync() {
    if (syncPolling) return;
    syncPolling = true;
    try {
      while (true) {
        await new Promise((r) => setTimeout(r, 3000));
        const r = await api("/api/people/recognize-sync");
        rsync = r;
        if (!r.running) {
          renderSync();
          await loadHome();
          toast(r.error ? `Not synced: ${r.error}` : "Names synced to Nextcloud Photos.");
          return;
        }
      }
    } catch {
      /* a transient read: stop polling, the section shows last known state */
    } finally {
      syncPolling = false;
    }
  }

  function status(d) {
    const s = d.scan;
    const left = s.total - s.done;
    if (left > 0) return `Looked for faces in ${fmt(s.done)} of ${plural(s.total, "photo", "photos")}. Groups are rebuilt as it goes, so they will grow.`;
    return `Looked for faces in all ${plural(s.total, "photo", "photos")}. ${plural(d.unnamed, "face has", "faces have")} no name.`;
  }

  function renderHome() {
    const d = home.data;
    const root = $("people");
    const line = el("p", "people-status", status(d));
    const parts = [line];
    if (d.people.length) {
      const sec = el("section", "people-section");
      sec.append(el("h3", null, "Named"));
      const ul = el("ul", "people-grid");
      for (const p of d.people) ul.append(personTile(p));
      sec.append(ul);
      parts.push(sec);
    }
    const sec = el("section", "people-section");
    sec.append(el("h3", null, home.total ? `Who is this? ${fmt(home.total)}` : "Who is this?"));
    if (!home.groups.length) {
      sec.append(el("p", "people-status", d.scan.done < d.scan.total
        ? "No group of five or more alike yet. The first ones appear after a few thousand photos."
        : "Every group is named or ignored."));
    }
    const ul = el("ul", "face-groups");
    for (const g of home.groups) ul.append(groupRow(g));
    sec.append(ul);
    if (home.groups.length < home.total) {
      const more = button("btn-secondary", "Show more groups", () => act(more, moreGroups));
      sec.append(more);
    }
    const ig = d.ignored;
    if (ig.yours + ig.matched) {
      const back = button("btn-text", "Bring back ignored groups", () => act(back, async () => {
        const r = await api("/api/people/unignore", {});
        toast(`${plural(r.faces, "face", "faces")} will be grouped again once the scan is running.`);
        await loadHome();
      }));
      sec.append(el("p", "people-status", `${plural(ig.yours, "face", "faces")} ignored by you${ig.matched ? `, and ${fmt(ig.matched)} more that closely match them` : ""}.`), back);
    }
    parts.push(sec);
    root.replaceChildren(nameOptions(), ...parts);
  }

  async function moreGroups() {
    const page = await api(`/api/people/groups?limit=${GROUPS}&offset=${home.groups.length}`);
    const have = new Set(home.groups.map((g) => g.id));
    home.groups.push(...page.groups.filter((g) => !have.has(g.id)));
    home.total = page.total;
    renderHome();
  }

  function nameOptions() {
    const dl = el("datalist");
    dl.id = "people-names";
    for (const p of home.data ? home.data.people : []) {
      const o = el("option");
      o.value = p.name;
      dl.append(o);
    }
    return dl;
  }

  function personTile(p) {
    const li = el("li", "person");
    const b = el("button", "person-hit");
    b.type = "button";
    const pic = el("span", "face-pic");
    pic.append(el("span", "fallback", p.name.slice(0, 1).toUpperCase()));
    if (p.cover) pic.append(faceImg(p.cover));
    b.append(pic, el("strong", "person-name", p.name), el("span", "person-meta", plural(p.pictures, "photo", "photos")));
    if (p.guesses) b.append(el("span", "person-check", `${fmt(p.guesses)} to check`));
    b.addEventListener("click", () => openList(p.guesses ? "guess" : "person", p.id, p.name));
    li.append(b);
    return li;
  }

  // Naming: a form, so Enter saves. Sends the very faces the page showed, so a
  // group rebuilt meanwhile changes nothing; `getExcept` gives those left out.
  function nameForm(getFaces, label, getExcept) {
    const form = el("form", "name-form");
    const input = el("input", "name-input");
    input.type = "text";
    input.maxLength = 60;
    input.placeholder = "Name";
    input.autocomplete = "off";
    input.setAttribute("list", "people-names");
    input.setAttribute("aria-label", label);
    const save = el("button", "btn btn-primary", "Save name");
    save.type = "submit";
    form.append(input, save);
    form.addEventListener("submit", (e) => {
      e.preventDefault();
      if (!input.value.trim()) { input.focus(); return; }
      act(save, async () => {
        const r = await api("/api/people/name", { faces: getFaces(), name: input.value, except: getExcept() });
        toast(r.new ? `${r.name}: ${plural(r.faces, "face", "faces")} named.` : `Added ${plural(r.faces, "face", "faces")} to ${r.name}.`);
        list = null;
        await loadHome();
        $("people").querySelector(".name-input")?.focus();
        refreshSummary();
      });
    });
    return form;
  }

  function ignoreButton(getFaces) {
    const b = button("btn-text", "Ignore", () => act(b, async () => {
      const r = await api("/api/people/ignore", { faces: getFaces() });
      toast(`Ignored ${plural(r.faces, "face", "faces")}. No photo is changed.`);
      list = null;
      await loadHome();
      refreshSummary();
    }));
    b.title = "A stranger, a poster or not a face: do not show this group again";
    return b;
  }

  const groupWhat = (g) => `${plural(g.faces, "face", "faces")} in ${plural(g.pictures, "photo", "photos")}`;

  // Six faces, most typical to least. Tapping one leaves it out of the name.
  function groupRow(g) {
    const li = el("li", "face-group");
    const strip = el("div", "face-strip");
    const what = groupWhat(g);
    const out = new Set();
    const note = el("span", "people-out");
    note.setAttribute("role", "status");
    for (const id of g.covers) {
      const pic = el("button", "face-pic face-toggle");
      pic.type = "button";
      pic.setAttribute("aria-label", "Not the same person: leave this face out");
      pic.setAttribute("aria-pressed", "false");
      pic.append(faceImg(id));
      pic.addEventListener("click", () => {
        if (!out.delete(id)) out.add(id);
        pic.setAttribute("aria-pressed", String(out.has(id)));
        note.textContent = out.size ? `${fmt(out.size)} left out` : "";
      });
      strip.append(pic);
    }
    const side = el("div", "face-group-side");
    const row = el("div", "face-group-meta");
    const all = button("btn-text", "See all", () => openList("group", g.id, what, g, out));
    row.append(el("span", null, what), all, ignoreButton(() => g.ids), note);
    side.append(row, nameForm(() => g.ids, `Name for ${what}`, () => [...out]));
    li.append(strip, side);
    return li;
  }

  // A whole group that is probably one person: one question.
  function likelyRow(g, l) {
    const li = el("li", "face-group");
    const strip = el("div", "face-strip");
    for (const id of g.covers) {
      const pic = el("span", "face-pic");
      pic.append(faceImg(id));
      strip.append(pic);
    }
    const what = groupWhat(g);
    const side = el("div", "face-group-side");
    const row = el("div", "face-group-meta");
    row.append(el("span", null, `${what}. All ${l.title}?`), button("btn-text", "See all", () => openList("group", g.id, what, g)));
    const bar = el("div", "people-actions");
    const no = button("btn-secondary", "No, someone else", () => act(no, () => answerAll(g.ids, l, false)));
    const yes = button("btn-primary", `Yes, all ${l.title}`, () => act(yes, () => answerAll(g.ids, l, true)));
    bar.append(yes, no);
    side.append(row, bar);
    li.append(strip, side);
    return li;
  }

  async function answerAll(ids, l, yes) {
    let done = 0;
    for (let i = 0; i < ids.length; i += 500) {
      done += (await api("/api/people/answer", { ids: ids.slice(i, i + 500), person: l.id, yes })).updated;
    }
    toast(yes ? `${plural(done, "face", "faces")} named ${l.title}.` : `Not ${l.title}. They will not be suggested for ${l.title} again.`);
    refreshSummary();
    await loadList(true);
  }

  // ---------------------------------------------------------------- list ---
  function openList(kind, id, title, group, out) {
    list = {
      kind, id, title, faces: [], total: 0, picked: new Set(out || []), anchor: null, likely: [],
      ids: group ? group.ids : [], face: group ? group.ids[0] : 0,  // `face` finds the group again after a rebuild
    };
    review = null;
    window.scrollTo({ top: 0 });
    loadList(true);
  }

  async function loadList(fresh) {
    const mine = ++gen;
    const l = list;
    try {
      const [page, likely] = await Promise.all([
        api(`/api/people/faces?kind=${l.kind}&id=${l.id}&face=${l.face}&limit=${FACES}&offset=${fresh ? 0 : l.faces.length}`),
        l.kind === "guess" && fresh ? api(`/api/people/likely?id=${l.id}`) : null,
      ]);
      if (mine !== gen || l !== list) return;
      if (likely) l.likely = likely.groups;
      if (l.kind === "group" && fresh) { l.id = page.id; l.ids = page.ids; l.title = plural(page.total, "face", "faces"); }
      const have = new Set(fresh ? [] : l.faces.map((f) => f.id));
      l.faces = fresh ? page.faces : [...l.faces, ...page.faces.filter((f) => !have.has(f.id))];
      l.total = page.total;
      renderList();
    } catch (err) {
      if (mine === gen) toast(`Could not load faces: ${err.message}`);
    }
  }

  // Page the whole list in one go (the server caps a request at PAGE_MAX), so
  // the owner reviews everything without tapping "Show more" by the chunk.
  async function loadAll() {
    const mine = ++gen;
    const l = list;
    try {
      while (l.faces.length < l.total) {
        const page = await api(`/api/people/faces?kind=${l.kind}&id=${l.id}&face=${l.face}&limit=${FACES}&offset=${l.faces.length}`);
        if (mine !== gen || l !== list) return;
        const have = new Set(l.faces.map((f) => f.id));
        l.faces = [...l.faces, ...page.faces.filter((f) => !have.has(f.id))];
        l.total = page.total;
        if (!page.faces.length) break;  // guard against a never-shrinking tail
      }
      if (mine === gen && l === list) renderList();
    } catch (err) {
      if (mine === gen) toast(`Could not load faces: ${err.message}`);
    }
  }

  const HELP = {
    group: "The least alike come first, so look hardest here. Tap any that are someone else, then save a name for the rest, including those further down.",
    person: "Every face you have named. Tap any that are wrong, then press Not them.",
    guess: "Faces that look like them, surest first; close calls between two people come last. Nothing is named until you say so.",
  };

  function renderList() {
    const l = list;
    const root = $("people");
    const head = el("div", "people-head");
    const back = button("btn-secondary", "Back to People", () => { list = null; loadHome(); });
    const h = el("h3", null, l.title);
    head.append(back, h);
    const parts = [nameOptions(), head];
    if (l.kind !== "group") parts.push(personBar(l));
    parts.push(el("p", "people-status", HELP[l.kind]));
    if (l.kind === "group") {
      const bar = el("div", "people-actions");
      bar.append(nameForm(() => l.ids, "Name for this group", () => [...l.picked]), ignoreButton(() => l.ids),
        button("btn-text", "Review photos to delete", () => openReview(l)));
      parts.push(bar);
    }
    if (l.likely.length) {
      const sec = el("section", "people-section");
      sec.append(el("h3", null, "Whole groups that look like them"));
      const ul = el("ul", "face-groups");
      for (const g of l.likely) ul.append(likelyRow(g, l));
      sec.append(ul);
      parts.push(sec);
    }
    if (!l.faces.length && !l.likely.length) parts.push(el("p", "people-status", l.kind === "guess" ? "Nothing left to check." : "No faces here."));
    const ul = el("ul", "grid face-grid");
    l.faces.forEach((f, i) => ul.append(faceTile(f, i)));
    parts.push(ul);
    if (l.faces.length < l.total) {
      const more = button("btn-secondary", `Show more (${fmt(l.total - l.faces.length)} left)`, () => act(more, () => loadList(false)));
      parts.push(more);
      const all = button("btn-text", `Show all ${fmt(l.total)}`, () => act(all, loadAll));
      parts.push(all);
    }
    const bar = el("div", "people-pickbar");
    bar.id = "people-pickbar";
    parts.push(bar);
    root.replaceChildren(...parts);
    renderPicks();
  }

  function personBar(l) {
    const bar = el("div", "people-actions");
    const seg = el("div", "seg");
    seg.setAttribute("role", "group");
    seg.setAttribute("aria-label", "Which faces");
    for (const [kind, text] of [["guess", "To check"], ["person", "Named"]]) {
      const b = el("button", null, text);
      b.type = "button";
      b.setAttribute("aria-pressed", String(l.kind === kind));
      b.addEventListener("click", () => openList(kind, l.id, l.title));
      seg.append(b);
    }
    const rename = button("btn-text", "Rename", () => openRename(l));
    const remove = button("btn-text", "Remove person", () => {
      $("person-remove-name").textContent = l.title;
      $("person-remove").showModal();
    });
    const merge = button("btn-text", "Merge into\u2026", () => openMerge(l));
    merge.hidden = !home.data || home.data.people.length < 2;
    bar.append(seg, merge, button("btn-text", "Review photos to delete", () => openReview({ ...l, kind: "person" })), rename, remove);
    return bar;
  }

  function faceTile(f, i) {
    const li = el("li", "tile");
    li.dataset.face = f.id;
    const hit = el("button", "tile-hit");
    hit.type = "button";
    const when = f.year ? ` from ${f.year}` : "";
    hit.setAttribute("aria-label", `Face${when}${f.alt ? `, could also be ${f.alt}` : ""}. Select`);
    hit.append(faceImg(f.id), el("span", "scrim"));
    const year = f.year ? String(f.year) : "";
    const text = f.twice ? "twice in photo" : list.kind === "guess" && f.alt ? `or ${f.alt}?` : year;
    hit.append(el("span", "badge", text));
    const check = el("span", "check");
    check.innerHTML = CHECK_SVG;
    hit.append(check);
    hit.addEventListener("click", (e) => pick(i, e.shiftKey));
    const open = el("button", "tile-open");
    open.type = "button";
    open.setAttribute("aria-label", "See the whole photo");
    open.innerHTML = ZOOM_SVG;
    open.addEventListener("click", () => viewPhoto(f.file_id, f));
    li.append(hit, open);
    mark(li, list.picked.has(f.id));
    return li;
  }

  // The whole photo with a box on every face found: tap one to say who it is,
  // or draw one the scan missed. Boxes are shares of the picture.
  const view = { file: 0, faces: [], on: null, drawn: null, drawing: false, from: null, changed: false };
  const place = (node, b) => { for (const [side, v] of [["left", b.x], ["top", b.y], ["width", b.w], ["height", b.h]]) node.style[side] = `${100 * v}%`; };
  const NOTE = "Tap a face to say who it is.";

  async function viewPhoto(fileId, box) {
    Object.assign(view, { file: fileId, faces: [], on: box ? box.id : null, drawn: null, drawing: false, changed: false });
    $("face-view-img").src = `/view/${fileId}`;
    renderView();
    $("face-view").showModal();
    await loadView();
  }

  async function loadView() {
    const file = view.file;
    try {
      const r = await api(`/api/people/photo/${file}`);
      if (file !== view.file) return;
      view.faces = r.faces;
      renderView();
    } catch (err) { toast(`Could not load the faces: ${err.message}`); }
  }

  const current = () => view.faces.find((f) => f.id === view.on) || null;

  function renderView() {
    const boxes = [];
    for (const f of view.faces) {
      const b = el("button", `face-box${f.id === view.on ? " on" : ""}`);
      b.type = "button";
      const who = f.name || (f.ignored ? "ignored" : "");
      b.setAttribute("aria-label", `Face: ${who || "no name"}`);
      b.setAttribute("aria-pressed", String(f.id === view.on));
      place(b, f);
      if (who) b.append(el("span", "face-label", who));
      b.addEventListener("click", () => { Object.assign(view, { on: f.id, drawn: null }); renderView(); });
      boxes.push(b);
    }
    if (view.drawn) { const b = el("span", "face-box"); place(b, view.drawn); boxes.push(b); }
    $("face-view-boxes").replaceChildren(...boxes);
    $("face-view-pic").classList.toggle("drawing", view.drawing);
    const f = current();
    const n = view.faces.length;
    $("face-view-note").textContent = view.drawing ? "Drag a box around the face."
      : view.drawn ? "Who is this? It will count for their photos, but suggestions do not learn from it."
      : f ? (f.name ? `This is ${f.name}. Save another name to change it.` : f.guess ? `No name yet. Looks like ${f.guess}.` : "No name yet.")
      : n ? `${plural(n, "face", "faces")} found. ${NOTE}` : "No face found here yet.";
    $("face-view-form").hidden = view.drawing || !(f || view.drawn);
    $("face-view-not").hidden = !(f && f.person) || view.drawing;
    if (f && f.person) $("face-view-not").textContent = `Not ${f.name}`;
    $("face-view-draw").hidden = false;
    $("face-view-draw").textContent = view.drawing ? "Cancel" : "Add a missed face";
  }

  async function saveFace(e) {
    e.preventDefault();
    const name = $("face-view-name").value;
    if (!name.trim()) { $("face-view-name").focus(); return; }
    const save = $("face-view-save");
    save.disabled = true;
    try {
      const r = view.drawn ? await api("/api/people/draw", { file: view.file, ...view.drawn, name })
        : await api("/api/people/face", { face: view.on, name });
      toast(`${r.name}: saved.`);
      Object.assign(view, { drawn: null, changed: true, on: view.drawn ? r.face : view.on });
      $("face-view-name").value = "";
      await loadView();
    } catch (err) { toast(err.message); } finally { save.disabled = false; }
  }

  async function notThisFace() {
    const f = current();
    const b = $("face-view-not");
    b.disabled = true;
    try {
      await api("/api/people/answer", { ids: [f.id], person: f.person, yes: false });
      toast(`Not ${f.name}.`);
      view.changed = true;
      await loadView();
    } catch (err) { toast(err.message); } finally { b.disabled = false; }
  }

  function drawStart(e) {
    if (!view.drawing || e.target.closest("button")) return;
    e.preventDefault();
    const r = $("face-view-img").getBoundingClientRect();
    view.from = { x: (e.clientX - r.left) / r.width, y: (e.clientY - r.top) / r.height };
    $("face-view-pic").setPointerCapture(e.pointerId);
  }
  function drawMove(e) {
    if (!view.from) return;
    const r = $("face-view-img").getBoundingClientRect();
    const clamp = (v) => Math.min(1, Math.max(0, v));
    const a = { x: clamp(view.from.x), y: clamp(view.from.y) };
    const z = { x: clamp((e.clientX - r.left) / r.width), y: clamp((e.clientY - r.top) / r.height) };
    view.drawn = { x: Math.min(a.x, z.x), y: Math.min(a.y, z.y), w: Math.abs(a.x - z.x), h: Math.abs(a.y - z.y) };
    renderView();
  }
  function drawEnd() {
    if (!view.from) return;
    view.from = null;
    const d = view.drawn;
    if (!d || d.w < 0.005 || d.h < 0.005) { view.drawn = null; return; }
    Object.assign(view, { drawing: false, on: null });
    renderView();
    $("face-view-name").focus();
  }

  // A name changed in the photo: redraw what is underneath, keeping the selection.
  async function closeView() {
    $("face-view-img").removeAttribute("src");
    $("face-view-name").value = "";
    if (!view.changed) return;
    view.changed = false;
    refreshSummary();
    try { home.data = await api("/api/people"); } catch { /* the names list is a convenience */ }
    if (review) await loadReview(); else if (list) await loadList(true); else await loadHome();
  }

  // ---------------------------------------------------------------- merge ---
  let mergeFrom = null;
  function openMerge(l) {
    mergeFrom = l;
    $("person-merge-name").textContent = l.title;
    const sel = $("person-merge-into");
    sel.replaceChildren(...home.data.people.filter((p) => p.id !== l.id).map((p) => {
      const o = el("option", null, `${p.name} (${plural(p.pictures, "photo", "photos")})`);
      o.value = p.id;
      return o;
    }));
    $("person-merge").showModal();
    checkMerge();
  }

  async function checkMerge() {
    const into = Number($("person-merge-into").value);
    const msg = $("person-merge-msg");
    msg.textContent = "";
    try {
      const r = await api(`/api/people/merge-check?person=${mergeFrom.id}&into=${into}`);
      if (into !== Number($("person-merge-into").value)) return;
      msg.textContent = r.both ? `Both are named in ${plural(r.both, "photo", "photos")}, so they may be two people. This cannot be undone.`
        : "They are never in a photo together. This cannot be undone.";
    } catch (err) { msg.textContent = err.message; }
  }

  async function saveMerge() {
    const btn = $("person-merge-ok");
    btn.disabled = true;
    try {
      const r = await api("/api/people/merge", { person: mergeFrom.id, into: Number($("person-merge-into").value) });
      toast(`Merged: ${plural(r.faces, "face", "faces")} added to ${r.name}.`);
      $("person-merge").close();
      list = null;
      await loadHome();
    } catch (err) { $("person-merge-msg").textContent = err.message; } finally { btn.disabled = false; }
  }

  function mark(li, on) {
    li.classList.toggle("selected", on);
    li.querySelector(".tile-hit").setAttribute("aria-pressed", String(on));
  }

  function pick(i, shift) {
    const l = list;
    const on = !l.picked.has(l.faces[i].id);
    const [a, b] = shift && l.anchor !== null ? [Math.min(l.anchor, i), Math.max(l.anchor, i)] : [i, i];
    for (let k = a; k <= b; k++) { if (on) l.picked.add(l.faces[k].id); else l.picked.delete(l.faces[k].id); }
    l.anchor = i;
    renderPicks();
  }

  // The close calls are never swept up by a bulk select: two people who look
  // alike is the one mistake this page exists to avoid.
  const isClear = (f) => !f.alt && f.sim >= CLEAR;
  function pickClear() {
    for (const f of list.faces) if (isClear(f)) list.picked.add(f.id);
    renderPicks();
  }

  function renderPicks() {
    const l = list;
    for (const li of $("people").querySelectorAll("li.tile")) mark(li, l.picked.has(Number(li.dataset.face)));
    const n = l.picked.size;
    const bar = $("people-pickbar");
    const parts = [el("span", "people-picked", n ? `${fmt(n)} selected` : "None selected")];
    if (l.kind === "guess") {
      // with few people named there is nobody to be a close call with
      const clear = home.data && home.data.people.length >= BULK_PEOPLE ? l.faces.filter(isClear).length : 0;
      if (clear) parts.push(button("btn-text", `Select the ${fmt(clear)} clear ones shown`, pickClear));
    }
    if (n) parts.push(button("btn-text", "Clear", () => { l.picked.clear(); l.anchor = null; renderPicks(); }));
    if (l.kind !== "group") {
      const no = button("btn-secondary", "Not them", () => act(no, () => send(false)));
      no.disabled = !n;
      parts.push(no);
    }
    if (l.kind === "guess") {
      const yes = button("btn-primary", `Yes, ${l.title}`, () => act(yes, () => send(true)));
      yes.disabled = !n;
      parts.push(yes);
    }
    if (l.kind === "group" && n) parts.push(el("span", "people-picked", "left out when you save the name"));
    bar.replaceChildren(...parts);
    announce(n ? `${n} selected` : "");
  }

  async function send(yes) {
    const l = list;
    const ids = [...l.picked];
    let done = 0;
    for (let i = 0; i < ids.length; i += 500) {
      done += (await api("/api/people/answer", { ids: ids.slice(i, i + 500), person: l.id, yes })).updated;
    }
    toast(yes ? `${plural(done, "face", "faces")} named ${l.title}.` : `Took ${plural(done, "face", "faces")} off ${l.title}.`);
    l.picked.clear();
    l.anchor = null;
    await loadList(true);
  }

  // -------------------------------------------------------- photo review ---
  // Whole photos, since a side-on or tiny face can be missed: the owner looks,
  // then chooses. Nothing starts selected, and no bulk button reaches a photo
  // with someone named in it or one that was kept. The server checks that again.
  const BUCKETS = [
    ["solo", "No other face found", "Select all"],
    ["others", "Other faces too, nobody you have named", "Select all"],
    ["named", "With someone you named, or kept", null],
  ];

  async function openReview(l) {
    review = { kind: l.kind, id: l.id, face: l.face || 0, title: l.title, back: l, photos: [], picked: new Set(), bulk: new Set(), shown: {} };
    list = null;
    window.scrollTo({ top: 0 });
    await loadReview();
  }

  async function loadReview() {
    const mine = ++gen;
    const r = review;
    try {
      const page = await api(`/api/people/photos?kind=${r.kind}&id=${r.id}&face=${r.face}`);
      if (mine !== gen || r !== review) return;
      r.id = page.id;
      r.photos = page.photos;
      const have = new Set(r.photos.map((p) => p.id));
      for (const s of [r.picked, r.bulk]) for (const i of [...s]) if (!have.has(i)) s.delete(i);
      renderReview();
    } catch (err) {
      if (mine === gen) toast(`Could not load the photos: ${err.message}`);
    }
  }

  function renderReview() {
    const r = review;
    const head = el("div", "people-head");
    const b = r.back;
    head.append(button("btn-secondary", "Back", () => openList(b.kind, b.id, b.title, b.ids && b.ids.length ? { ids: b.ids } : null)),
      el("h3", null, `Photos of ${r.kind === "person" ? r.title : "this group"}: ${fmt(r.photos.length)}`));
    const parts = [nameOptions(), head, el("p", "people-status", "Choose the photos to delete. They go to Deleted files in Nextcloud, where you can restore them until that is emptied. A face the scan missed will not be counted, so look before you delete.")];
    for (const [key, title, all] of BUCKETS) {
      const of = r.photos.filter((p) => p.bucket === key);
      if (!of.length) continue;
      const sec = el("section", "people-section");
      const bar = el("div", "people-actions");
      bar.append(el("h3", null, `${title}: ${fmt(of.length)}`));
      if (all) bar.append(button("btn-secondary", `${all} ${fmt(of.length)}`, () => {
        for (const p of of) if (!r.picked.has(p.id)) { r.picked.add(p.id); r.bulk.add(p.id); }
        renderReviewPicks();
      }));
      sec.append(bar);
      const ul = el("ul", "grid face-grid photo-grid");
      const n = r.shown[key] || PHOTOS;
      for (const p of of.slice(0, n)) ul.append(photoTile(p));
      sec.append(ul);
      if (of.length > n) sec.append(button("btn-secondary", `Show more (${fmt(of.length - n)} left)`, () => { r.shown[key] = n + PHOTOS; renderReview(); }));
      parts.push(sec);
    }
    if (!r.photos.length) parts.push(el("p", "people-status", "No photos here."));
    const bar = el("div", "people-pickbar");
    bar.id = "people-pickbar";
    parts.push(bar);
    $("people").replaceChildren(...parts);
    renderReviewPicks();
  }

  function photoTile(p) {
    const li = el("li", "tile");
    li.dataset.photo = p.id;
    const hit = el("button", "tile-hit");
    hit.type = "button";
    const who = p.names.length ? `with ${p.names.join(", ")}` : p.kept ? "kept" : p.others ? plural(p.others, "other face", "other faces") : p.year ? String(p.year) : "";
    hit.setAttribute("aria-label", `Photo${p.year ? ` from ${p.year}` : ""}${who ? `, ${who}` : ""}. Select to delete`);
    const img = el("img");
    img.loading = "lazy";
    img.decoding = "async";
    img.alt = "";
    img.src = `/thumb/${p.id}`;
    const check = el("span", "check");
    check.innerHTML = CHECK_SVG;
    hit.append(img, el("span", "scrim"), el("span", "badge", who), check);
    hit.addEventListener("click", () => {
      const r = review;
      if (r.picked.delete(p.id)) r.bulk.delete(p.id); else r.picked.add(p.id);
      renderReviewPicks();
    });
    const open = el("button", "tile-open");
    open.type = "button";
    open.setAttribute("aria-label", "See the whole photo");
    open.innerHTML = ZOOM_SVG;
    open.addEventListener("click", () => viewPhoto(p.id, null));
    li.append(hit, open);
    return li;
  }

  function renderReviewPicks() {
    const r = review;
    for (const li of $("people").querySelectorAll("li.tile")) mark(li, r.picked.has(Number(li.dataset.photo)));
    const n = r.picked.size;
    const parts = [el("span", "people-picked", n ? `${fmt(n)} selected` : "None selected")];
    if (n) parts.push(button("btn-text", "Clear", () => { r.picked.clear(); r.bulk.clear(); renderReviewPicks(); }));
    const del = button("btn-danger", n ? `Delete ${plural(n, "photo", "photos")}` : "Delete", askDeletePhotos);
    del.disabled = !n;
    parts.push(del);
    $("people-pickbar").replaceChildren(...parts);
    announce(n ? `${n} selected` : "");
  }

  function askDeletePhotos() {
    const r = review;
    const n = (key) => r.photos.filter((p) => p.bucket === key && r.picked.has(p.id)).length;
    $("people-delete-title").textContent = `Delete ${plural(r.picked.size, "photo", "photos")}?`;
    const lines = [[n("solo"), "with no other face found"], [n("others"), "with other faces, nobody you have named"], [n("named"), "with someone you named, or kept"]];
    $("people-delete-list").replaceChildren(...lines.filter(([k]) => k).map(([k, t]) => el("li", null, `${fmt(k)} ${t}`)));
    $("people-delete").showModal();
  }

  async function deletePhotos() {
    const r = review;
    const ok = $("people-delete-ok");
    ok.disabled = true;
    const ids = [...r.picked];
    const sum = { done: 0, failed: 0, skipped: 0 };
    try {
      for (let i = 0; i < ids.length; i += 50) {  // small batches: a count that moves
        ok.textContent = `Deleting ${fmt(i)} of ${fmt(ids.length)}`;
        const part = ids.slice(i, i + 50);
        const res = await api("/api/people/delete", {
          kind: r.kind, id: r.id, face: r.face, ids: part, bulk: part.filter((x) => r.bulk.has(x)),
        });
        sum.done += res.deleted + res.gone;
        sum.failed += res.failed;
        sum.skipped += res.skipped;
        if (res.failed) break;
      }
      toast(`${plural(sum.done, "photo", "photos")} moved to Deleted files.${sum.skipped ? ` ${fmt(sum.skipped)} skipped: they changed.` : ""}${sum.failed ? " Some could not be deleted; stopped there." : ""}`);
    } catch (err) {
      toast(`${fmt(sum.done)} deleted, then stopped: ${err.message}`);
      if (err.code === "NEXTCLOUD_NOT_CONFIGURED") openNextcloud();
    } finally {
      ok.disabled = false;
      ok.textContent = "Move to Deleted files";
      $("people-delete").close();
    }
    r.picked.clear();
    r.bulk.clear();
    refreshSummary();
    await loadReview();
  }

  // -------------------------------------------------------------- dialogs ---
  function openRename(l) {
    $("person-rename-msg").textContent = "";
    $("person-rename-input").value = l.title;
    $("person-rename").showModal();
    $("person-rename-input").select();
  }

  async function saveRename() {
    const btn = $("person-rename-ok");
    btn.disabled = true;
    try {
      const r = await api("/api/people/rename", { person: list.id, name: $("person-rename-input").value });
      list.title = r.name;
      $("person-rename").close();
      renderList();
    } catch (err) {
      $("person-rename-msg").textContent = err.message;
    } finally {
      btn.disabled = false;
    }
  }

  async function removePerson() {
    const btn = $("person-remove-ok");
    await act(btn, async () => {
      const r = await api("/api/people/remove", { person: list.id });
      toast(`Removed. ${plural(r.faces, "face goes", "faces go")} back to the unnamed and will be grouped again.`);
      list = null;
      await loadHome();
      refreshSummary();
    });
    $("person-remove").close();
  }

  function boot() {
    $("person-rename-cancel").addEventListener("click", () => $("person-rename").close());
    $("person-rename-form").addEventListener("submit", (e) => { e.preventDefault(); saveRename(); });
    $("person-remove-cancel").addEventListener("click", () => $("person-remove").close());
    $("person-remove-ok").addEventListener("click", removePerson);
    $("people-delete-cancel").addEventListener("click", () => $("people-delete").close());
    $("people-delete-ok").addEventListener("click", deletePhotos);
    $("face-view-close").addEventListener("click", () => $("face-view").close());
    $("face-view").addEventListener("close", closeView);
    $("face-view-form").addEventListener("submit", saveFace);
    $("face-view-not").addEventListener("click", notThisFace);
    $("face-view-draw").addEventListener("click", () => { Object.assign(view, { drawing: !view.drawing, drawn: null, from: null }); renderView(); });
    const pic = $("face-view-pic");
    pic.addEventListener("pointerdown", drawStart);
    pic.addEventListener("pointermove", drawMove);
    pic.addEventListener("pointerup", drawEnd);
    pic.addEventListener("pointercancel", () => { Object.assign(view, { from: null, drawn: null }); renderView(); });
    $("person-merge-cancel").addEventListener("click", () => $("person-merge").close());
    $("person-merge-into").addEventListener("change", checkMerge);
    $("person-merge-ok").addEventListener("click", saveMerge);
    for (const d of ["person-rename", "person-remove", "person-merge", "people-delete"]) closeOnBackdrop($(d));
  }

  return {
    boot,
    open() { $("people").hidden = false; list = null; review = null; loadHome(); },
    close() { gen += 1; list = null; review = null; $("people").hidden = true; $("people").replaceChildren(); },
  };
})();

document.addEventListener("DOMContentLoaded", People.boot);
