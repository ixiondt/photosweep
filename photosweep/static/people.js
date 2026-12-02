"use strict";
// The People tab: groups of look-alike faces to name, the people named so far,
// and the faces the machine thinks are theirs. Uses api, toast, announce, fmt
// and $ from app.js. The server never names a face by itself; every name here
// is the owner's click.

const People = (() => {
  const GROUPS = 24;
  const FACES = 120;
  const home = { data: null, groups: [], total: 0, loading: false };
  // the open list: kind is group, person or guess; picked holds face ids
  let list = null;
  let gen = 0;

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
    } catch (err) {
      if (mine === gen) toast(`Could not load People: ${err.message}`);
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
    const back = button("btn-text", "Bring back ignored groups", () => act(back, async () => {
      const r = await api("/api/people/unignore", {});
      toast(r.faces ? `${plural(r.faces, "face", "faces")} will be grouped again within a few minutes.` : "Nothing is ignored.");
    }));
    sec.append(back);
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

  // Naming: a form, so Enter saves. `getExcept` gives the faces left out.
  function nameForm(groupId, label, getExcept) {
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
        const r = await api("/api/people/name", { group: groupId, name: input.value, except: getExcept() });
        toast(r.new ? `${r.name}: ${plural(r.faces, "face", "faces")} named.` : `Added ${plural(r.faces, "face", "faces")} to ${r.name}.`);
        list = null;
        await loadHome();
        $("people").querySelector(".name-input")?.focus();
        refreshSummary();
      });
    });
    return form;
  }

  function ignoreButton(groupId) {
    const b = button("btn-text", "Ignore", () => act(b, async () => {
      const r = await api("/api/people/ignore", { group: groupId });
      toast(`Ignored ${plural(r.faces, "face", "faces")}. No photo is changed.`);
      list = null;
      await loadHome();
      refreshSummary();
    }));
    b.title = "A stranger, a poster or not a face: do not show this group again";
    return b;
  }

  function groupRow(g) {
    const li = el("li", "face-group");
    const strip = el("button", "face-strip");
    strip.type = "button";
    const what = `${plural(g.faces, "face", "faces")} in ${plural(g.pictures, "photo", "photos")}`;
    strip.setAttribute("aria-label", `See all ${what}`);
    for (const id of g.covers) {
      const pic = el("span", "face-pic");
      pic.append(faceImg(id));
      strip.append(pic);
    }
    strip.addEventListener("click", () => openList("group", g.id, what));
    const side = el("div", "face-group-side");
    const row = el("div", "face-group-meta");
    const all = button("btn-text", "See all", () => openList("group", g.id, what));
    row.append(el("span", null, what), all, ignoreButton(g.id));
    side.append(row, nameForm(g.id, `Name for ${what}`, () => []));
    li.append(strip, side);
    return li;
  }

  // ---------------------------------------------------------------- list ---
  function openList(kind, id, title) {
    list = { kind, id, title, faces: [], total: 0, picked: new Set(), anchor: null };
    window.scrollTo({ top: 0 });
    loadList(true);
  }

  async function loadList(fresh) {
    const mine = ++gen;
    const l = list;
    try {
      const page = await api(`/api/people/faces?kind=${l.kind}&id=${l.id}&limit=${FACES}&offset=${fresh ? 0 : l.faces.length}`);
      if (mine !== gen || l !== list) return;
      const have = new Set(fresh ? [] : l.faces.map((f) => f.id));
      l.faces = fresh ? page.faces : [...l.faces, ...page.faces.filter((f) => !have.has(f.id))];
      l.total = page.total;
      renderList();
    } catch (err) {
      if (mine === gen) toast(`Could not load faces: ${err.message}`);
    }
  }

  const HELP = {
    group: "The last ones are the least alike. Tap any that are someone else, then save a name for the rest.",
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
      bar.append(nameForm(l.id, "Name for this group", () => [...l.picked]), ignoreButton(l.id));
      parts.push(bar);
    }
    if (!l.faces.length) parts.push(el("p", "people-status", l.kind === "guess" ? "Nothing left to check." : "No faces here."));
    const ul = el("ul", "grid face-grid");
    l.faces.forEach((f, i) => ul.append(faceTile(f, i)));
    parts.push(ul);
    if (l.faces.length < l.total) {
      const more = button("btn-secondary", `Show more (${fmt(l.total - l.faces.length)} left)`, () => act(more, () => loadList(false)));
      parts.push(more);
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
    bar.append(seg, rename, remove);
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
    const text = list.kind === "guess" ? (f.alt ? `or ${f.alt}?` : f.year ? String(f.year) : "") : f.year ? String(f.year) : "";
    hit.append(el("span", "badge", text));
    const check = el("span", "check");
    check.innerHTML = CHECK_SVG;
    hit.append(check);
    hit.addEventListener("click", (e) => pick(i, e.shiftKey));
    const open = el("button", "tile-open");
    open.type = "button";
    open.setAttribute("aria-label", "See the whole photo");
    open.innerHTML = ZOOM_SVG;
    open.addEventListener("click", () => {
      $("face-view-img").src = `/view/${f.file_id}`;
      $("face-view").showModal();
    });
    li.append(hit, open);
    mark(li, list.picked.has(f.id));
    return li;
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
  function pickClear() {
    for (const f of list.faces) if (!f.alt) list.picked.add(f.id);
    renderPicks();
  }

  function renderPicks() {
    const l = list;
    for (const li of $("people").querySelectorAll("li.tile")) mark(li, l.picked.has(Number(li.dataset.face)));
    const n = l.picked.size;
    const bar = $("people-pickbar");
    const parts = [el("span", "people-picked", n ? `${fmt(n)} selected` : "None selected")];
    if (l.kind === "guess") {
      const clear = l.faces.filter((f) => !f.alt).length;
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
    $("face-view-close").addEventListener("click", () => $("face-view").close());
    $("face-view").addEventListener("close", () => $("face-view-img").removeAttribute("src"));
    for (const d of ["person-rename", "person-remove", "face-view"]) closeOnBackdrop($(d));
  }

  return {
    boot,
    open() { $("people").hidden = false; list = null; loadHome(); },
    close() { gen += 1; list = null; $("people").hidden = true; $("people").replaceChildren(); },
  };
})();

document.addEventListener("DOMContentLoaded", People.boot);
