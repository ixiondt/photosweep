"use strict";
// The Copies view of the Videos tab: groups of one clip kept more than once
// (vidcopies.py). videos.js owns the grid, the selection and the player; this
// turns the server's groups into its flat list and draws each group's heading.
// Uses fmt and fmtBytes from app.js.

const VCopies = (() => {
  const GROUPS = 40;

  // One flat list, each group's best copy first, then its extras, then any
  // it holds that were kept. `role` says which; only an "extra" is selectable.
  function flatten(groups, first) {
    const out = [];
    groups.forEach((g, n) => {
      const group = first + n;
      const free = g.extras.reduce((a, x) => a + x.size, 0);
      const meta = { group, copies: 1 + g.extras.length + g.kept.length, free };
      out.push({ ...g.best, role: "best", ...meta });
      for (const x of g.extras) out.push({ ...x, role: "extra", ...meta });
      for (const x of g.kept) out.push({ ...x, role: "kept", ...meta });
    });
    return out;
  }

  function head(item, secs) {
    const li = document.createElement("li");
    li.className = "vgroup-head";
    li.textContent = `${secs(item.duration)} · ${fmt(item.copies)} copies · ${fmtBytes(item.free)} to free`;
    return li;
  }

  function badge(item) {
    return item.role === "best" ? "Best copy" : item.role === "kept" ? "Kept" : null;
  }

  function label(c) {
    return c && c.extras ? `Copies ${fmt(c.extras)}` : "Copies";
  }

  function status(c) {
    if (!c || !c.printing) return "";
    return `Looking for copies: ${fmt(c.printing)} ${c.printing === 1 ? "video" : "videos"} still to compare. More groups appear as they are checked.`;
  }

  return { GROUPS, flatten, head, badge, label, status };
})();
