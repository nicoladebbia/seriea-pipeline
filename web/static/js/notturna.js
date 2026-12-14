/* SerieAI, Notturna: the shared components of the redesigned pages.
 * One global, N. Read docs/redesign/foundation.md for the API.
 *
 * Rules every helper here keeps:
 * - A verdict is the engine's own (ou.bet.status), read and named, never recomputed.
 * - A number with no source is not shown: a missing value renders as empty, never 0.
 * - Times are Italy time (Europe/Rome); ages and countdowns are re-derived on the tick.
 */
(function () {
  "use strict";

  const ROME = "Europe/Rome";
  const N = {};
  window.N = N;

  // ------------------------------------------------------------- basics
  N.$ = (s, r = document) => r.querySelector(s);
  N.$$ = (s, r = document) => [...r.querySelectorAll(s)];
  N.esc = (s) =>
    String(s ?? "").replace(
      /[&<>"']/g,
      (c) =>
        ({
          "&": "&amp;",
          "<": "&lt;",
          ">": "&gt;",
          '"': "&quot;",
          "'": "&#39;",
        })[c],
    );
  N.has = (x) =>
    x !== null &&
    x !== undefined &&
    x !== "" &&
    !(typeof x === "number" && Number.isNaN(x));
  // Write html only when it changed: a re-render that changes nothing keeps the DOM (and the scroll) as it is.
  N.patch = (el, html) => {
    if (el && el._html !== html) {
      el._html = html;
      el.innerHTML = html;
      return true;
    }
    return false;
  };

  // Where things live: every link a shared component draws goes through here.
  N.url = {
    // one page per fixture, before, during and after (web/match_page.py)
    match: (slug) => `/match/${encodeURIComponent(slug)}`,
    club: (name) => `/league/${encodeURIComponent(name)}`,
    player: (team, name) =>
      `/league/${encodeURIComponent(team)}/${encodeURIComponent(name)}`,
    system: () => "/system",
  };

  // ------------------------------------------------------------- time (Italy time)
  const partsCache = new Map();
  function romeParts(t) {
    const fmt =
      partsCache.get("p") ||
      new Intl.DateTimeFormat("en-GB", {
        timeZone: ROME,
        hourCycle: "h23",
        year: "numeric",
        month: "2-digit",
        day: "2-digit",
        hour: "2-digit",
        minute: "2-digit",
        second: "2-digit",
      });
    partsCache.set("p", fmt);
    const o = {};
    for (const p of fmt.formatToParts(new Date(t))) o[p.type] = p.value;
    return {
      y: +o.year,
      mo: +o.month,
      d: +o.day,
      h: +o.hour,
      mi: +o.minute,
      s: +o.second,
    };
  }
  N.time = {
    ROME,
    ms: (iso) => (N.has(iso) ? Date.parse(iso) : NaN),
    // the Rome wall-clock hour of an instant, as a fraction (18.5 = 18:30)
    romeHour: (t) => {
      const p = romeParts(t);
      return p.h + p.mi / 60 + p.s / 3600;
    },
    // the instant of Rome midnight on the day that holds t (DST-safe)
    romeMidnight: (t) => {
      const p = romeParts(t);
      return t - ((p.h * 3600 + p.mi * 60 + p.s) * 1000 + (t % 1000));
    },
    dayKey: (t) => {
      const p = romeParts(t);
      return `${p.y}-${String(p.mo).padStart(2, "0")}-${String(p.d).padStart(2, "0")}`;
    },
    hm: (t) =>
      new Date(t).toLocaleTimeString("en-GB", {
        timeZone: ROME,
        hour: "2-digit",
        minute: "2-digit",
      }),
    day: (t) =>
      new Date(t).toLocaleDateString("en-GB", {
        timeZone: ROME,
        weekday: "short",
        day: "numeric",
        month: "short",
      }),
    dayLong: (t) =>
      new Date(t).toLocaleDateString("en-GB", {
        timeZone: ROME,
        weekday: "long",
        day: "numeric",
        month: "long",
      }),
    weekday: (t) =>
      new Date(t).toLocaleDateString("en-GB", {
        timeZone: ROME,
        weekday: "short",
        day: "numeric",
      }),
    // "CET" or "CEST": named from the instant, never typed
    zone: (t) =>
      (
        new Intl.DateTimeFormat("en-GB", {
          timeZone: ROME,
          timeZoneName: "short",
        })
          .formatToParts(new Date(t))
          .find((p) => p.type === "timeZoneName") || {}
      ).value || "Italy time",
    local: (t) =>
      new Date(t).toLocaleString(undefined, {
        weekday: "short",
        hour: "2-digit",
        minute: "2-digit",
      }),
    // "Today 20:45" / "Fri 11 Dec 20:45"
    when: (t, now = Date.now()) =>
      (N.time.dayKey(t) === N.time.dayKey(now) ? "Today" : N.time.day(t)) +
      " · " +
      N.time.hm(t),
    until: (t, now = Date.now()) => {
      const s = Math.max(0, (t - now) / 1000);
      const d = Math.floor(s / 86400),
        h = Math.floor((s % 86400) / 3600),
        m = Math.floor((s % 3600) / 60);
      if (d) return `${d}d ${h}h`;
      if (h) return `${h}h ${String(m).padStart(2, "0")}m`;
      return `${m}m ${String(Math.floor(s % 60)).padStart(2, "0")}s`;
    },
    age: (t, now = Date.now()) => {
      const h = (now - t) / 3600000;
      if (h < 1 / 60) return "just now";
      if (h < 1) return `${Math.round(h * 60)} min`;
      if (h < 48) return `${Math.round(h)}h`;
      return `${Math.floor(h / 24)} days`;
    },
  };

  // The tick: every [data-until] and [data-age] re-derives its text each second.
  // Text only: the DOM is never rebuilt by the tick.
  N.tick = function () {
    const now = Date.now();
    for (const el of N.$$("[data-until]")) {
      const t = N.time.ms(el.dataset.until);
      if (!Number.isNaN(t)) el.textContent = N.time.until(t, now);
    }
    for (const el of N.$$("[data-age]")) {
      const t = N.time.ms(el.dataset.age);
      if (!Number.isNaN(t)) el.textContent = N.time.age(t, now);
    }
  };
  setInterval(N.tick, 1000);

  // A page's data: fetched, cached, re-rendered every 30 s from the cache (ages,
  // countdowns, "not scanned yet" all re-derive), re-fetched every 60 s while the
  // tab is visible and when it becomes visible again.
  N.live = function ({
    url,
    render,
    onError,
    renderEvery = 30000,
    fetchEvery = 60000,
  }) {
    let data = null,
      inflight = null,
      last = 0;
    async function load() {
      if (inflight) return inflight;
      inflight = (async () => {
        try {
          const r = await fetch(url, {
            headers: { Accept: "application/json" },
          });
          if (!r.ok) throw new Error(`${url} answered ${r.status}`);
          data = await r.json();
          last = Date.now();
          render(data);
          N.tick();
        } catch (e) {
          if (onError) onError(e, data);
        } finally {
          inflight = null;
        }
      })();
      return inflight;
    }
    load();
    setInterval(() => {
      if (data) {
        render(data);
        N.tick();
      }
    }, renderEvery);
    setInterval(() => {
      if (document.visibilityState === "visible") load();
    }, fetchEvery);
    document.addEventListener("visibilitychange", () => {
      if (
        document.visibilityState === "visible" &&
        Date.now() - last > fetchEvery / 2
      )
        load();
    });
    return {
      reload: load,
      get data() {
        return data;
      },
    };
  };

  // ------------------------------------------------------------- formatting
  N.pct = (x, d = 0) => (N.has(x) ? (x * 100).toFixed(d) : "");
  N.signed = (x, d = 1) =>
    N.has(x) ? (x > 0 ? "+" : x < 0 ? "−" : "") + Math.abs(x).toFixed(d) : "";
  N.euro = (x) =>
    N.has(x) ? (x < 0 ? "−" : "") + "€" + Math.abs(x).toFixed(2) : "";
  N.ordinal = (n) =>
    N.has(n)
      ? n +
        (["th", "st", "nd", "rd"][((n % 100) - 20) % 10] ||
          ["th", "st", "nd", "rd"][n % 100] ||
          "th")
      : "";

  // ------------------------------------------------------------- verdict pill
  // Every status /api/dashboard's _ou_signal can send. Never computed here:
  // the status, the edge and the band are the gate's own numbers.
  N.verdict = function (ou, kickoffMs, now = Date.now()) {
    const bet = (ou && ou.bet) || {};
    const line = N.has(ou && ou.line) ? `O${ou.line}` : "";
    const edge = N.has(bet.edge_pct) ? `${N.signed(bet.edge_pct)}%` : "";
    const needs = N.has(bet.min_edge) ? `needs +${bet.min_edge}` : "";
    const sel = bet.selection || line;
    const far = Number.isNaN(kickoffMs) ? true : kickoffMs - now > 30 * 60000;
    switch (bet.status) {
      case "selected":
        return {
          k: "selected",
          label: "Bet",
          detail: [sel, N.has(bet.best_odds) ? `@ ${bet.best_odds}` : ""]
            .filter(Boolean)
            .join(" "),
          title: "The engine selected this bet at T-30",
        };
      case "candidate":
        return {
          k: "candidate",
          label: "Candidate",
          detail: `${sel}, commits at T-30`,
          title:
            "The morning run would bet this; it commits at T-30 against fresh prices",
        };
      case "near_miss":
        return {
          k: "near",
          label: "Near",
          detail: [line, edge, needs].filter(Boolean).join(" · "),
          title: "A positive edge under the bar: no bet",
        };
      case "no_edge":
        return {
          k: "noedge",
          label: "No edge",
          detail: [line, edge, needs].filter(Boolean).join(" · "),
          title: "The gate priced it at an edge of zero or less: no bet",
        };
      case "no_odds":
        return {
          k: "noprice",
          label: "No price yet",
          detail: "",
          title: "No totals price with 3 or more books on a bettable line",
        };
      case "no_model":
        return {
          k: "nomodel",
          label: "No model",
          detail: "",
          title: "No promoted O/U model answered for this match",
        };
      case "gated":
        return {
          k: "gated",
          label: "Gated",
          detail: "",
          title: "Betting is off for this league",
        };
      case "none":
      default:
        return far
          ? {
              k: "unscanned",
              label: "Not scanned yet",
              detail: "",
              title: "The engine prices a match at T-30",
            }
          : {
              k: "nosignal",
              label: "No signal",
              detail: "",
              title: "No signal in the latest scan",
            };
    }
  };
  N.pill = (v, size = "") =>
    `<span class="n-pill${size ? " n-pill--" + size : ""}" data-k="${v.k}" title="${N.esc(v.title)}">${N.esc(v.label)}${v.detail ? ` <small>${N.esc(v.detail)}</small>` : ""}</span>`;

  // ------------------------------------------------------------- money badge, price stamp, tier chip
  N.money = (m) =>
    `<span class="n-money" data-money="${m === "real" ? "real" : "paper"}">${m === "real" ? "Real money" : "Paper"}</span>`;
  // p: {odds, books, source, priced_at, takeable, why_not}. The age re-derives on the tick.
  N.priceStamp = (p) => {
    if (!p || !N.has(p.odds))
      return '<span class="n-price muted">No price yet</span>';
    const bits = [`<b class="num">@ ${N.esc(p.odds)}</b>`];
    if (N.has(p.books))
      bits.push(p.books === 1 ? "1 book" : `best of ${N.esc(p.books)} books`);
    if (p.source) bits.push(N.esc(p.source));
    if (p.priced_at)
      bits.push(`<span data-age="${N.esc(p.priced_at)}"></span> old`);
    bits.push(
      p.takeable
        ? '<span class="n-price-ok">can be taken</span>'
        : `<span class="n-price-no" title="${N.esc(p.why_not || "")}">can't be taken</span>`,
    );
    return `<span class="n-price">${bits.join(" · ")}</span>`;
  };
  N.tierChip = (tier, desc) =>
    N.has(tier)
      ? `<span class="n-tier" data-tier="${N.esc(tier)}" title="${N.esc(desc || "")}">${N.esc(tier)}</span>`
      : "";

  // ------------------------------------------------------------- crest plate
  // club: {name, crest}. With no crest on file the plate carries the initial, never a guess.
  N.plate = (club, size = 56, alt = "") => {
    const name = (club && club.name) || "";
    const inner =
      club && club.crest
        ? `<img src="${N.esc(club.crest)}" alt="${N.esc(alt)}" loading="lazy" decoding="async" width="${size}" height="${size}">`
        : `<span class="n-plate-initial" aria-hidden="true">${N.esc(name.slice(0, 1))}</span>`;
    return `<span class="n-plate" style="--size:${size}px">${inner}</span>`;
  };
  // A club's kit colour for decoration, lifted so a black kit still reads as a colour on the night ground.
  N.kit = (hex, fallback = "#2a3a33") => {
    if (!hex || !/^#[0-9a-f]{6}$/i.test(hex)) return fallback;
    let [r, g, b] = [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
    const lum = (0.2126 * r + 0.7152 * g + 0.0722 * b) / 255;
    if (lum < 0.09) {
      const k = 0.09 / Math.max(lum, 0.001);
      [r, g, b] = [r, g, b].map((c) => Math.min(255, Math.round(c * k + 26)));
    }
    return `rgb(${r},${g},${b})`;
  };

  // ------------------------------------------------------------- icons
  const ICON = {
    search: '<path d="m20 20-3.5-3.5"/><circle cx="11" cy="11" r="7"/>',
    close: '<path d="M6 6l12 12M18 6 6 18"/>',
    spark:
      '<path d="M12 3v4M12 17v4M3 12h4M17 12h4M6 6l2.5 2.5M15.5 15.5 18 18M6 18l2.5-2.5M15.5 8.5 18 6"/>',
    clock: '<circle cx="12" cy="12" r="9"/><path d="M12 7v5l3 2"/>',
    check: '<path d="m5 12 5 5L20 7"/>',
    alert: '<path d="M12 4 2 20h20L12 4z"/><path d="M12 10v4M12 17v.5"/>',
    ball: '<circle cx="12" cy="12" r="9"/><path d="m12 7 4 3-1.5 4.5h-5L8 10z"/>',
    shield: '<path d="M12 3 4 6v6c0 4.5 3.4 8 8 9 4.6-1 8-4.5 8-9V6z"/>',
    user: '<circle cx="12" cy="8" r="4"/><path d="M4 21c1.5-4 4.5-6 8-6s6.5 2 8 6"/>',
    chat: '<path d="M4 5h16v11H9l-5 4z"/>',
    left: '<path d="m15 5-7 7 7 7"/>',
    right: '<path d="m9 5 7 7-7 7"/>',
  };
  N.icon = (name, size = 18) =>
    `<svg width="${size}" height="${size}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" aria-hidden="true">${ICON[name] || ""}</svg>`;

  // ------------------------------------------------------------- Sheet
  // N.sheet({icon, title, sub, body, actions:[{label, kind, onClick}], onClose}) -> handle
  // The only overlay. Never alert/confirm/prompt.
  N.sheet = function ({
    icon = "spark",
    title = "",
    sub = "",
    body = "",
    actions = [],
    onClose,
    head,
  } = {}) {
    const dlg = document.createElement("dialog");
    dlg.className = "n-sheet";
    dlg.setAttribute("aria-labelledby", "n-sheet-title");
    dlg.innerHTML = `<div class="n-sheet-panel" role="document">
      <div class="n-sheet-head">${
        head ||
        `<span class="n-sheet-icon">${N.icon(icon)}</span>
        <div class="n-sheet-title" id="n-sheet-title">${N.esc(title)}${sub ? `<small>${N.esc(sub)}</small>` : ""}</div>`
      }
        <button type="button" class="n-sheet-close" aria-label="Close">${N.icon("close", 16)}</button></div>
      <div class="n-sheet-body"></div><div class="n-sheet-foot"></div></div>`;
    document.body.appendChild(dlg);
    const handle = {
      el: dlg,
      body: dlg.querySelector(".n-sheet-body"),
      setBody(html) {
        if (typeof html === "string") this.body.innerHTML = html;
        else {
          this.body.replaceChildren(html);
        }
      },
      setActions(list) {
        const foot = dlg.querySelector(".n-sheet-foot");
        foot.replaceChildren(
          ...list.map((a) => {
            const b = document.createElement("button");
            b.type = "button";
            b.className = "n-btn" + (a.kind ? " n-btn--" + a.kind : "");
            b.textContent = a.label;
            b.addEventListener("click", () =>
              a.onClick ? a.onClick(handle) : handle.close(),
            );
            return b;
          }),
        );
      },
      close() {
        if (dlg.open) dlg.close();
      },
    };
    handle.setBody(body);
    handle.setActions(actions);
    dlg
      .querySelector(".n-sheet-close")
      .addEventListener("click", () => handle.close());
    dlg.addEventListener("click", (e) => {
      if (e.target === dlg) handle.close();
    });
    dlg.addEventListener("close", () => {
      if (onClose) onClose(handle);
      dlg.remove();
    });
    dlg.showModal();
    return handle;
  };

  // A confirmation in the app's own sheet. Resolves true / false.
  N.confirm = ({
    title,
    body,
    confirm = "Confirm",
    cancel = "Cancel",
    icon = "alert",
    danger = false,
  }) =>
    new Promise((resolve) => {
      let answered = false;
      N.sheet({
        icon,
        title,
        body: `<p>${N.esc(body)}</p>`,
        actions: [
          {
            label: cancel,
            onClick: (h) => {
              answered = true;
              resolve(false);
              h.close();
            },
          },
          {
            label: confirm,
            kind: danger ? "danger" : "primary",
            onClick: (h) => {
              answered = true;
              resolve(true);
              h.close();
            },
          },
        ],
        onClose: () => {
          if (!answered) resolve(false);
        },
      });
    });

  // A long wait: the real step names and an elapsed clock.
  // const w = N.wait({title, steps: ['Fetch odds', 'Rebuild features']}); w.step(0, 'running'); w.step(0, 'done', 'note'); w.finish('Done');
  N.wait = function ({ title, sub = "", icon = "clock", steps = [] }) {
    const t0 = Date.now();
    const h = N.sheet({
      icon,
      title,
      sub,
      body: `<div style="display:flex;align-items:baseline;justify-content:space-between;margin-bottom:18px">
      <span class="muted">Elapsed</span><span class="n-clock num" aria-live="off">0:00</span></div>
      <ol class="n-steps">${steps.map((s) => `<li data-state="pending"><i></i><span>${N.esc(s)}</span><small></small></li>`).join("")}</ol>
      <p class="n-wait-msg" role="status" style="margin-top:16px"></p>`,
      actions: [{ label: "Hide" }],
    });
    const clock = h.body.querySelector(".n-clock");
    const timer = setInterval(() => {
      const s = Math.floor((Date.now() - t0) / 1000);
      clock.textContent = `${Math.floor(s / 60)}:${String(s % 60).padStart(2, "0")}`;
    }, 1000);
    h.el.addEventListener("close", () => clearInterval(timer));
    return Object.assign(h, {
      step(i, state, note = "") {
        const li = h.body.querySelectorAll(".n-steps li")[i];
        if (!li) return;
        li.dataset.state = state;
        li.querySelector("small").textContent = note;
      },
      finish(msg, ok = true) {
        clearInterval(timer);
        const p = h.body.querySelector(".n-wait-msg");
        p.textContent = msg;
        p.style.color = ok ? "var(--real)" : "var(--edge-neg)";
        h.setActions([{ label: "Close", kind: "primary" }]);
      },
    });
  };

  // ------------------------------------------------------------- ⌘K: search or ask
  let index = null;
  async function loadIndex() {
    if (index) return index;
    const get = (u) =>
      fetch(u)
        .then((r) => (r.ok ? r.json() : null))
        .catch(() => null);
    const [teams, players, today] = await Promise.all([
      get("/api/teams/overview"),
      get("/api/players"),
      get("/api/today"),
    ]);
    const clubs = ((teams && teams.teams) || []).map((t) => ({
      name: t.team,
      crest: t.crest,
      pos: t.standing && t.standing.position,
    }));
    const crestOf = Object.fromEntries(clubs.map((c) => [c.name, c.crest]));
    const people = [];
    for (const t of (players && players.teams) || []) {
      for (const p of t.players || [])
        people.push({ name: p.name, team: t.team, pos: p.position });
    }
    const matches = ((today && today.fixtures) || []).map((f) => ({
      slug: f.slug,
      home: f.home,
      away: f.away,
      kickoff: f.kickoff_utc,
    }));
    index = {
      clubs,
      people,
      matches,
      crestOf,
      failed: !teams && !players && !today,
    };
    return index;
  }
  const fold = (s) =>
    String(s || "")
      .normalize("NFKD")
      .replace(/[̀-ͯ]/g, "")
      .toLowerCase();

  function searchResults(q) {
    const f = fold(q).trim();
    if (!index || !f) return [];
    const words = f.split(/\s+/);
    const fits = (s) => {
      const t = fold(s);
      return words.every((w) => t.includes(w));
    };
    const out = [];
    for (const m of index.matches) {
      if (fits(`${m.home.name} ${m.away.name}`))
        out.push({
          group: "Matches",
          href: N.url.match(m.slug),
          html: `${N.plate(m.home, 32)}<span>${N.esc(m.home.name)} v ${N.esc(m.away.name)}</span><small>${m.kickoff ? N.esc(N.time.when(Date.parse(m.kickoff))) : ""}</small>`,
        });
    }
    for (const c of index.clubs) {
      if (fits(c.name))
        out.push({
          group: "Clubs",
          href: N.url.club(c.name),
          html: `${N.plate(c, 32)}<span>${N.esc(c.name)}</span><small>${N.has(c.pos) ? N.ordinal(c.pos) : ""}</small>`,
        });
    }
    let n = 0;
    for (const p of index.people) {
      if (n >= 8) break;
      if (fits(p.name)) {
        n++;
        out.push({
          group: "Players",
          href: N.url.player(p.team, p.name),
          html: `${N.plate({ name: p.team, crest: index.crestOf[p.team] }, 32)}<span>${N.esc(p.name)}</span><small>${N.esc(p.team)}</small>`,
        });
      }
    }
    return out.slice(0, 14);
  }

  N.command = function (initial = "") {
    if (document.querySelector("dialog.n-sheet[data-cmd]")) return;
    const head = `<span class="n-sheet-icon">${N.icon("search")}</span>
      <label class="sr-only" for="n-cmd-q">Search clubs, players and matches, or ask the advisor</label>
      <input id="n-cmd-q" class="n-cmd-input" type="text" autocomplete="off" spellcheck="false" enterkeyhint="go"
        placeholder="Search clubs, players, matches, or ask…" role="combobox" aria-expanded="true" aria-controls="n-cmd-list">`;
    const h = N.sheet({
      head,
      body: '<div class="n-cmd-body" id="n-cmd-list" role="listbox" aria-label="Results"></div>',
    });
    h.el.dataset.cmd = "1";
    h.el.setAttribute("aria-label", "Search or ask");
    h.body.style.padding = "0";
    const input = h.el.querySelector("#n-cmd-q");
    const list = h.el.querySelector("#n-cmd-list");
    let items = [],
      sel = 0;
    function draw() {
      const q = input.value.trim();
      items = searchResults(q);
      if (q)
        items.push({
          group: "Ask",
          ask: q,
          html: `<span class="n-sheet-icon">${N.icon("chat", 16)}</span><span>Ask the advisor: “${N.esc(q)}”</span><small>Enter</small>`,
        });
      sel = Math.min(sel, Math.max(0, items.length - 1));
      let g = "";
      list.innerHTML = items.length
        ? items
            .map((it, i) => {
              const head =
                it.group !== g
                  ? `<div class="n-cmd-group" role="presentation">${N.esc(it.group)}</div>`
                  : "";
              g = it.group;
              return `${head}<button type="button" class="n-cmd-item${it.ask ? " n-cmd-ask" : ""}" role="option" id="n-cmd-${i}" data-i="${i}" aria-selected="${i === sel}">${it.html}</button>`;
            })
            .join("")
        : `<p class="n-cmd-group">${index && index.failed ? "The search lists could not be loaded. You can still ask the advisor." : index ? "Type a club, a player or a match. Anything else is a question for the advisor." : "Loading clubs, players and matches…"}</p>`;
      input.setAttribute(
        "aria-activedescendant",
        items.length ? `n-cmd-${sel}` : "",
      );
    }
    function go(i) {
      const it = items[i];
      if (!it) return;
      if (it.ask) {
        h.close();
        N.ask(it.ask);
        return;
      }
      window.location.href = it.href;
    }
    input.addEventListener("input", () => {
      sel = 0;
      draw();
    });
    input.addEventListener("keydown", (e) => {
      if (e.key === "ArrowDown") {
        e.preventDefault();
        sel = Math.min(items.length - 1, sel + 1);
        draw();
        N.$(`#n-cmd-${sel}`)?.scrollIntoView({ block: "nearest" });
      } else if (e.key === "ArrowUp") {
        e.preventDefault();
        sel = Math.max(0, sel - 1);
        draw();
        N.$(`#n-cmd-${sel}`)?.scrollIntoView({ block: "nearest" });
      } else if (e.key === "Enter") {
        e.preventDefault();
        go(sel);
      }
    });
    list.addEventListener("click", (e) => {
      const b = e.target.closest("[data-i]");
      if (b) go(+b.dataset.i);
    });
    input.value = initial;
    draw();
    input.focus();
    loadIndex().then(draw);
  };

  // ------------------------------------------------------------- the advisor, in the Sheet
  // Streams /api/chat (the advisor blueprint, SSE). Each event: text / tool_use / data_note / error / done.
  function sessionId() {
    let id = sessionStorage.getItem("advisor_session");
    if (!id) {
      id = "s_" + Date.now();
      sessionStorage.setItem("advisor_session", id);
    }
    return id;
  }
  // The address a link may carry: http(s), mailto and relative ones. Anything else
  // (javascript:, data:, vbscript:, file:) is null, so the text is shown and no link
  // is made. Whitespace and control characters are dropped before the scheme is read:
  // a browser ignores them inside one ("java\tscript:"). Text the model wrote is
  // data, never a place the page may be sent to run code.
  function safeUrl(href) {
    const h = String(href ?? "").trim();
    // eslint-disable-next-line no-control-regex
    const flat = h.replace(/[\u0000-\u0020\u007f-\u009f]/g, "");
    if (!flat) return null;
    const scheme = /^([a-z][a-z0-9+.-]*):/i.exec(flat);
    if (scheme) return /^(?:https?|mailto)$/i.test(scheme[1]) ? h : null;
    // no scheme: relative, unless it is "//host" (or "/\host"), another site
    return /^[\\/]{2}|^\\/.test(flat) ? null : h;
  }
  N.safeUrl = safeUrl;
  // An address from a feed or a file, for a link that opens another site: http(s) only,
  // else null and the caller shows the text. (Relative and mailto: addresses are not
  // something a feed's link may be.)
  function webUrl(href) {
    const h = String(href ?? "").trim();
    return /^https?:\/\/[^\s\u0000-\u001f\u007f-\u009f]+$/i.test(h) ? h : null;
  }
  N.webUrl = webUrl;
  function markdown(text) {
    if (!(window.marked && window.marked.Marked))
      return N.esc(text).replace(/\n/g, "<br>");
    const parser = new window.marked.Marked({
      breaks: true,
      renderer: {
        // raw HTML in an answer is shown as text, never parsed
        html: ({ text: raw }) => N.esc(raw),
        link({ href, title, tokens }) {
          const url = safeUrl(href);
          const inner = this.parser.parseInline(tokens);
          if (!url) return inner;
          const external = /^https?:/i.test(url);
          return `<a href="${N.esc(url)}"${title ? ` title="${N.esc(title)}"` : ""}${external ? ' target="_blank" rel="noopener noreferrer"' : ""}>${inner}</a>`;
        },
        // an <img> opens another site by itself: the alt text, and a link to it when the address is safe
        image({ href, text: alt }) {
          const url = safeUrl(href);
          const label = N.esc(alt || "image");
          return url
            ? `<a href="${N.esc(url)}"${/^https?:/i.test(url) ? ' target="_blank" rel="noopener noreferrer"' : ""}>${label}</a>`
            : label;
        },
      },
    });
    return parser.parse(String(text));
  }
  N.ask = function (question) {
    const ctl = new AbortController();
    const h = N.sheet({
      icon: "chat",
      title: "Advisor",
      sub: "Answers from the match record and the engine’s own files",
      body: `<p class="n-q">${N.esc(question)}</p><div class="n-tool" role="status">Thinking…</div><div class="n-answer" aria-live="polite"></div>`,
      actions: [
        {
          label: "Ask another",
          onClick: (hh) => {
            hh.close();
            N.command();
          },
        },
        { label: "Close", kind: "primary" },
      ],
      onClose: () => ctl.abort(),
    });
    const status = h.body.querySelector(".n-tool");
    const out = h.body.querySelector(".n-answer");
    let text = "";
    let timer = null;
    const paint = () => {
      out.innerHTML = markdown(text);
    };
    (async () => {
      try {
        const r = await fetch("/api/chat", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ message: question, session_id: sessionId() }),
          signal: ctl.signal,
        });
        if (!r.ok) {
          const err = await r.json().catch(() => ({}));
          status.textContent = "";
          out.innerHTML = `<div class="n-state" data-kind="error"><b>The advisor could not answer</b>${N.esc(err.error || `The server answered ${r.status}.`)}</div>`;
          return;
        }
        const reader = r.body.getReader();
        const dec = new TextDecoder();
        let buf = "";
        for (;;) {
          const { done, value } = await reader.read();
          if (done) break;
          buf += dec.decode(value, { stream: true });
          const lines = buf.split("\n");
          buf = lines.pop(); // a line cut between two chunks waits for its end
          for (const line of lines) {
            if (!line.startsWith("data: ")) continue;
            let ev;
            try {
              ev = JSON.parse(line.slice(6));
            } catch {
              continue;
            }
            if (ev.type === "text") {
              text += ev.content || "";
              status.textContent = "";
              clearTimeout(timer);
              timer = setTimeout(paint, 60);
            } else if (ev.type === "tool_use") {
              status.textContent = `Reading ${String(ev.tool || "the files").replace(/_/g, " ")}…`;
            } else if (
              ev.type === "data_note" &&
              Array.isArray(ev.notes) &&
              ev.notes.length
            ) {
              const note = document.createElement("div");
              note.className = "n-note";
              note.innerHTML = `<b>Data check</b><ul>${ev.notes.map((n) => `<li>${N.esc(n)}</li>`).join("")}</ul>`;
              h.body.appendChild(note);
            } else if (ev.type === "error") {
              out.insertAdjacentHTML(
                "beforeend",
                `<div class="n-state" data-kind="error"><b>The answer stopped</b>${N.esc(ev.content)}</div>`,
              );
            } else if (ev.type === "done") {
              clearTimeout(timer);
              paint();
              status.textContent = "";
            }
          }
        }
        clearTimeout(timer);
        if (text) paint();
        if (!text && !out.innerHTML)
          status.textContent = "No answer came back.";
      } catch (e) {
        if (e.name !== "AbortError") {
          status.textContent = "";
          out.innerHTML = `<div class="n-state" data-kind="error"><b>Connection lost</b>${N.esc(e.message)}</div>`;
        }
      }
    })();
  };

  // ------------------------------------------------------------- the shell: ⌘K, the status dot
  document.addEventListener("keydown", (e) => {
    if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === "k") {
      e.preventDefault();
      N.command();
    }
  });

  // The status dot and the next kickoff: the one verdict /system shows (/api/status).
  // A page that already holds it (Today) calls N.setStatus itself and skips the fetch.
  N.setStatus = function (status, next) {
    const dot = N.$("#n-status-dot"),
      link = N.$("#n-status");
    if (!dot || !link) return;
    const level = (status && status.level) || "unknown";
    dot.dataset.level = level;
    const words = {
      ok: "All checks pass",
      warning: "Needs a look",
      critical: "Something is broken",
      unknown: "Status unknown",
    }[level];
    link.title = `${words}: ${(status && status.headline) || ""}. Open System.`;
    link.setAttribute(
      "aria-label",
      `${words}. ${(status && status.headline) || ""}. Open System`,
    );
    const ko = next && N.time.ms(next.kickoff_utc);
    N.patch(
      N.$("#n-status-text"),
      ko && !Number.isNaN(ko)
        ? `<span class="n-status-long">Next </span>${N.esc(N.time.dayKey(ko) === N.time.dayKey(Date.now()) ? N.time.hm(ko) : N.time.weekday(ko) + " " + N.time.hm(ko))}`
        : '<span class="n-status-long">No fixture listed</span>',
    );
  };
  N.shell = function ({ ownStatus = false } = {}) {
    N.$("#n-ask")?.addEventListener("click", () => N.command());
    if (!ownStatus) {
      N.live({
        url: "/api/status",
        render: (d) => N.setStatus(d.status, d.next_kickoff),
        onError: () =>
          N.setStatus(
            { level: "unknown", headline: "the status could not be read" },
            null,
          ),
      });
    }
  };
})();
