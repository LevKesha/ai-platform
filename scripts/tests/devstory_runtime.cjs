"use strict";

const fs = require("fs");
const path = require("path");
const vm = require("vm");

const ROOT = path.resolve(__dirname, "..", "..");
const DATA = fs.readFileSync(path.join(ROOT, "olympus", "console-data.js"), "utf8");
const ENGINE = fs.readFileSync(path.join(ROOT, "olympus", "devstory.js"), "utf8");
const SCENE_MS = 3200;
const DATES = [
  "2025 / June",
  "2026 / March",
  "2026 / June",
  "2026 / September",
  "2026 / Oct 17",
  "2026 / November",
  "2026 / Nov 25",
  "2026 / December",
  "2026 / Dec 28",
];

function El(tag, ns) {
  this.tagName = String(tag).toUpperCase();
  this.ns = ns || null;
  this.children = [];
  this.attrs = Object.create(null);
  this.listeners = Object.create(null);
  this.className = "";
  this._text = "";
  this.style = {};
  this.parent = null;
  this.type = "";
}

El.prototype.setAttribute = function (key, value) {
  this.attrs[key] = String(value);
  if (key === "class") this.className = String(value);
};
El.prototype.getAttribute = function (key) {
  return Object.prototype.hasOwnProperty.call(this.attrs, key) ? this.attrs[key] : null;
};
El.prototype.appendChild = function (child) {
  if (child && child.tagName === "#FRAGMENT") {
    child.children.slice().forEach((node) => this.appendChild(node));
    child.children = [];
    return child;
  }
  if (child.parent) child.parent.removeChild(child);
  child.parent = this;
  this.children.push(child);
  this._text = "";
  return child;
};
El.prototype.removeChild = function (child) {
  const index = this.children.indexOf(child);
  if (index !== -1) this.children.splice(index, 1);
  child.parent = null;
  return child;
};
El.prototype.addEventListener = function (type, fn) {
  (this.listeners[type] || (this.listeners[type] = [])).push(fn);
};
El.prototype.dispatch = function (type, event) {
  const payload = event || {};
  payload.type = type;
  payload.target = payload.target || this;
  (this.listeners[type] || []).forEach((fn) => fn(payload));
};
El.prototype.contains = function (node) {
  let cur = node;
  while (cur) {
    if (cur === this) return true;
    cur = cur.parent;
  }
  return false;
};
El.prototype.getBoundingClientRect = function () {
  return { width: 1280, height: 800, top: 0, left: 0 };
};
Object.defineProperty(El.prototype, "firstChild", {
  get: function () {
    return this.children[0] || null;
  },
});
Object.defineProperty(El.prototype, "textContent", {
  get: function () {
    if (this.children.length) return this.children.map((child) => child.textContent).join("");
    return this._text;
  },
  set: function (value) {
    this.children = [];
    this._text = String(value);
  },
});

function collect(node, pred, out) {
  if (pred(node)) out.push(node);
  node.children.forEach((child) => collect(child, pred, out));
  return out;
}

function matches(node, selector) {
  if (selector === "[data-devstory]") return node.getAttribute("data-devstory") != null;
  if (selector.startsWith(".")) return (" " + node.className + " ").indexOf(" " + selector.slice(1) + " ") !== -1;
  if (selector.startsWith("#")) return node.getAttribute("id") === selector.slice(1);
  return node.tagName === selector.toUpperCase();
}

function mount(options) {
  const opts = options || {};
  const body = new El("body");
  body.classList = {
    tokens: new Set(),
    toggle: function (name, on) {
      if (on) this.tokens.add(name);
      else this.tokens.delete(name);
    },
    contains: function (name) {
      return this.tokens.has(name);
    },
  };
  const html = new El("html");
  html.style = { setProperty: function () {} };
  const stage = new El("div");
  stage.className = "ds-stage";
  stage.setAttribute("data-devstory", "");
  stage.setAttribute("data-variant", opts.variant || "hero");
  body.appendChild(stage);

  let now = 0;
  let rafSeq = 0;
  const rafQueue = [];
  const reduced = { matches: !!opts.reduced, listeners: [] };
  const narrow = { matches: !!opts.narrow, listeners: [] };

  const document = {
    hidden: false,
    body: body,
    documentElement: html,
    listeners: Object.create(null),
    createElement: function (tag) {
      return new El(tag);
    },
    createElementNS: function (ns, tag) {
      return new El(tag, ns);
    },
    createDocumentFragment: function () {
      return new El("#fragment");
    },
    createTextNode: function (value) {
      const node = new El("#text");
      node._text = String(value);
      return node;
    },
    getElementById: function () {
      return null;
    },
    querySelector: function (selector) {
      return this.querySelectorAll(selector)[0] || null;
    },
    querySelectorAll: function (selector) {
      return collect(body, (node) => matches(node, selector), []);
    },
    addEventListener: function (type, fn) {
      (this.listeners[type] || (this.listeners[type] = [])).push(fn);
    },
  };

  const window = {
    OLYMPUS_CONSOLE: undefined,
    matchMedia: function (query) {
      const target = query.indexOf("prefers-reduced-motion") !== -1 ? reduced : narrow;
      return {
        get matches() {
          return target.matches;
        },
        addEventListener: function (_type, fn) {
          target.listeners.push(fn);
        },
      };
    },
    requestAnimationFrame: function (cb) {
      rafSeq += 1;
      rafQueue.push({ id: rafSeq, cb: cb });
      return rafSeq;
    },
    cancelAnimationFrame: function (id) {
      const index = rafQueue.findIndex((item) => item.id === id);
      if (index !== -1) rafQueue.splice(index, 1);
    },
    addEventListener: function () {},
  };

  function IntersectionObserver(cb) {
    this.observe = function () {
      cb([{ isIntersecting: true }]);
    };
  }
  function ResizeObserver() {
    this.observe = function () {};
  }
  window.IntersectionObserver = IntersectionObserver;
  window.ResizeObserver = ResizeObserver;

  const context = {
    window: window,
    document: document,
    console: console,
    IntersectionObserver: IntersectionObserver,
    ResizeObserver: ResizeObserver,
  };
  context.window.window = context.window;
  vm.createContext(context);
  vm.runInContext(DATA, context);
  vm.runInContext(ENGINE, context);

  function flushFrame() {
    now += 16;
    const batch = rafQueue.splice(0, rafQueue.length);
    batch.forEach((item) => item.cb(now));
  }

  function advance(ms) {
    const end = now + ms;
    let guard = 0;
    while (now < end && guard < 20000) {
      if (!rafQueue.length) break;
      flushFrame();
      guard += 1;
    }
    while (now < end) now += 16;
  }

  function texts() {
    return collect(stage, (node) => node.tagName === "TEXT" || node.tagName === "P", []).map(
      (node) => node.textContent.trim()
    );
  }

  function date() {
    const mobile = collect(stage, (node) => node.className === "ds-topbar-date", [])[0];
    if (mobile && mobile.textContent.trim()) return mobile.textContent.trim();
    const svg = collect(stage, (node) => node.className === "ds-svg", [])[0];
    if (!svg) return "";
    const layers = svg.children.filter((node) => node.tagName === "G");
    let bestDate = "";
    let bestOpacity = -1;
    layers.forEach(function (layer) {
      const values = collect(layer, (node) => node.tagName === "TEXT", []).map((node) =>
        node.textContent.trim()
      );
      const found = values.find((value) => DATES.indexOf(value) !== -1) || "";
      if (!found) return;
      const raw = layer.getAttribute("opacity");
      const opacity = raw == null ? 1 : Number(raw);
      if (opacity >= bestOpacity) {
        bestDate = found;
        bestOpacity = opacity;
      }
    });
    return bestDate;
  }

  function ctrlButtons() {
    return collect(stage, (node) => (" " + node.className + " ").indexOf(" ds-ctrl ") !== -1, []);
  }

  function pauseBtn() {
    return ctrlButtons()[0];
  }

  function skipBtn() {
    return ctrlButtons()[1];
  }

  return {
    stage: stage,
    advance: advance,
    date: date,
    pauseLabel: function () {
      return pauseBtn().textContent;
    },
    pauseClass: function () {
      return pauseBtn().className;
    },
    pauseRest: function () {
      return pauseBtn().getAttribute("data-rest");
    },
    hasHeadline: function () {
      return texts().indexOf("I gave it a pulse.") !== -1;
    },
    clickPause: function () {
      pauseBtn().dispatch("click");
    },
    clickSkip: function () {
      skipBtn().dispatch("click");
    },
    hover: function () {
      stage.dispatch("pointerenter", { pointerType: "mouse" });
    },
    announced: function () {
      const sr = collect(stage, (node) => node.className === "visually-hidden", [])[0];
      return sr ? sr.textContent : "";
    },
  };
}

function assert(cond, message) {
  if (!cond) throw new Error(message);
}

function testHoverDoesNotPauseFirstRun() {
  const stage = mount();
  stage.hover();
  assert(stage.date() === "2025 / June", "starts on frame 1, got " + stage.date());
  stage.advance(SCENE_MS + 420);
  assert(stage.date() === "2026 / March", "hover must not freeze first run, got " + stage.date());
  const seen = [stage.date()];
  for (let i = 0; i < 7; i += 1) {
    stage.advance(SCENE_MS);
    seen.push(stage.date());
  }
  assert(seen.indexOf("2026 / Dec 28") !== -1, "first run must reach frame 9, saw " + seen.join(" | "));
}

function testRunRestsOnFrameOneWithPlay() {
  const stage = mount();
  stage.hover();
  stage.advance(SCENE_MS * 9 + 200);
  assert(stage.date() === "2025 / June", "rests on frame 1, got " + stage.date());
  assert(stage.pauseLabel() === "Play", "Play shown after run, got " + stage.pauseLabel());
  assert(stage.pauseRest() === "true", "rest state marks Play");
  assert(stage.pauseClass().indexOf("is-rest") !== -1, "rest Play uses is-rest");
  stage.advance(SCENE_MS * 2);
  assert(stage.date() === "2025 / June", "must not loop after rest, got " + stage.date());
  assert(stage.pauseLabel() === "Play", "Play stays after rest");
  stage.clickPause();
  stage.advance(SCENE_MS + 420);
  assert(stage.date() === "2026 / March", "Play starts the next run, got " + stage.date());
  stage.advance(SCENE_MS * 8 + 200);
  assert(stage.date() === "2025 / June", "second run also rests on frame 1, got " + stage.date());
  assert(stage.pauseLabel() === "Play", "Play shown after second run");
}

function testPauseAndSkipDuringFirstRun() {
  const paused = mount();
  paused.advance(400);
  paused.clickPause();
  const frozen = paused.announced();
  paused.advance(SCENE_MS + 200);
  assert(paused.date() === "2025 / June", "Pause holds frame 1");
  assert(paused.announced() === frozen, "Pause freezes first-run captions");
  assert(paused.pauseLabel() === "Play", "Pause swaps to Play");
  assert(paused.pauseRest() === "false", "user pause is not rest state");
  assert(paused.pauseClass().indexOf("is-rest") === -1, "user-paused Play stays outline");
  paused.clickPause();
  paused.advance(SCENE_MS + 420);
  assert(paused.date() === "2026 / March", "Play resumes first run");

  const skipped = mount();
  skipped.advance(400);
  skipped.clickSkip();
  assert(skipped.date() === "2026 / Dec 28", "Skip jumps to last frame, got " + skipped.date());
}

function testHeadlineVisibleAtNarrowWidth() {
  const narrow = mount({ narrow: true });
  assert(narrow.hasHeadline(), "narrow frame 1 shows the headline");
  const desktop = mount({ narrow: false });
  assert(desktop.hasHeadline(), "desktop frame 1 still shows the headline");
}

function testReducedMotionUnchanged() {
  const stage = mount({ reduced: true });
  assert(stage.date() === "2026 / Dec 28", "reduced motion shows final frame, got " + stage.date());
  assert(stage.pauseLabel() === "Pause", "reduced motion keeps stopped Pause label");
  stage.advance(SCENE_MS * 2);
  assert(stage.date() === "2026 / Dec 28", "reduced motion stays on final frame");
}

const tests = [
  ["hover does not pause first run", testHoverDoesNotPauseFirstRun],
  ["run rests on frame 1 with Play", testRunRestsOnFrameOneWithPlay],
  ["pause and skip during first run", testPauseAndSkipDuringFirstRun],
  ["reduced motion unchanged", testReducedMotionUnchanged],
  ["headline visible at narrow width", testHeadlineVisibleAtNarrowWidth],
];

let failed = 0;
tests.forEach(function (entry) {
  try {
    entry[1]();
    process.stdout.write("ok " + entry[0] + "\n");
  } catch (err) {
    failed += 1;
    process.stderr.write("fail " + entry[0] + ": " + err.message + "\n");
  }
});
process.exit(failed ? 1 : 0);
