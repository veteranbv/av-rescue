// Runs the sync page's own script with made-up players on a made-up clock.
// usage: node page.mjs <browser> <steps>, both JSON
// browser: how its players behave, see BROWSERS in test_page.py
// steps: a string is what a click does, a number is seconds to wait and gets a report
import { readFileSync } from "node:fs";
import vm from "node:vm";

const [browser, steps] = process.argv.slice(2).map((text) => JSON.parse(text));
let now = 0, clicking = false, timers = [];
const later = (run, wait, every) => timers[timers.push({ run, at: now + wait, every }) - 1];
const forget = (timer) => { timers = timers.filter((t) => t !== timer); };

class Player extends EventTarget {
  at = 0; runsFrom = 0; speed = 1; reads = 0; seeks = 0;
  paused = true; seeking = false; muted = false; clicked = false;
  constructor(costs, duration, tracks) {
    super();
    Object.assign(this, { costs, duration });
    if (browser.safari) this.audioTracks = tracks.map((enabled) => ({ enabled }));
  }
  get place() {
    return this.paused ? this.at : Math.min(this.duration, this.at + Math.max(0, now - this.runsFrom) * this.speed);
  }
  hold(seconds = 0) { this.at = this.place; this.runsFrom = Math.max(this.runsFrom, now + seconds); }
  get currentTime() { return this.place + (this.paused ? 0 : (this.costs.jitter ?? 0) * ((this.reads++ % 3) - 1)); }
  set currentTime(t) {
    const cost = this.costs[!this.paused ? "seek" : clicking ? "start" : "join"] ?? this.costs.seek ?? 0;
    Object.assign(this, { at: Math.min(t, this.duration), runsFrom: Infinity, seeking: true });
    this.seeks++;
    forget(this.landing);
    // Safari lands every 85 ms, or at once right after another landing.
    const wait = !browser.safari ? 0.02 : now === this.landed ? 0 : 0.085 - (now % 0.085);
    this.landing = later(() => {
      const quiet = this.audioTracks?.every((track) => !track.enabled);
      Object.assign(this, { runsFrom: now + (quiet ? 0 : cost), landed: now, seeking: false });
      if (quiet && this.costs.guess) this.at = this.duration;
      later(() => this.dispatchEvent(new Event("seeked")), 0);
    }, this.costs.landing ?? wait);
  }
  get playbackRate() { return this.speed; }
  set playbackRate(speed) {
    if (speed !== this.speed) this.hold(this.costs.speed);
    this.speed = speed;
  }
  async play() {
    this.clicked ||= clicking;
    if (browser.safari && !this.clicked && !this.muted) throw new Error("NotAllowedError");
    if (this.at >= this.duration) this.currentTime = 0;
    if (this.paused) this.hold();
    this.paused = false;
  }
  pause() {
    this.at = this.place;
    this.paused = true;
  }
}

// Stands in for everything the page only draws or writes to.
function stub() {
  const known = new Map([[Symbol.toPrimitive, () => 0]]);
  return new Proxy(() => {}, {
    get: (_, key) => known.get(key) ?? known.set(key, stub()).get(key),
    set: (_, key, value) => known.set(key, value),
    apply: stub,
  });
}

const file = (id, kind) => ({ id, kind, name: id, hasAudio: true, duration: 600 });
const answers = {
  "/api/media": { envRate: 100, media: [file("talk.mp4", "video"), file("talk.wav", "audio"), file("other.wav", "audio")] },
  "/api/sync?video=talk.mp4&audio=talk.wav": {
    anchors: browser.anchors === undefined ? [{ video: 0, audio: 1 }] : browser.anchors,
  },
};
// The answers to paths with browser.late in them take 10 s, those with browser.broken fail.
const answer = (path) => new Promise((done) => (path.includes(browser.late) ? later(done, 10) : done()));
const sound = new Player(browser, 600 + (browser.guess ?? 0), [true]);
const elements = { vid: new Player({ landing: browser.picture }, 600, [true, false]) };
const page = vm.createContext({
  console, Event,
  document: Object.assign(stub(), { getElementById: (id) => (elements[id] ??= stub()) }),
  window: stub(), matchMedia: stub(), getComputedStyle: stub(), requestAnimationFrame: stub(),
  navigator: { vendor: browser.safari ? "Apple Computer, Inc." : "" },
  performance: { now: () => now * 1000 },
  Audio: function () { return sound; }, Option: class {}, ResizeObserver: class { observe() {} },
  setInterval: (run, ms) => later(run, ms / 1000, ms / 1000),
  setTimeout: (run, ms) => later(run, ms / 1000), clearTimeout: forget,
  fetch: async (path) => {
    await answer(path);
    // Every analysis has its own length.
    const arrayBuffer = async () => new ArrayBuffer(path.length);
    return { ok: !path.includes(browser.broken), json: async () => answers[path] ?? {}, arrayBuffer };
  },
});
const settle = () => new Promise(setImmediate);
const points = () => vm.runInContext("S.anchors", page);
const off = () => (points().length ? sound.place - vm.runInContext("toAudio", page)(elements.vid.place) : NaN);

vm.runInContext(/<script>([^]*)<\/script>/.exec(readFileSync(new URL("../sync/index.html", import.meta.url)))[1], page);
await settle();
const reports = [];
let seeks = 0;
for (const step of steps) {
  if (typeof step === "string") {
    clicking = true;
    vm.runInContext(step, page);
    clicking = false;
    await settle();
    continue;
  }
  const start = now;
  let inStep = 0;  // seconds until the sound is in step for good
  while (now < start + step) {
    timers.sort((a, b) => a.at - b.at);
    const timer = timers.shift();
    now = Math.max(now, timer.at);
    if (timer.every) timers.push(Object.assign(timer, { at: now + timer.every }));
    timer.run();
    await settle();
    if (sound.place >= sound.duration) sound.pause();
    if (sound.paused || now < sound.runsFrom || Math.abs(off()) > 0.045) inStep = now - start;
  }
  reports.push({
    inStep, off: off(), points: points(), wave: vm.runInContext("S.envA?.length", page), playing: !sound.paused, seeks: sound.seeks - seeks, speed: sound.speed,
    says: ["vidMsg", "syncMsg"].map((id) => elements[id]?.textContent),
    tracks: [sound, elements.vid].map((player) => player.audioTracks?.map((track) => track.enabled)),
  });
  seeks = sound.seeks;
}
console.log(JSON.stringify(reports));
