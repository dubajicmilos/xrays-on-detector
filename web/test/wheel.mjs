// Wheel zoom: one notch is one step on every platform, continuous input follows
// its distance, a pinch follows the fingers, and nothing jumps.
//   node web/test/wheel.mjs
import { wheelZoom } from "../js/wheel.js";

const NOTCH = Math.exp(100 / 800); // the step one notch should give
const TICK = 4.000244140625;
const ev = (deltaY, o = {}) => ({ deltaY, deltaMode: 0, ctrlKey: false, wheelDeltaY: 0, ...o });
const run = (events) => events.reduce((z, e) => z * wheelZoom(e), 1);
const rep = (n, e) => Array.from({ length: n }, () => e);

const cases = [
  // [label, events, expected zoom, relative tolerance]
  ["Chrome Windows, notch in", [ev(-100, { wheelDeltaY: 120 })], NOTCH, 1e-12],
  ["Chrome Windows, notch out", [ev(100, { wheelDeltaY: -120 })], 1 / NOTCH, 1e-12],
  ["Chrome Windows 150 %, notch", [ev(-66.67, { wheelDeltaY: 120 })], NOTCH, 1e-12],
  ["Chrome Windows 250 %, notch", [ev(-40, { wheelDeltaY: 120 })], NOTCH, 1e-12],
  ["Chrome macOS, notched mouse", [ev(-TICK, { wheelDeltaY: 120 })], NOTCH, 1e-12],
  ["Safari macOS, notched mouse", [ev(-TICK, { wheelDeltaY: 12 })], NOTCH, 1e-12],
  ["macOS, accelerated notch (x9)", [ev(-9 * TICK, { wheelDeltaY: 108 })], NOTCH, 1e-12],
  ["Firefox, 3 lines", [ev(-3, { deltaMode: 1 })], NOTCH, 1e-12],
  ["no wheelDelta, 100 px", [ev(-100)], NOTCH, 1e-12],
  ["3 notches, any platform", rep(3, ev(-TICK, { wheelDeltaY: 12 })), NOTCH ** 3, 1e-12],
  ["trackpad, one 2.5 px event", [ev(-2.5, { wheelDeltaY: 7 })], Math.exp(2.5 / 800), 1e-12],
  ["trackpad, 80 px in 32 events", rep(32, ev(-2.5, { wheelDeltaY: 7 })), Math.exp(80 / 800), 1e-12],
  // a Magic Mouse flick: 40 events, several far past a notch, capped one by one
  ["flick, 40 events incl. 4 x 300 px", [...rep(18, ev(-10)), ...rep(4, ev(-300)), ...rep(18, ev(-10))],
    Math.exp((36 * 10 + 4 * 100) / 800), 1e-12],
  // pinch to 1.6x in 20 events: each event is -100 ln(step)
  ["pinch to 1.6x", rep(20, ev(-100 * Math.log(1.6 ** (1 / 20)), { ctrlKey: true })), 1.6, 1e-9],
  ["pinch to 1/2x", rep(20, ev(-100 * Math.log(0.5 ** (1 / 20)), { ctrlKey: true })), 0.5, 1e-9],
  ["ctrl + notched wheel", [ev(-100, { ctrlKey: true, wheelDeltaY: 120 })], Math.exp(0.25), 1e-12],
];

let fails = 0;
for (const [label, events, want, tol] of cases) {
  const got = run(events);
  const ok = Math.abs(got / want - 1) <= tol;
  if (!ok) fails++;
  console.log(`${ok ? "PASS" : "FAIL"}  ${label.padEnd(36)} x${got.toFixed(4)}  want x${want.toFixed(4)}`);
}
// no single event, whatever its size, may zoom by more than a notch (or a quarter-notch pinch)
for (const e of [ev(-1e4), ev(1e4), ev(-1e4, { wheelDeltaY: 1200 }), ev(-50, { deltaMode: 2 }), ev(-1e4, { ctrlKey: true })]) {
  const f = wheelZoom(e);
  if (Math.max(f, 1 / f) > Math.exp(0.25) + 1e-12) {
    fails++;
    console.log(`FAIL  single event ${JSON.stringify(e)} zooms x${f}`);
  }
}
console.log(fails ? `${fails} FAILED` : "ALL PASS");
process.exit(fails ? 1 : 0);
