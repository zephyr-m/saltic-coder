// Полный перебор на настоящем decide(): те же события и правила, что в spec/PultJudge.tla.
// Модель доказывает устройство, этот тест — что код ему следует.
import assert from "node:assert/strict";
import { test } from "node:test";
import { decide, EMPTY, next } from "./judge.js";

const MODELS = ["gemma", "granite"];
const live = (r) => r.st === "hid" || r.st === "act";
const later = (a, b) => (!a || next(b) !== next(a) && next(a, b) === next(b) ? b : a);

function fates(w, token) {
  if (!token) return ["free"];
  const mine = w.runs.filter((r) => r.token === token);
  const seen = mine.filter((r) => r.st !== "hid");
  if (seen.some((r) => r.st === "act")) return ["act"];
  if (seen.some((r) => r.st === "ok" && w.pub[r.model] && next(w.pub[r.model], r.version) === next(w.pub[r.model]))) return ["ok"];
  if (seen.some((r) => r.st === "bad")) return ["bad"];
  const sending = w.hands.some((h) => h?.pc === "send" && h.job.token === token);
  return mine.length === seen.length && !sending ? ["wait", "lost"] : ["wait"];
}

function* steps(w, size) {
  const go = (label, f) => {
    const n = structuredClone(w);
    f(n);
    return [label, n];
  };
  for (const m of MODELS)
    if (w.buttons.length < size.buttons) yield go(`сводка ${m}`, (n) => n.buttons.push({ model: m, version: next(n.pub[m]) }));
  for (const s of [0, 1, 2]) {
    const h = w.hands[s];
    if (!h && s && w.presses < size.presses) {
      const asks = [{ kind: "round" }, { kind: "stop" }, ...w.buttons.map((b, id) => ({ kind: "go", id, stage: "base", ...b }))];
      for (const ask of asks)
        yield go(`нажатие ${ask.kind}`, (n) => ((n.presses += 1), (n.hands[s] = { pc: "look", ask, token: n.judge.cur?.token ?? 0 })));
    }
    if (!h && !s && (w.judge.cur || w.judge.round))
      yield go("таймер", (n) => (n.hands[0] = { pc: "look", ask: { kind: "tick" }, token: n.judge.cur?.token ?? 0 }));
    if (h && w.breaks < size.breaks) yield go("обрыв", (n) => ((n.breaks += 1), (n.hands[s] = null)));
    if (h?.pc === "look")
      for (const fate of fates(w, h.token))
        yield go(`взгляд: ${fate}`, (n) => Object.assign(n.hands[s], { pc: "judge", fate, seen: { ...n.pub } }));
    if (h?.pc === "judge")
      yield go(`судья: ${h.ask.kind}`, (n) => {
        const got = decide(n.judge, { ...h.ask, token: h.token, fate: h.fate, seen: h.seen, foreign: false, fresh: MODELS }, 0);
        n.judge = got.state;
        n.hands[s] = got.job ? { pc: "send", job: { ...got.job, id: h.ask.id } } : null;
        if (h.ask.kind === "stop") n.stopped = true;
        else if (h.ask.kind === "round" && got.state.round) n.stopped = false;
      });
    if (h?.pc === "send") {
      const { token, model, version, by, id } = h.job;
      yield go("запуск", (n) => {
        n.twice ||= by === "arena" && n.runs.some((r) => r.by === by && r.model === model && (live(r) || n.pub[model]));
        n.runs.push({ token, model, version, by, st: "hid", ...(by === "go" && { id }) });
        n.hands[s] = null;
      });
      yield go("отказ GitHub", (n) => (n.hands[s] = { pc: "judge", ask: { kind: "tick" }, token, fate: "bad", seen: { ...n.pub } }));
    }
  }
  for (const [i, r] of w.runs.entries()) {
    if (r.st === "hid") yield go("прогон появился", (n) => (n.runs[i].st = "act"));
    if (r.st !== "act") continue;
    yield go("дошёл", (n) => ((n.runs[i].st = "ok"), (n.pub[r.model] = later(n.pub[r.model], r.version))));
    yield go("упал", (n) => (n.runs[i].st = "bad"));
    if (w.passes < size.passes)
      yield go("передал слежку", (n) => {
        n.passes += 1;
        n.runs[i].st = "ok";
        n.runs.push({ ...r, st: "hid", id: undefined });
      });
  }
}

const RULES = {
  "одновременно не больше одного прогона": (w) => w.runs.filter(live).length <= 1,
  "одна кнопка — один запуск": (w) => w.buttons.every((_, id) => w.runs.filter((r) => r.id === id).length <= 1),
  "кнопка запускает свою версию": (w) => w.runs.every((r) => r.id === undefined || r.version === w.buttons[r.id].version),
  "арена не учит одну модель дважды": (w) => !w.twice,
  "остановка раунда останавливает": (w) => !w.stopped || (!w.judge.round && !w.judge.queue.length),
};

function explore(size) {
  const first = { runs: [], pub: {}, buttons: [], hands: [null, null, null], presses: 0, passes: 0, breaks: 0, judge: EMPTY };
  const key = (w) => JSON.stringify(w);
  const from = new Map([[key(first), null]]);
  let layer = [first];
  while (layer.length) {
    const following = [];
    for (const w of layer)
      for (const [label, n] of steps(w, size)) {
        const k = key(n);
        if (from.has(k)) continue;
        from.set(k, [key(w), label]);
        for (const [rule, holds] of Object.entries(RULES))
          if (!holds(n)) {
            const path = [];
            for (let at = k; from.get(at); at = from.get(at)[0]) path.unshift(from.get(at)[1]);
            assert.fail(`нарушено «${rule}»:\n${path.join("\n")}`);
          }
        following.push(n);
      }
    layer = following;
  }
  return from.size;
}

test("судья держит правила во всех состояниях", () => {
  const seen = explore({ presses: 2, buttons: 1, breaks: 1, passes: 1 });
  assert.ok(seen > 30_000, `слишком мало состояний: ${seen}`);
  console.log(`состояний: ${seen}`);
});

test("раунд, остановка и новый раунд — тремя нажатиями", () => {
  console.log(`состояний: ${explore({ presses: 3, buttons: 0, breaks: 0, passes: 0 })}`);
});

test("чужой прогон, запущенный мимо пульта, занимает место", () => {
  const ask = { kind: "go", id: "a", model: "gemma", stage: "base", version: "full-v0.1", token: 0, fate: "free", seen: {} };
  assert.equal(decide(EMPTY, { ...ask, foreign: true }).refused, "busy");
  assert.equal(decide(EMPTY, { ...ask, foreign: false }).job.version, "full-v0.1");
});
