import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";
import bot, { advance, plan, press } from "./worker.js";

let world, sent, dispatched, env;
const store = () => {
  const m = new Map();
  return { get: async (k) => m.get(k) ?? null, put: async (k, v) => void m.set(k, v), delete: async (k) => void m.delete(k) };
};
const reply = (body, status = 200) => new Response(status === 204 ? null : typeof body === "string" ? body : JSON.stringify(body), { status });

beforeEach(() => {
  world = { runs: [], tags: { "saltic-coder": ["v0.7", "full-v0.1"] }, solved: { "full-v0.1": 24 }, config: "[selfstudy]   # сам\nminutes = 150  # длится\n\n[replay]\nminutes = 9\n\n[vast]\nmax_usd = 2.8   # потолок\n" };
  sent = [];
  dispatched = [];
  env = { TELEGRAM_BOT_TOKEN: "t", TELEGRAM_CHAT_ID: "7", GITHUB_TOKEN: "g", WEBHOOK_SECRET: "s", STATE: store() };
  globalThis.fetch = async (url, init) => {
    if (url.endsWith("/sendDocument")) return sent.push(["sendDocument", init.body]), reply({ ok: true });
    if (url.includes("/issues?")) return reply(world.note ? [{ number: 32 }] : []);
    if (url.includes("/comments?")) return reply([{ body: world.note }, { body: "готово" }]);
    if (url.includes("api.telegram.org")) return sent.push([url.split("/").at(-1), JSON.parse(init.body)]), reply({ ok: true });
    if (url.endsWith("/dispatches")) return dispatched.push([url.match(/workflows\/(.+?)\//)[1], JSON.parse(init.body).inputs]), reply("", 204);
    if (url.includes("vast.yml/runs")) return reply({ workflow_runs: [] });
    if (url.includes("/runs?")) return reply({ workflow_runs: world.runs });
    if (url.includes("config.toml")) return reply(world.config);
    const repo = url.match(/zephyr-m\/([^/]+)/)[1];
    if (url.endsWith("/refs")) return world.tags[repo] ? reply({ tags: world.tags[repo].map((name) => ({ name })) }) : reply({}, 401);
    if (url.includes("/commits/")) return reply([{ title: "x/25 (версия Kaggle 25): {}" }]);
    const tag = url.match(/bench\/(.+)\.json/)[1];
    const solved = world.solved[tag];
    if (solved === undefined) return reply({}, 404);
    return reply({ tasks: Array.from({ length: 50 }, (_, i) => ({ id: `t${i}`, n: 4, passed: i < solved ? 1 : 0 })) });
  };
});

const tap = (data, id = 7) => ({ callback_query: { id: "q", from: { id }, message: { chat: { id }, message_id: 1 }, data } });
async function post(update, secret = "s") {
  const jobs = [];
  const request = new Request("https://x", { method: "POST", body: JSON.stringify(update), headers: { "X-Telegram-Bot-Api-Secret-Token": secret } });
  const got = await bot.fetch(request, env, { waitUntil: (p) => jobs.push(p) });
  await Promise.all(jobs);
  return got.status;
}

test("чужой человек и чужой адрес ничего не запускают", async () => {
  assert.equal(await post(tap("go:gemma:self"), "wrong"), 403);
  assert.equal(await post(tap("go:gemma:self", 8)), 200);
  delete env.WEBHOOK_SECRET;
  assert.equal(await post(tap("go:gemma:self"), undefined), 403);
  assert.deepEqual([sent, dispatched], [[], []]);
});

test("в меню все четыре модели и арена", async () => {
  await post({ message: { from: { id: 7 }, chat: { id: 7 }, text: "/start" } });
  const names = sent[0][1].reply_markup.inline_keyboard.flat().map((b) => b.text);
  assert.deepEqual(names, ["Gemma", "Granite", "Dory", "SmolLM", "🏟 Арена", "Что сейчас идёт", "📜 Лог"]);
});

test("самообучение берёт адаптер последней полной версии", async () => {
  await post(tap("s:gemma:self"));
  assert.match(sent[1][1].text, /^Gemma full-v0\.2, самообучение\nПоверх full-v0\.1, 150 минут/);
  assert.deepEqual(dispatched, []);
  await post(tap("go:gemma:self"));
  assert.deepEqual(dispatched, [["saltic-coder.yml", { model_version: "full-v0.2", train_args: "--grpo-minutes 150", from_version: "25" }]]);
});

test("нет числа в config.toml — нет запуска", async () => {
  world.config = "[replay]\nminutes = 9\n";
  await assert.rejects(press(env, "go:gemma:self"), /selfstudy\.minutes/);
  assert.deepEqual(dispatched, []);
});

test("лог приходит файлом, меню не трогается", async () => {
  assert.match((await press(env, "log")).text, /Лога пока нет/);
  world.runs = [{ status: "in_progress", display_title: "Gemma full-v0.2" }];
  const lines = Array.from({ length: 200 }, (_, i) => `шаг ${i}`).join("\n");
  world.note = `**run**\n\n\`\`\`\n▶️ 5. обучение\n      ▓░░ 8%\n⬜ 6. бенч\nобновлено в 18:01\n\`\`\`\n\n\`\`\`\n${lines}\n\`\`\``;
  await post(tap("log"));
  assert.deepEqual(sent.map(([m]) => m), ["answerCallbackQuery", "sendDocument"]);
  const form = sent[1][1];
  assert.equal(form.get("caption"), "🐣 Gemma full-v0.2 · обучение · 8%\nПоследние строки: 200 · 18:01");
  assert.equal(form.get("document").name, "gemma-full-v0.2-log.txt");
  assert.equal(await form.get("document").text(), lines);
});

test("v0.10 новее v0.9", async () => {
  world.tags["saltic-coder"] = ["full-v0.9", "full-v0.10", "full-v0.2"];
  assert.equal((await plan("gemma", "base")).version, "full-v0.11");
});

test("занято или двойное нажатие — второго запуска нет", async () => {
  await press(env, "go:granite:base");
  assert.match((await press(env, "go:granite:base")).text, /Уже запускаю/);
  await env.STATE.delete("lock");
  world.runs = [{ status: "in_progress", display_title: "Gemma" }];
  assert.match((await press(env, "go:granite:base")).text, /уже идёт: Gemma/);
  assert.equal(dispatched.length, 1);
});

test("Dory: цена видна до запуска, самообучения нет", async () => {
  const view = await press(env, "s:dory:base");
  assert.match(view.text, /потолок \$2,80/);
  assert.equal(view.keys[0][0].text, "Запустить за деньги");
  await assert.rejects(plan("dory", "self"));
  await press(env, "go:dory:base");
  assert.deepEqual(dispatched, [["vast.yml", { look: "false", rehearse: "false", model_version: "full-v0.1" }]]);
});

test("SmolLM не запускается, пока не готова", async () => {
  assert.match((await press(env, "m:smollm")).text, /не готова/);
  await assert.rejects(press(env, "go:smollm:base"));
  assert.deepEqual(dispatched, []);
  assert.equal(await env.STATE.get("lock"), null);
});

test("раунд: бесплатные новички по очереди, Dory не трогает, в конце таблица", async () => {
  const view = await press(env, "arena");
  assert.match(view.text, /1\. Gemma full-v0\.1: 24 из 50\nGranite: ещё не выходила\nDory: ещё не выходила/);
  assert.equal(view.keys[0][0].text, "Запустить раунд: Granite");
  await press(env, "round");
  assert.deepEqual(dispatched.map(([f]) => f), ["saltic-coder.yml"]);
  world.runs = [{ status: "in_progress", display_title: "Granite" }];
  await env.STATE.delete("lock");
  await advance(env);
  assert.equal(dispatched.length, 1);
  world.runs = [{ status: "completed", conclusion: "success" }];
  world.tags["saltic-coder-granite-4.2-3b"] = ["full-v0.1"];
  await advance(env);
  assert.match(sent.at(-1)[1].text, /^Раунд закончен/);
  const count = sent.length;
  await advance(env);
  assert.equal(sent.length, count);
});

test("участник упал — раунд стоит и говорит об этом", async () => {
  await press(env, "round");
  await env.STATE.delete("lock");
  await env.STATE.put("queue", '["gemma"]');
  world.runs = [{ status: "completed", conclusion: "failure", html_url: "url" }];
  await advance(env);
  assert.match(sent.at(-1)[1].text, /Раунд остановлен: Granite/);
  assert.equal(dispatched.length, 1);
});
