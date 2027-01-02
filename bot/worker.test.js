import assert from "node:assert/strict";
import { beforeEach, test } from "node:test";
import bot, { advance, Judge, plan, press } from "./worker.js";

let world, sent, dispatched, env;
// Судья как у Cloudflare: один на всех, запросы к нему по очереди
const bench = () => {
  const kept = new Map();
  const judge = new Judge({ storage: { get: async (k) => structuredClone(kept.get(k)), put: async (k, v) => void kept.set(k, structuredClone(v)) } });
  let turn = Promise.resolve();
  const ask = (url, init) => (turn = turn.then(() => judge.fetch(new Request(url, init))));
  return { idFromName: (n) => n, get: () => ({ fetch: ask }), kept };
};
const run = (id, token, status, more = {}) => ({
  id, status, conclusion: null, display_title: `прогон ${id}${token ? ` №${token}` : ""}`, html_url: `u${id}`,
  created_at: new Date(1e12 + id * 1000).toISOString(), updated_at: new Date().toISOString(), ...more,
});
const fresh = async (stage) => (await press(env, stage)).keys[0][0].callback_data; // «Запустить» из новой сводки
const reply = (body, status = 200) => new Response(status === 204 ? null : typeof body === "string" ? body : JSON.stringify(body), { status });

beforeEach(() => {
  world = { runs: [], tags: { "saltic-coder": ["v0.7", "full-v0.1"] }, solved: { "full-v0.1": 24 }, config: "[selfstudy]   # сам\nminutes = 150  # длится\n\n[replay]\nminutes = 9\n\n[vast]\nmax_usd = 2.8   # потолок\n" };
  sent = [];
  dispatched = [];
  env = { TELEGRAM_BOT_TOKEN: "t", TELEGRAM_CHAT_ID: "7", GITHUB_TOKEN: "g", WEBHOOK_SECRET: "s", JUDGE: bench() };
  globalThis.fetch = async (url, init) => {
    if (url.includes("/issues?")) return reply(world.note ? [{ number: 32, title: "saltic-coder: 31.12", body: `Прогон: https://github.com/z/s/actions/runs/${world.noted}` }] : []);
    if (url.includes("/comments?")) return reply([{ body: world.note }, { body: "готово" }]);
    if (url.includes("api.telegram.org")) return sent.push([url.split("/").at(-1), JSON.parse(init.body)]), reply({ ok: true });
    if (url.endsWith("/dispatches") && world.refuse) return reply({}, world.refuse);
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
  await post(tap(sent[1][1].reply_markup.inline_keyboard[0][0].callback_data));
  assert.deepEqual(dispatched, [["saltic-coder.yml", { model_version: "full-v0.2", train_args: "--grpo-minutes 150", from_version: "25", ticket: "1" }]]);
});

test("нет числа в config.toml — нет запуска", async () => {
  world.config = "[replay]\nminutes = 9\n";
  await assert.rejects(press(env, "go:gemma:self:full-v0.2:a"), /selfstudy\.minutes/);
  assert.deepEqual(dispatched, []);
});

test("лог: партия одной строкой, мусора нет, сбой сверху, влезает в сообщение", async () => {
  assert.match((await press(env, "log")).text, /Лога пока нет/);
  world.runs = [run(7, 1, "in_progress", { display_title: "saltic-coder full-v0.2 --grpo-minutes 150 №1" })];
  world.noted = 7;
  const where = "  этап 5/6: 8% · порция 1: 56%";
  const lines = [
    `${where} · ⚖ судья · партия 43 · задачи range-span 4/4, reverse~named_program 0/4 · решено 4/8 · собралось 4/8`,
    `${where} · шаг 43 · награда 0.5 · разброс 0.5345 · сила шага 0`,
    "Unsloth: Removed 1 out of 120 samples. This prevents NaN loss during training.",
    `  ⏱ этап 5/6: 14% · порция 1: 100% · порция закончена`,
    "torch.OutOfMemoryError: CUDA out of memory",
    "  этап 5/6 · шаг 10/90 (11%) · loss 0.41 · сила шага 1",
  ];
  const note = (l) => `**run**\n\n\`\`\`\n▶️ 5. обучение\n      ▓░░ 8%\n⬜ 6. бенч\nобновлено в 18:01\n\`\`\`\n\n\`\`\`\n${l.join("\n")}\n\`\`\``;
  world.note = note(lines);
  assert.equal(
    (await press(env, "log")).text,
    "🐣 Gemma full-v0.2 · обучение · 8% · 18:01\n❌ torch.OutOfMemoryError: CUDA out of memory\nпартия · решено · собралось\n43 · 4/8 · 4/8  ✗ reverse\nпорция закончена\nшаг 10/90 · ошибка 0.41",
  );
  world.note = note(Array(200).fill(lines[0].replace("reverse", "очень-длинное-имя-задачи-для-проверки-предела")));
  assert.ok((await press(env, "log")).text.length < 4096);
});

test("каждый ответ — новое сообщение; кнопка вышедшей версии и кнопка из старого меню не срабатывают", async () => {
  await post(tap("menu"));
  await post(tap("s:gemma:self"));
  assert.deepEqual(sent.map(([m]) => m), ["answerCallbackQuery", "sendMessage", "answerCallbackQuery", "sendMessage"]);
  const old = sent[3][1].reply_markup.inline_keyboard[0][0].callback_data;
  assert.match(old, /^go:gemma:self:full-v0\.2:\w{8}$/);
  world.tags["saltic-coder"].push("full-v0.2");
  assert.match((await press(env, old)).text, /full-v0\.2 уже есть/);
  assert.match((await press(env, "go:gemma:self:full-v0.3")).text, /из старого меню/);
  assert.deepEqual(dispatched, []);
});

test("v0.10 новее v0.9", async () => {
  world.tags["saltic-coder"] = ["full-v0.9", "full-v0.10", "full-v0.2"];
  assert.equal((await plan("gemma", "base")).version, "full-v0.11");
});

test("два нажатия сразу — один запуск", async () => {
  const [one, two] = [await fresh("s:granite:base"), await fresh("s:granite:base")];
  const said = await Promise.all([press(env, one), press(env, one), press(env, two)]);
  assert.equal(dispatched.length, 1);
  assert.equal(said.filter((v) => v.text.startsWith("🚀")).length, 1);
});

test("идёт прогон, запущенный мимо пульта, — второго нет", async () => {
  world.runs = [run(5, null, "in_progress")];
  assert.match((await press(env, await fresh("s:granite:base"))).text, /уже идёт: прогон 5/);
  assert.deepEqual(dispatched, []);
});

test("прогон упал — старая кнопка второй раз не срабатывает, новая работает", async () => {
  const old = await fresh("s:dory:base");
  await press(env, old);
  world.runs = [run(1, 1, "completed", { conclusion: "failure" })];
  assert.match((await press(env, old)).text, /уже сработала/);
  assert.equal(dispatched.length, 1);
  await press(env, await fresh("s:dory:base"));
  assert.deepEqual(dispatched.map(([, i]) => i.ticket), ["1", "2"]);
});

test("GitHub отказал — место сразу свободно; промолчал — занято 15 минут, потом свободно", async () => {
  world.refuse = 422;
  await assert.rejects(press(env, await fresh("s:granite:base")));
  world.refuse = 502;
  await assert.rejects(press(env, await fresh("s:granite:base")));
  world.refuse = null;
  assert.match((await press(env, await fresh("s:granite:base"))).text, /уже идёт/);
  env.JUDGE.kept.get("state").cur.at -= 16 * 60_000;
  await advance(env);
  assert.match(sent.at(-1)[1].text, /запуск пропал/);
  assert.match((await press(env, await fresh("s:granite:base"))).text, /^🚀/);
});

test("прогон дольше 6 часов: пока слежка переходит, место занято", async () => {
  await press(env, await fresh("s:granite:base"));
  world.runs = [run(1, 1, "completed", { conclusion: "success" })]; // передал слежку, версии ещё нет
  assert.match((await press(env, await fresh("s:gemma:base"))).text, /уже идёт/);
  world.runs.unshift(run(2, 1, "in_progress"));
  assert.match((await press(env, await fresh("s:gemma:base"))).text, /уже идёт: прогон 2/);
  assert.equal(dispatched.length, 1);
});

test("Dory: цена видна до запуска, самообучения нет", async () => {
  const view = await press(env, "s:dory:base");
  assert.match(view.text, /потолок \$2,80/);
  assert.equal(view.keys[0][0].text, "Запустить за деньги");
  await assert.rejects(plan("dory", "self"));
  await press(env, view.keys[0][0].callback_data);
  assert.deepEqual(dispatched, [["vast.yml", { look: "false", rehearse: "false", model_version: "full-v0.1", ticket: "1" }]]);
});

test("SmolLM запускается тем же путём, что Granite, со своей базой", async () => {
  await press(env, await fresh("s:smollm:base"));
  assert.deepEqual(dispatched, [["saltic-coder.yml", { model_version: "full-v0.1", train_args: "--model HuggingFaceTB/SmolLM3-3B", ticket: "1" }]]);
});

test("раунд: бесплатные новички по очереди, Dory не трогает, в конце таблица", async () => {
  const view = await press(env, "arena");
  assert.match(view.text, /1\. Gemma full-v0\.1: 24 из 50\nGranite: ещё не выходила\nDory: ещё не выходила/);
  assert.equal(view.keys[0][0].text, "Запустить раунд: Granite, SmolLM");
  await press(env, "round");
  assert.deepEqual(dispatched.map(([f]) => f), ["saltic-coder.yml"]);
  world.runs = [run(1, 1, "in_progress")];
  await Promise.all([advance(env), advance(env), press(env, "round")]);
  assert.equal(dispatched.length, 1);
  world.runs = [run(1, 1, "completed", { conclusion: "success" })];
  world.tags["saltic-coder-granite-4.2-3b"] = ["full-v0.1"];
  await advance(env);
  assert.match(dispatched[1][1].train_args, /SmolLM3/);
  world.runs = [run(2, 2, "completed", { conclusion: "success" }), ...world.runs];
  world.tags["saltic-coder-smollm3-3b"] = ["full-v0.1"];
  await advance(env);
  assert.match(sent.at(-1)[1].text, /^Раунд закончен/);
  assert.equal(dispatched.length, 2);
  const count = sent.length;
  await advance(env);
  assert.equal(sent.length, count);
});

test("арена: последняя версия слабее лучшей — видны обе", async () => {
  world.tags["saltic-coder"] = ["full-v0.1", "full-v0.2"];
  world.solved = { "full-v0.1": 29, "full-v0.2": 27 };
  assert.match((await press(env, "arena")).text, /^🏟 Арена, полный размер\nЛучший балл каждой модели\n\n1\. Gemma full-v0\.1: 29 из 50\n   последняя full-v0\.2: 27\nGranite/);
  world.solved["full-v0.2"] = 29; // ничья — на арене последняя
  assert.match((await press(env, "arena")).text, /1\. Gemma full-v0\.2: 29 из 50\nGranite/);
});

test("арена судит участника по его прогону, а не по последнему в списке", async () => {
  await press(env, "round");
  world.runs = [run(9, null, "completed", { conclusion: "success" }), run(1, 1, "completed", { conclusion: "failure" })];
  await advance(env);
  assert.match(sent.at(-1)[1].text, /Раунд остановлен: Granite/);
  assert.equal(dispatched.length, 1);
});

test("остановил раунд — таймер его не продолжает", async () => {
  delete world.tags["saltic-coder"];
  await press(env, "round");
  world.runs = [run(1, 1, "in_progress")];
  await Promise.all([press(env, "stop"), advance(env)]);
  world.runs = [run(1, 1, "completed", { conclusion: "success" })];
  world.tags["saltic-coder"] = ["full-v0.1"];
  await advance(env);
  assert.equal(dispatched.length, 1);
});
