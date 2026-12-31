// Пульт обучения в Телеграме: кнопки → GitHub Actions → Kaggle. Сам ничего не учит и чисел не хранит:
// они в saltic_coder/config.toml. Работает на Cloudflare Workers, просыпается от нажатия и раз в 10 минут.
const REPO = "zephyr-m/saltic-coder";
const HF = "https://huggingface.co";
const BUSY = ["queued", "in_progress", "waiting", "requested", "pending"];

export const MODELS = {
  gemma: { name: "Gemma", hf: "saltic-coder", args: "" },
  granite: { name: "Granite", hf: "saltic-coder-granite-4.2-3b", args: "--model ibm-granite/granite-4.2-3b" },
  dory: { name: "Dory", hf: "saltic-coder-dory-2.0-4b", paid: true },
  smollm: {
    name: "SmolLM",
    hf: "saltic-coder-smollm3-3b",
    args: "--model HuggingFaceTB/SmolLM3-3B",
    wait: "SmolLM пока не готова: у неё другая разметка чата, сначала нужна правка кода.",
  },
};
const STAGES = { base: "обучение с нуля", self: "самообучение" };

const row = (...buttons) => buttons.map(([text, data]) => ({ text, callback_data: data }));
const BACK = row(["Назад", "menu"]);

async function json(url, init) {
  const got = await fetch(url, init);
  if (!got.ok) throw new Error(`${new URL(url).host} ответил ${got.status}`);
  return got.status === 204 ? null : got.json();
}

const github = (env, path, init = {}) =>
  json(`https://api.github.com/repos/${REPO}/${path}`, {
    ...init,
    headers: {
      Authorization: `Bearer ${env.GITHUB_TOKEN}`,
      Accept: "application/vnd.github+json",
      "User-Agent": "saltic-coder-bot",
    },
  });

const telegram = (env, method, body) =>
  json(`https://api.telegram.org/bot${env.TELEGRAM_BOT_TOKEN}/${method}`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });

// Последние прогоны обучения; занято — если хоть один не закончен (и платный тоже).
async function runs(env) {
  const all = await Promise.all(
    ["saltic-coder.yml", "vast.yml"].map((f) => github(env, `actions/workflows/${f}/runs?per_page=5`)),
  );
  const list = all.flatMap((x) => x.workflow_runs);
  return { busy: list.find((r) => BUSY.includes(r.status)), last: all[0].workflow_runs[0] };
}

const order = (tag) => tag.match(/\d+/g).map(Number);
const newer = (a, b) => order(b)[0] - order(a)[0] || order(b)[1] - order(a)[1];

// Полные версии модели на Hugging Face, свежая первой. Репозитория ещё нет — пусто.
async function versions(model) {
  const got = await fetch(`${HF}/api/models/zephyr-m/${MODELS[model].hf}/refs`);
  if ([401, 404].includes(got.status)) return [];
  if (!got.ok) throw new Error(`Hugging Face ответил ${got.status}`);
  const { tags } = await got.json();
  return tags.map((t) => t.name).filter((t) => /^full-v\d+\.\d+$/.test(t)).sort(newer);
}

// Балл версии: на Hugging Face лежат задачи бенча, решена — если прошла хоть одна попытка.
async function score(model, tag) {
  const got = await fetch(`${HF}/zephyr-m/${MODELS[model].hf}/raw/${tag}/bench/${tag}.json`);
  if (got.status === 404) return null;
  if (!got.ok) throw new Error(`Hugging Face ответил ${got.status}`);
  const { tasks } = await got.json();
  return { solved: tasks.filter((t) => t.passed > 0).length, tasks: tasks.length };
}

// Номер ноутбука Kaggle, где лежит адаптер этой версии: он в подписи коммита на Hugging Face.
async function notebook(model, tag) {
  const commits = await json(`${HF}/api/models/zephyr-m/${MODELS[model].hf}/commits/${tag}?limit=5`);
  const found = commits.map((c) => c.title.match(/версия Kaggle (\d+)/)).find(Boolean);
  if (!found) throw new Error(`у ${tag} не найден номер ноутбука Kaggle`);
  return found[1];
}

function next(tags) {
  if (!tags.length) return "full-v0.1";
  const [major, minor] = order(tags[0]);
  return `full-v${major}.${minor + 1}`;
}

// Число из config.toml в main: раздел и имя. Не прочиталось — запуска не будет, своего значения бот не подставит.
async function setting(section, key) {
  const got = await fetch(`https://raw.githubusercontent.com/${REPO}/main/saltic_coder/config.toml`);
  const part = got.ok ? `\n${await got.text()}`.split(`\n[${section}]`)[1]?.split("\n[")[0] : "";
  const found = part?.match(new RegExp(`^${key}\\s*=\\s*([\\d.]+)`, "m"));
  if (!found) throw new Error(`в config.toml не прочитано ${section}.${key}`);
  return Number(found[1]);
}

async function menu(env) {
  const { busy } = await runs(env);
  return {
    text: `Кого учим?\n${busy ? `Сейчас занято: ${busy.display_title}` : "Kaggle свободен"}`,
    keys: [
      row(["Gemma", "m:gemma"], ["Granite", "m:granite"]),
      row(["Dory", "m:dory"], ["SmolLM", "m:smollm"]),
      row(["🏟 Арена", "arena"]),
      row(["Что сейчас идёт", "now"], ["📜 Лог", "log"]),
    ],
  };
}

async function pick(model) {
  const { name, wait, paid } = MODELS[model];
  if (wait) return { text: wait, keys: [BACK] };
  const [tag] = await versions(model);
  const got = tag && (await score(model, tag));
  const past = tag ? `Последняя версия: ${tag}${got ? `, ${got.solved} из ${got.tasks}` : ""}` : "Полных версий ещё нет";
  const keys = [row(["Обучение с нуля", `s:${model}:base`])];
  if (tag && !paid) keys[0].push(...row(["Самообучение", `s:${model}:self`]));
  return { text: `${name}. ${past}\nКакой этап?`, keys: [...keys, BACK] };
}

// Что именно уйдёт в GitHub. Одна и та же сборка и для сводки, и для запуска.
export async function plan(model, stage) {
  const { name, args, paid, wait } = MODELS[model];
  if (wait) throw new Error(wait);
  const tags = await versions(model);
  const version = next(tags);
  if (paid) {
    if (stage !== "base") throw new Error(`${name}: самообучения пока нет`);
    const usd = (await setting("vast", "max_usd")).toFixed(2).replace(".", ",");
    const lines = ["На Kaggle не хватает памяти", `Аренда Vast.ai, потолок $${usd}`];
    const inputs = { look: "false", rehearse: "false", model_version: version };
    return { name, version, stage, paid, lines, workflow: "vast.yml", inputs };
  }
  const inputs = { model_version: version, train_args: args };
  const lines = [];
  if (stage === "self") {
    if (!tags.length) throw new Error(`${name}: сначала обучение с нуля`);
    inputs.from_version = await notebook(model, tags[0]);
    const minutes = await setting("selfstudy", "minutes");
    inputs.train_args = `${args} --grpo-minutes ${minutes}`.trim();
    lines.push(`Поверх ${tags[0]}, ${minutes} минут`);
  }
  lines.push("Без сжатия, числа из config.toml", "Kaggle, бесплатно");
  return { name, version, stage, lines, workflow: "saltic-coder.yml", inputs };
}

async function confirm(model, stage) {
  const p = await plan(model, stage);
  return {
    text: `${p.name} ${p.version}, ${STAGES[stage]}\n${p.lines.join("\n")}`,
    keys: [row([p.paid ? "Запустить за деньги" : "Запустить", `go:${model}:${stage}:${p.version}`], ["Отмена", "menu"])],
  };
}

// Запуск. Второе нажатие подряд и занятый Kaggle отсекаются до GitHub.
async function launch(env, model, stage, seen) {
  const { busy } = await runs(env);
  if (busy) return { ok: false, text: `Не запускаю, уже идёт: ${busy.display_title}` };
  if (await env.STATE.get("lock")) return { ok: false, text: "Уже запускаю, подожди пару минут" };
  await env.STATE.put("lock", "1", { expirationTtl: 180 });
  try {
    const p = await plan(model, stage);
    // старые сводки остаются в чате: кнопка из вчерашней не должна запустить уже другую версию
    if (seen && seen !== p.version) {
      await env.STATE.delete("lock");
      return { ok: false, text: `Эта кнопка от ${seen}, она уже есть. Открой модель заново, следующая — ${p.version}` };
    }
    const body = JSON.stringify({ ref: "main", inputs: p.inputs });
    await github(env, `actions/workflows/${p.workflow}/dispatches`, { method: "POST", body });
    return { ok: true, text: `🚀 ${p.name} ${p.version}, ${STAGES[stage]}: отправлено в GitHub` };
  } catch (e) {
    await env.STATE.delete("lock");
    throw e;
  }
}

async function table() {
  const rows = await Promise.all(
    Object.entries(MODELS).map(async ([id, { name }]) => {
      const tags = await versions(id);
      const all = await Promise.all(tags.map(async (tag) => ({ tag, got: await score(id, tag) })));
      const best = all.filter((x) => x.got).sort((a, b) => b.got.solved - a.got.solved)[0];
      return { id, name, tags, best };
    }),
  );
  const done = rows.filter((r) => r.best).sort((a, b) => b.best.got.solved - a.best.got.solved);
  const lines = done.map(
    (r, i) => `${i + 1}. ${r.name} ${r.best.tag}: ${r.best.got.solved} из ${r.best.got.tasks}`,
  );
  lines.push(...rows.filter((r) => !r.best).map((r) => `${r.name}: ${r.tags.length ? "балла нет" : "ещё не выходила"}`));
  const fresh = rows.filter((r) => !r.tags.length && !MODELS[r.id].paid && !MODELS[r.id].wait).map((r) => r.id);
  return { text: `🏟 Арена, полный размер\n${lines.join("\n")}`, fresh };
}

const queue = async (env) => JSON.parse((await env.STATE.get("queue")) || "[]");

async function arena(env) {
  const [{ text, fresh }, waiting] = await Promise.all([table(), queue(env)]);
  const names = (ids) => ids.map((id) => MODELS[id].name).join(", ");
  if (waiting.length)
    return { text: `${text}\n\nРаунд идёт, ждут: ${names(waiting)}`, keys: [row(["Остановить раунд", "stop"]), BACK] };
  const keys = fresh.length ? [row([`Запустить раунд: ${names(fresh)}`, "round"])] : [];
  return { text: fresh.length ? text : `${text}\n\nНовых участников нет`, keys: [...keys, BACK] };
}

async function round(env) {
  const { fresh } = await table();
  await env.STATE.put("queue", JSON.stringify(fresh));
  await env.STATE.delete("racing");
  await advance(env);
  return arena(env);
}

// Раз в 10 минут: Kaggle свободен — следующий из очереди. Прошлый участник упал — раунд стоит.
export async function advance(env) {
  const waiting = await queue(env);
  const racing = await env.STATE.get("racing");
  if (!waiting.length && !racing) return;
  const { busy, last } = await runs(env);
  if (busy || (await env.STATE.get("lock"))) return;
  const say = (text) => telegram(env, "sendMessage", { chat_id: env.TELEGRAM_CHAT_ID, text });
  if (racing && last?.conclusion !== "success") {
    await env.STATE.delete("queue");
    await env.STATE.delete("racing");
    await say(`🏟 Раунд остановлен: ${MODELS[racing].name} не дошла до конца\n${last?.html_url ?? ""}`);
    return;
  }
  if (!waiting.length) {
    await env.STATE.delete("racing");
    await say(`Раунд закончен\n\n${(await table()).text}`);
    return;
  }
  const [model, ...rest] = waiting;
  const got = await launch(env, model, "base");
  if (!got.ok) return;
  await env.STATE.put("queue", JSON.stringify(rest));
  await env.STATE.put("racing", model);
  await say(got.text);
}

// Задача GitHub, где launch.py ведёт сводку именно этого прогона: она заведена после его старта.
// Просто «последняя открытая» не годится: от оборванного прогона остаётся открытой чужая.
async function diary(env, run) {
  const [issue] = await github(env, "issues?labels=saltic-coder&state=all&per_page=1");
  return issue && (!run || Date.parse(issue.created_at) >= Date.parse(run.created_at)) ? issue : null;
}

// Живая сводка прогона.
async function now(env) {
  const { busy } = await runs(env);
  if (!busy) return { text: "Сейчас ничего не идёт", keys: [BACK] };
  const issue = await diary(env, busy);
  const notes = issue ? await github(env, `issues/${issue.number}/comments?per_page=100`) : [];
  const brief = notes.at(-1)?.body.match(/```\n([\s\S]*?)\n```/)?.[1] ?? "Только запустился, сводки ещё нет";
  return { text: `${busy.display_title}\n\n${brief.slice(0, 3000)}\n\n${busy.html_url}`, keys: [row(["Обновить", "now"]), BACK] };
}

// Лог для чата: партия — одна короткая строка, наши строки хода остаются, мусор библиотек выпадает.
// Сбои не фильтруются никогда и идут отдельно, сверху.
const CRASH =
  /^\S*(?:Error|Exception|Interrupt)\b|^Traceback|out of memory|^Killed|(?:loss|награда|разброс|сила шага) nan/i;
const OURS = /^(?:[·⏱▶✓✗🔬📈🎓⚖]|этап|ЭТАП|бенч|замер|стажировка|порция|ПРОВЕРКА|шаг)/u;
export function digest(tail) {
  const crashes = [];
  const steps = [];
  let table = false;
  for (const raw of tail.split("\n")) {
    const line = raw.trim();
    if (CRASH.test(line)) crashes.push(`❌ ${line.slice(0, 300)}`);
    if (!OURS.test(line)) continue;
    const batch = line.match(/партия (\d+) · задачи (.+?) · решено (\d+\/\d+) · собралось (\d+\/\d+)/);
    const step = line.match(/шаг (\d+\/\d+) \(\d+%\) · (eval_loss|loss) ([\d.]+)/);
    if (batch) {
      const zero = batch[2].split(", ").filter((t) => / 0\/\d+$/.test(t)).map((t) => t.split(/[~ ]/)[0]);
      const failed = zero.length ? `  ✗ ${[...new Set(zero)].join(", ")}` : "";
      steps.push(`${batch[1]} · ${batch[3]} · ${batch[4]}${failed}`);
      table = true;
    } else if (step) steps.push(`шаг ${step[1]} · ошибка${step[2] === "eval_loss" ? " на незнакомых" : ""} ${step[3]}`);
    else if (!/· награда /.test(line))
      steps.push(line.replace(/^[·⏱] /, "").replace(/^этап \d\/\d(?:: \d+%)? · (?:порция \d+: \d+% · )?/, "").slice(0, 200));
  }
  return { crashes: crashes.slice(-5), steps, table };
}

// Хвост лога (launch.py держит его в задаче GitHub) одним сообщением. Прогон закончен — лог последнего.
async function log(env) {
  const keys = [row(["Обновить", "log"]), BACK];
  const { busy, last } = await runs(env);
  const issue = await diary(env, busy);
  const notes = issue ? await github(env, `issues/${issue.number}/comments?per_page=100`) : [];
  const note = notes.findLast((n) => n.body.includes("\n```\n\n```\n"));
  if (!note) return { text: "Лога пока нет: прогон ещё не начал писать", keys };
  const [brief, tail] = note.body.split("\n```\n\n```\n");
  const title = `${issue.title} ${(busy ?? last)?.display_title ?? ""}`;
  const model = Object.values(MODELS).find((m) => title.includes(m.name) || (m.args && title.includes(m.args)));
  const head = [
    `🐣 ${[(model ?? MODELS.gemma).name, title.match(/full-v\d+\.\d+/)?.[0]].filter(Boolean).join(" ")}`,
    brief.match(/▶️ (?:\d+\. )?(.+)/)?.[1],
    brief.match(/▶️.*\n\s*[▓░]+ (\d+%)/)?.[1],
    brief.match(/обновлено в ([\d:]+)/)?.[1],
  ];
  const { crashes, steps, table } = digest(tail.replace(/\n```\s*$/, ""));
  const top = [head.filter(Boolean).join(" · "), ...crashes, ...(table ? ["партия · решено · собралось"] : [])].join("\n");
  while (steps.length && top.length + steps.join("\n").length > 4000) steps.shift(); // предел Телеграма — 4096
  return { text: `${top}\n${steps.join("\n") || "Строк хода пока нет"}`, keys };
}

export async function press(env, data) {
  const [what, model, stage, seen] = data.split(":");
  if (model && (!Object.hasOwn(MODELS, model) || (stage && !Object.hasOwn(STAGES, stage)))) return menu(env);
  if (what === "m") return pick(model);
  if (what === "s") return confirm(model, stage);
  if (what === "go") return { text: (await launch(env, model, stage, seen)).text, keys: [row(["Что сейчас идёт", "now"]), BACK] };
  if (what === "arena") return arena(env);
  if (what === "log") return log(env);
  if (what === "round") return round(env);
  if (what === "stop") {
    await env.STATE.delete("queue");
    await env.STATE.delete("racing");
    return { text: "Раунд остановлен. Кто уже учится, доучится.", keys: [BACK] };
  }
  return what === "now" ? now(env) : menu(env);
}

async function answer(env, update) {
  const tap = update.callback_query;
  const from = tap?.from ?? update.message?.from;
  const chat = tap?.message?.chat ?? update.message?.chat;
  const mine = [from?.id, chat?.id].every((id) => String(id) === String(env.TELEGRAM_CHAT_ID));
  if (!mine || (!tap && !/^\/(start|menu)\b/.test(update.message?.text ?? ""))) return;
  if (tap) await telegram(env, "answerCallbackQuery", { callback_query_id: tap.id }).catch(() => {});
  let view;
  try {
    view = await press(env, tap?.data ?? "menu");
  } catch (e) {
    view = { text: `❌ Не вышло: ${e.message}`, keys: [BACK] };
  }
  const body = { chat_id: chat.id, text: view.text, reply_markup: { inline_keyboard: view.keys } };
  // Каждый ответ — новое сообщение, старые не правим (Зефир, 31.12)
  await telegram(env, "sendMessage", body);
}

export default {
  async fetch(request, env, ctx) {
    const secret = request.headers.get("X-Telegram-Bot-Api-Secret-Token");
    if (request.method !== "POST" || !env.WEBHOOK_SECRET || secret !== env.WEBHOOK_SECRET)
      return new Response("нет", { status: 403 });
    ctx.waitUntil(answer(env, await request.json()));
    return new Response("ok");
  },
  async scheduled(event, env, ctx) {
    ctx.waitUntil(advance(env));
  },
};
