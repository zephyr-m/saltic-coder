// Судья пульта: замок, очередь раунда и «кто сейчас учится» — в одном месте, решение — один неделимый шаг.
// decide() — это действие Judge из spec/PultJudge.tla, шаг в шаг: меняешь здесь — меняй там и гоняй TLC.
export const EMPTY = { cur: null, used: [], known: {}, round: false, queue: [], count: 0 };

const order = (tag) => tag.match(/\d+/g).map(Number);
export const newer = (a, b) => order(b)[0] - order(a)[0] || order(b)[1] - order(a)[1];

// Следующая версия после последней из виденных на Hugging Face и уже доученных.
export function next(...tags) {
  const [last] = tags.filter(Boolean).sort(newer);
  if (!last) return "full-v0.1";
  const [major, minor] = order(last);
  return `full-v${major}.${minor + 1}`;
}

// ask: { kind, token, fate, foreign, seen, fresh, id, model, stage, version }
//   token   — номер запуска, про который смотрели наружу; за это время судья мог уйти вперёд
//   fate    — что с ним: free, act, wait, ok, bad, lost
//   foreign — идёт прогон, который запускали мимо пульта
//   seen    — последняя полная версия каждой модели, fresh — кто может выйти на арену
export function decide(state, ask, now = Date.now()) {
  const { cur } = state;
  const over = cur && ask.token === cur.token && ["ok", "bad", "lost"].includes(ask.fate);
  const free = (!cur || over) && !ask.foreign;
  const known = over && ask.fate === "ok" ? { ...state.known, [cur.model]: cur.version } : state.known;
  const fell = over && cur.by === "arena" && ask.fate !== "ok"; // участник упал — раунд стоит
  const following = (model) => next(ask.seen[model], known[model]);
  const isNew = (model) => !ask.seen[model] && !known[model]; // пока ждала, могла уже выйти
  const fresh = (ask.fresh ?? []).filter(isNew);

  let round = state.round && !fell;
  let queue = fell ? [] : state.queue;
  const begin = ask.kind === "round" && !round && !fell && fresh.length > 0;
  if (begin) [round, queue] = [true, fresh];
  if (ask.kind === "stop") [round, queue] = [false, []];
  queue = queue.filter(isNew);

  let refused = null;
  if (ask.kind === "go") {
    if (state.used.includes(ask.id)) refused = "used";
    else if (!free) refused = "busy";
    else if (ask.version !== following(ask.model)) refused = "stale";
  }
  const token = state.count + 1;
  let job = null;
  if (ask.kind === "go" && !refused)
    job = { token, model: ask.model, stage: ask.stage, version: ask.version, by: "go", at: now };
  else if (free && round && queue.length)
    job = { token, model: queue[0], stage: "base", version: following(queue[0]), by: "arena", at: now };
  if (job?.by === "arena") queue = queue.slice(1);

  round = round && (Boolean(job?.by === "arena") || queue.length > 0 || (cur?.by === "arena" && !over));
  const news = [];
  if (over && ask.fate === "lost") news.push({ what: "lost", run: cur });
  if (fell && state.round) news.push({ what: "fell", run: cur });
  if (state.round && !round && !fell && ask.kind !== "stop") news.push({ what: "finished" });
  return {
    state: {
      cur: job ?? (over ? null : cur),
      used: job?.by === "go" ? [...state.used, ask.id].slice(-1000) : state.used,
      known,
      round,
      queue,
      count: job ? token : state.count,
    },
    job,
    refused,
    news,
  };
}

// Durable Object: пока он читает и пишет, другие запросы к нему ждут, поэтому решение не разорвать.
export class Judge {
  constructor(ctx) {
    this.ctx = ctx;
  }
  async fetch(request) {
    const state = { ...EMPTY, ...(await this.ctx.storage.get("state")) };
    if (request.method === "GET") return Response.json(state);
    const got = decide(state, await request.json());
    await this.ctx.storage.put("state", got.state);
    return Response.json(got);
  }
}
