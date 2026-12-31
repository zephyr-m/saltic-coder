------------------------------- MODULE Pult -------------------------------
(* Пульт обучения ДО СУДЬИ (31.12.2026), здесь найдены шесть дыр: кнопки, замок и очередь в хранилище Cloudflare (KV),
   таймер раз в 10 минут, прогоны GitHub. Каждый await в коде — отдельный шаг, между шагами может
   случиться что угодно. Переключатели включают беды по одной: видно, что именно ломает правило.   *)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS MaxPress,  \* нажатий всего
          MaxMsgs,   \* сводок с кнопкой «Запустить» в чате
          MaxRuns,   \* прогонов всего
          MaxTicks,  \* срабатываний таймера
          OneByOne,  \* следующее нажатие только после ответа на прошлое
          Arena,     \* есть ли в сценарии кнопки арены
          Stale,     \* KV отдаёт старое значение (обновляется до минуты)
          Slow,      \* GitHub показывает прогон позже, чем истёк замок (3 минуты)
          Crash,     \* обработчик оборвался между шагами
          Handoff    \* прогон дольше 6 часов: GitHub передаёт слежку новому прогону

Models == {"gemma", "granite"}
None == "none"
Slots == {0, 1, 2}   \* 0 — таймер, 1 и 2 — нажатия, которые обрабатываются одновременно
VARIABLES runs, pub, kv, old, msgs, h, presses, ticks, stopped, wrong
vars == <<runs, pub, kv, old, msgs, h, presses, ticks, stopped, wrong>>

Idle == [pc |-> "idle", kind |-> None, m |-> None, seen |-> 0, id |-> 0, q |-> <<>>, race |-> None, last |-> None]
Range(s) == {s[i] : i \in 1..Len(s)}
Live(r) == r.st \in {"hid", "act"}
Visible == {i \in 1..Len(runs) : runs[i].st # "hid"}
Busy == \E i \in Visible : runs[i].st = "act"
Max(S) == CHOOSE x \in S : \A y \in S : y <= x
Last == IF Visible = {} THEN None ELSE runs[Max(Visible)].st
Read(f) == IF Stale THEN {kv[f], old[f]} ELSE {kv[f]}
Quiet == \A s \in Slots : h[s].pc = "idle"

Init == /\ runs = <<>> /\ pub = [m \in Models |-> 0]
        /\ kv = [lock |-> FALSE, queue |-> <<>>, racing |-> None] /\ old = kv
        /\ msgs = <<>> /\ h = [s \in Slots |-> Idle] /\ presses = 0 /\ ticks = 0
        /\ stopped = FALSE /\ wrong = {}

Go(s, pc) == h' = [h EXCEPT ![s].pc = pc]
Done(s) == h' = [h EXCEPT ![s] = Idle]
Put(f, v) == kv' = [kv EXCEPT ![f] = v] /\ old' = kv   \* старое ещё какое-то время видно

----------------------------------------------------------------------------
(* Человек *)
Open(m) == /\ Len(msgs) < MaxMsgs
           /\ msgs' = Append(msgs, [m |-> m, v |-> pub[m] + 1])
           /\ UNCHANGED <<runs, pub, kv, old, h, presses, ticks, stopped, wrong>>
Press(s) == /\ s # 0 /\ (OneByOne => Quiet) /\ h[s].pc = "idle" /\ presses < MaxPress /\ presses' = presses + 1
            /\ \/ \E i \in 1..Len(msgs) :
                    h' = [h EXCEPT ![s] = [Idle EXCEPT !.pc = "L_busy", !.kind = "go", !.m = msgs[i].m,
                                                       !.seen = msgs[i].v, !.id = i]]
               \/ Arena /\ \E m \in Models : pub[m] = 0
                    /\ h' = [h EXCEPT ![s] = [Idle EXCEPT !.pc = "R_queue", !.kind = "round"]]
               \/ Arena /\ kv.queue # <<>>
                    /\ h' = [h EXCEPT ![s] = [Idle EXCEPT !.pc = "S_queue", !.kind = "stop"]]
            /\ UNCHANGED <<runs, pub, kv, old, msgs, ticks, stopped, wrong>>

(* Кнопки арены *)
Fresh == IF pub["gemma"] = 0 THEN (IF pub["granite"] = 0 THEN <<"gemma", "granite">> ELSE <<"gemma">>)
         ELSE (IF pub["granite"] = 0 THEN <<"granite">> ELSE <<>>)
Round(s) == \/ /\ h[s].pc = "R_queue" /\ Put("queue", Fresh) /\ Go(s, "R_race") /\ stopped' = FALSE
               /\ UNCHANGED <<runs, pub, msgs, presses, ticks, wrong>>
            \/ /\ h[s].pc = "R_race" /\ Put("racing", None) /\ Go(s, "A_read")
               /\ UNCHANGED <<runs, pub, msgs, presses, ticks, stopped, wrong>>
Stop(s) == \/ /\ h[s].pc = "S_queue" /\ Put("queue", <<>>) /\ Go(s, "S_race")
              /\ UNCHANGED <<runs, pub, msgs, presses, ticks, stopped, wrong>>
           \/ /\ h[s].pc = "S_race" /\ Put("racing", None) /\ Done(s) /\ stopped' = TRUE
              /\ UNCHANGED <<runs, pub, msgs, presses, ticks, wrong>>

(* Таймер и advance() *)
Tick == /\ Arena /\ h[0].pc = "idle" /\ ticks < MaxTicks /\ ticks' = ticks + 1
        /\ (kv.queue # <<>> \/ kv.racing # None)
        /\ h' = [h EXCEPT ![0] = [Idle EXCEPT !.pc = "A_read", !.kind = "tick"]]
        /\ UNCHANGED <<runs, pub, kv, old, msgs, presses, stopped, wrong>>
RacerRuns(m) == {i \in 1..Len(runs) : runs[i].by = "arena" /\ runs[i].m = m}
RacerOk(m) == RacerRuns(m) # {} /\ runs[Max(RacerRuns(m))].st = "ok" /\ pub[m] > 0
Advance(s) ==
  \/ /\ h[s].pc = "A_read"
     /\ \E q \in Read("queue"), r \in Read("racing") :
          h' = [h EXCEPT ![s] = IF q = <<>> /\ r = None THEN Idle ELSE [@ EXCEPT !.pc = "A_runs", !.q = q, !.race = r]]
     /\ UNCHANGED <<runs, pub, kv, old, msgs, presses, ticks, stopped, wrong>>
  \/ /\ h[s].pc = "A_runs"
     /\ h' = [h EXCEPT ![s] = IF Busy THEN Idle ELSE [@ EXCEPT !.pc = "A_lock", !.last = Last]]
     /\ UNCHANGED <<runs, pub, kv, old, msgs, presses, ticks, stopped, wrong>>
  \/ /\ h[s].pc = "A_lock"
     /\ \E l \in Read("lock") :
          h' = [h EXCEPT ![s] = IF l THEN Idle ELSE [@ EXCEPT !.pc = "A_judge"]]
     /\ UNCHANGED <<runs, pub, kv, old, msgs, presses, ticks, stopped, wrong>>
  \/ /\ h[s].pc = "A_judge"
     /\ LET r == h[s].race   lost == r # None /\ h[s].last # "ok" IN
        /\ wrong' = IF r # None /\ RacerRuns(r) # {} /\ lost = RacerOk(r) THEN wrong \cup {"verdict"} ELSE wrong
        /\ IF lost \/ h[s].q = <<>>
           THEN kv' = [kv EXCEPT !.queue = IF lost THEN <<>> ELSE @, !.racing = None] /\ old' = kv /\ Done(s)
           ELSE h' = [h EXCEPT ![s].pc = "L_busy", ![s].m = Head(h[s].q)] /\ UNCHANGED <<kv, old>>
     /\ UNCHANGED <<runs, pub, msgs, presses, ticks, stopped>>
  \/ /\ h[s].pc = "A_queue" /\ Put("queue", Tail(h[s].q)) /\ Go(s, "A_race")
     /\ UNCHANGED <<runs, pub, msgs, presses, ticks, stopped, wrong>>
  \/ /\ h[s].pc = "A_race" /\ Put("racing", h[s].m) /\ Done(s)
     /\ UNCHANGED <<runs, pub, msgs, presses, ticks, stopped, wrong>>

(* launch() *)
Launch(s) ==
  \/ /\ h[s].pc = "L_busy" /\ (IF Busy THEN Done(s) ELSE Go(s, "L_lock"))
     /\ UNCHANGED <<runs, pub, kv, old, msgs, presses, ticks, stopped, wrong>>
  \/ /\ h[s].pc = "L_lock" /\ (\E l \in Read("lock") : IF l THEN Done(s) ELSE Go(s, "L_put"))
     /\ UNCHANGED <<runs, pub, kv, old, msgs, presses, ticks, stopped, wrong>>
  \/ /\ h[s].pc = "L_put" /\ Put("lock", TRUE) /\ Go(s, "L_plan")
     /\ UNCHANGED <<runs, pub, msgs, presses, ticks, stopped, wrong>>
  \/ /\ h[s].pc = "L_plan"
     /\ LET v == pub[h[s].m] + 1 IN
        IF h[s].seen # 0 /\ h[s].seen # v THEN Put("lock", FALSE) /\ Done(s)
        ELSE h' = [h EXCEPT ![s].pc = "L_send", ![s].last = v] /\ UNCHANGED <<kv, old>>
     /\ UNCHANGED <<runs, pub, msgs, presses, ticks, stopped, wrong>>
  \/ /\ h[s].pc = "L_send" /\ Len(runs) < MaxRuns
     /\ runs' = Append(runs, [m |-> h[s].m, v |-> h[s].last, st |-> "hid", diary |-> FALSE, id |-> h[s].id,
                              by |-> IF h[s].kind = "go" THEN "go" ELSE "arena"])
     /\ wrong' = IF h[s].kind # "go" /\ \E i \in 1..Len(runs) : runs[i].by = "arena" /\ runs[i].m = h[s].m
                      /\ (runs[i].st \in {"hid", "act"} \/ pub[h[s].m] >= runs[i].v)
                 THEN wrong \cup {"twice"} ELSE wrong
     /\ (IF h[s].kind = "go" THEN Done(s) ELSE Go(s, "A_queue"))
     /\ UNCHANGED <<pub, kv, old, msgs, presses, ticks, stopped>>

----------------------------------------------------------------------------
(* Внешний мир *)
Appear(i) == /\ runs[i].st = "hid" /\ runs' = [runs EXCEPT ![i].st = "act"]
             /\ UNCHANGED <<pub, kv, old, msgs, h, presses, ticks, stopped, wrong>>
Diary(i) == /\ runs[i].st = "act" /\ ~runs[i].diary /\ runs' = [runs EXCEPT ![i].diary = TRUE]
            /\ UNCHANGED <<pub, kv, old, msgs, h, presses, ticks, stopped, wrong>>
\* прогон идёт минуты и часы: за это время хранилище обновилось, обработчики закончили
Finish(i) == /\ runs[i].st = "act" /\ Quiet /\ old = kv
             /\ \/ /\ runs[i].diary /\ runs' = [runs EXCEPT ![i].st = "ok"]
                   /\ pub' = [pub EXCEPT ![runs[i].m] = IF runs[i].v > @ THEN runs[i].v ELSE @]
                \/ runs' = [runs EXCEPT ![i].st = "bad"] /\ UNCHANGED pub
                \/ /\ Handoff /\ runs[i].diary /\ Len(runs) < MaxRuns /\ UNCHANGED pub
                   /\ runs' = Append([runs EXCEPT ![i].st = "ok"], [runs[i] EXCEPT !.st = "hid", !.diary = FALSE, !.id = 0])
             /\ UNCHANGED <<kv, old, msgs, h, presses, ticks, stopped, wrong>>
Settle == /\ old # kv /\ old' = kv /\ UNCHANGED <<runs, pub, kv, msgs, h, presses, ticks, stopped, wrong>>
\* замок живёт 3 минуты; обработчик живёт секунды, поэтому при нём замок не истекает
Expire == /\ kv.lock /\ \A s \in Slots : h[s].pc = "idle"
          /\ (Slow \/ \A i \in 1..Len(runs) : runs[i].st # "hid")
          /\ kv' = [kv EXCEPT !.lock = FALSE] /\ old' = kv'
          /\ UNCHANGED <<runs, pub, msgs, h, presses, ticks, stopped, wrong>>
Break(s) == /\ Crash /\ h[s].pc # "idle" /\ Done(s)
            /\ UNCHANGED <<runs, pub, kv, old, msgs, presses, ticks, stopped, wrong>>

Step(s) == Round(s) \/ Stop(s) \/ Advance(s) \/ Launch(s)
Next == \/ \E m \in Models : Open(m)
        \/ \E s \in Slots : Press(s) \/ Step(s) \/ Break(s)
        \/ Tick \/ Settle \/ Expire
        \/ \E i \in 1..Len(runs) : Appear(i) \/ Diary(i) \/ Finish(i)
Spec == Init /\ [][Next]_vars

----------------------------------------------------------------------------
(* Правила *)
OneRun == Cardinality({i \in 1..Len(runs) : Live(runs[i])}) <= 1
OneButtonOneRun == \A b \in 1..Len(msgs) : Cardinality({i \in 1..Len(runs) : runs[i].id = b}) <= 1
ButtonKeepsVersion == \A i \in 1..Len(runs) : runs[i].id # 0 => runs[i].v = msgs[runs[i].id].v
Diaries == {i \in 1..Len(runs) : runs[i].diary}
\* «Что идёт»: сводка идущего прогона — его собственная
NowIsOwn == \A b \in Visible : runs[b].st = "act" /\ Diaries # {} /\ Max(Diaries) >= b => Max(Diaries) = b
\* «Лог», когда ничего не идёт: подписан последним прогоном — и лог его же
LogIsOwn == (Visible # {} /\ ~Busy /\ Diaries # {}) => Max(Diaries) >= Max(Visible)
ArenaJudgesOwn == "verdict" \notin wrong
ArenaNoRepeat == "twice" \notin wrong
StopMeansStop == (stopped /\ Quiet /\ old = kv) => kv.queue = <<>> /\ kv.racing = None
=============================================================================
