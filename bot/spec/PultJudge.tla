---------------------------- MODULE PultJudge ----------------------------
(* Устройство пульта (bot/judge.js — действие Judge): замок, очередь и «кто сейчас учится» лежат в одном месте, у судьи
   (Cloudflare Durable Object): его решения неделимы и не устаревают. У каждого запуска свой номер,
   прогон GitHub несёт его в себе, и судят прогон только по его номеру.                           *)
EXTENDS Naturals, Sequences, FiniteSets

CONSTANTS MaxPress, MaxMsgs,
          Crashes,   \* сколько раз обработчик обрывался между шагами: запрос мог и не уйти
          Handoffs   \* сколько раз GitHub передаёт слежку новому прогону (прогон дольше 6 часов)

Models == {"gemma", "granite"}
Slots == {0, 1, 2}   \* 0 — таймер, 1 и 2 — нажатия
Free == [token |-> 0, m |-> "none", v |-> 0, by |-> "none", id |-> 0]
VARIABLES runs, pub, msgs, h, presses, passes, breaks, stopped, wrong,
          cur, used, known, round, queue, count
judge == <<cur, used, known, round, queue, count>>
vars == <<runs, pub, msgs, h, presses, passes, breaks, stopped, wrong, judge>>

Idle == [pc |-> "idle", kind |-> "none", id |-> 0, token |-> 0, fate |-> "none", seen |-> [m \in Models |-> 0], job |-> Free]
Max(S) == CHOOSE x \in S : \A y \in S : y <= x
Own(t) == {i \in 1..Len(runs) : runs[i].token = t}
Seen(t) == {i \in Own(t) : runs[i].st # "hid"}
Sending(t) == \E s \in Slots : h[s].pc = "send" /\ h[s].job.token = t

Init == /\ runs = <<>> /\ pub = [m \in Models |-> 0] /\ msgs = <<>> /\ h = [s \in Slots |-> Idle]
        /\ presses = 0 /\ passes = 0 /\ breaks = 0 /\ stopped = FALSE /\ wrong = {}
        /\ cur = Free /\ used = {} /\ known = [m \in Models |-> 0] /\ round = FALSE /\ queue = <<>> /\ count = 0

Open(m) == /\ Len(msgs) < MaxMsgs /\ msgs' = Append(msgs, [m |-> m, v |-> pub[m] + 1])
           /\ UNCHANGED <<runs, pub, h, presses, passes, stopped, wrong, judge, breaks>>
Press(s) == /\ s # 0 /\ h[s].pc = "idle" /\ presses < MaxPress /\ presses' = presses + 1
            /\ \E k \in {"go", "round", "stop"}, i \in 0..Len(msgs) :
                 /\ (k = "go") = (i # 0)
                 /\ h' = [h EXCEPT ![s] = [Idle EXCEPT !.pc = "look", !.kind = k, !.id = i, !.token = cur.token]]
            /\ UNCHANGED <<runs, pub, msgs, passes, stopped, wrong, judge, breaks>>
Tick == /\ h[0].pc = "idle" /\ (cur # Free \/ round)
        /\ h' = [h EXCEPT ![0] = [Idle EXCEPT !.pc = "look", !.kind = "tick", !.token = cur.token]]
        /\ UNCHANGED <<runs, pub, msgs, presses, passes, stopped, wrong, judge, breaks>>

(* Взгляд наружу: GitHub и Hugging Face. К моменту решения он может устареть, поэтому решение сверяет номер.
   Пропал: прогона с этим номером нет или слежку никто не подхватил 15 минут.                          *)
Fate(t) == IF t = 0 THEN {"free"}
           ELSE IF \E i \in Seen(t) : runs[i].st = "act" THEN {"act"}
           ELSE IF \E i \in Seen(t) : runs[i].st = "ok" /\ pub[runs[i].m] >= runs[i].v THEN {"ok"}
           ELSE IF \E i \in Seen(t) : runs[i].st = "bad" THEN {"bad"}
           ELSE IF Own(t) = Seen(t) /\ ~Sending(t) THEN {"wait", "lost"} ELSE {"wait"}
Look(s) == /\ h[s].pc = "look"
           /\ \E p \in {pub}, f \in Fate(h[s].token) : h' = [h EXCEPT ![s].pc = "judge", ![s].fate = f, ![s].seen = p]
           /\ UNCHANGED <<runs, pub, msgs, presses, passes, stopped, wrong, judge, breaks>>

(* Решение судьи — один неделимый шаг *)
Job(m, v, by, id) == [token |-> count + 1, m |-> m, v |-> v, by |-> by, id |-> id]
Judge(s) ==
  /\ h[s].pc = "judge"
  /\ LET a == h[s]
         valid == a.token = cur.token
         over == valid /\ a.fate \in {"ok", "bad", "lost"}
         free == cur = Free \/ over
         done == IF over /\ a.fate = "ok" THEN [known EXCEPT ![cur.m] = cur.v] ELSE known
         fell == over /\ cur.by = "arena" /\ a.fate # "ok"      \* участник упал: раунд стоит
         r0 == round /\ ~fell
         q0 == IF fell THEN <<>> ELSE queue
         next(m) == IF a.seen[m] > done[m] THEN a.seen[m] + 1 ELSE done[m] + 1
         fresh == IF next("gemma") = 1 THEN (IF next("granite") = 1 THEN <<"gemma", "granite">> ELSE <<"gemma">>)
                  ELSE IF next("granite") = 1 THEN <<"granite">> ELSE <<>>
         begin == a.kind = "round" /\ ~r0 /\ ~fell /\ fresh # <<>>
         r1 == IF a.kind = "stop" THEN FALSE ELSE r0 \/ begin
         new(m) == next(m) = 1      \* пока ждала очереди, модель могла уже выйти: её пропускаем
         q1 == IF a.kind = "stop" THEN <<>> ELSE SelectSeq(IF begin THEN fresh ELSE q0, new)
         mine == a.kind = "go" /\ free /\ a.id \notin used /\ msgs[a.id].v = next(msgs[a.id].m)
         race == ~mine /\ free /\ r1 /\ q1 # <<>>
         job == IF mine THEN Job(msgs[a.id].m, msgs[a.id].v, "go", a.id)
                ELSE IF race THEN Job(Head(q1), next(Head(q1)), "arena", 0) ELSE Free
     IN /\ cur' = IF mine \/ race THEN job ELSE IF over THEN Free ELSE cur
        /\ used' = IF mine THEN used \cup {a.id} ELSE used
        /\ known' = done
        /\ queue' = IF race THEN Tail(q1) ELSE q1
        /\ round' = (r1 /\ (race \/ q1 # <<>> \/ (cur.by = "arena" /\ ~over)))
        /\ count' = IF mine \/ race THEN count + 1 ELSE count
        /\ stopped' = IF a.kind = "stop" THEN TRUE ELSE IF begin THEN FALSE ELSE stopped
        /\ wrong' = IF over /\ cur.by = "arena" /\ a.fate # "lost"
                       /\ (a.fate = "ok") # (\E i \in Own(cur.token) : runs[i].st = "ok" /\ pub[cur.m] >= cur.v)
                    THEN wrong \cup {"verdict"} ELSE wrong
        /\ h' = [h EXCEPT ![s] = IF mine \/ race THEN [Idle EXCEPT !.pc = "send", !.job = job] ELSE Idle]
  /\ UNCHANGED <<runs, pub, msgs, presses, passes, breaks>>

Send(s) == /\ h[s].pc = "send"
           /\ LET j == h[s].job IN
              /\ runs' = Append(runs, [token |-> j.token, m |-> j.m, v |-> j.v, by |-> j.by, id |-> j.id, st |-> "hid"])
              /\ wrong' = IF j.by = "arena" /\ \E i \in 1..Len(runs) : runs[i].by = "arena" /\ runs[i].m = j.m
                               /\ (runs[i].st \in {"hid", "act"} \/ pub[j.m] >= runs[i].v) THEN wrong \cup {"twice"} ELSE wrong
           /\ h' = [h EXCEPT ![s] = Idle]
           /\ UNCHANGED <<pub, msgs, presses, passes, stopped, judge, breaks>>
\* GitHub точно не принял запрос: судье сразу говорят, что запуска не было
Refuse(s) == /\ h[s].pc = "send"
             /\ h' = [h EXCEPT ![s] = [Idle EXCEPT !.pc = "judge", !.kind = "tick", !.token = h[s].job.token,
                                                   !.fate = "lost", !.seen = pub]]
             /\ UNCHANGED <<runs, pub, msgs, presses, passes, stopped, wrong, judge, breaks>>
Break(s) == /\ breaks < Crashes /\ breaks' = breaks + 1 /\ h[s].pc # "idle" /\ h' = [h EXCEPT ![s] = Idle]
            /\ UNCHANGED <<runs, pub, msgs, presses, passes, stopped, wrong, judge>>

Appear(i) == /\ runs[i].st = "hid" /\ runs' = [runs EXCEPT ![i].st = "act"]
             /\ UNCHANGED <<pub, msgs, h, presses, passes, stopped, wrong, judge, breaks>>
Finish(i) == /\ runs[i].st = "act"
             /\ \/ /\ runs' = [runs EXCEPT ![i].st = "ok"] /\ UNCHANGED passes
                   /\ pub' = [pub EXCEPT ![runs[i].m] = IF runs[i].v > @ THEN runs[i].v ELSE @]
                \/ runs' = [runs EXCEPT ![i].st = "bad"] /\ UNCHANGED <<pub, passes>>
                \/ /\ passes < Handoffs /\ passes' = passes + 1 /\ UNCHANGED pub
                   /\ runs' = Append([runs EXCEPT ![i].st = "ok"], [runs[i] EXCEPT !.st = "hid", !.id = 0])
             /\ UNCHANGED <<msgs, h, presses, stopped, wrong, judge, breaks>>

Step(s) == Look(s) \/ Judge(s) \/ Send(s)
World == \E i \in 1..Len(runs) : Appear(i) \/ Finish(i)
Next == \/ \E m \in Models : Open(m)
        \/ \E s \in Slots : Press(s) \/ Step(s) \/ Refuse(s) \/ Break(s)
        \/ Tick \/ World
\* «пропал» когда-нибудь признаётся: 15 минут проходят
Lost(s) == h[s].pc = "look" /\ Look(s) /\ h'[s].fate = "lost"
Spec == Init /\ [][Next]_vars
Live == Spec /\ WF_vars(World) /\ WF_vars(Tick) /\ \A s \in Slots : WF_vars(Step(s)) /\ SF_vars(Lost(s)) /\ SF_vars(Judge(s))

OneRun == Cardinality({i \in 1..Len(runs) : runs[i].st \in {"hid", "act"}}) <= 1
OneButtonOneRun == \A b \in 1..Len(msgs) : Cardinality({i \in 1..Len(runs) : runs[i].id = b}) <= 1
ButtonKeepsVersion == \A i \in 1..Len(runs) : runs[i].id # 0 => runs[i].v = msgs[runs[i].id].v
ArenaJudgesOwn == "verdict" \notin wrong
ArenaNoRepeat == "twice" \notin wrong
StopMeansStop == stopped => ~round /\ queue = <<>>
RoundEnds == round ~> ~round
=============================================================================
