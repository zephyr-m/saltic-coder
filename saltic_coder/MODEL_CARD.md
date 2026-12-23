---
base_model: unsloth/gemma-4-E2B-it
base_model_relation: finetune
license: apache-2.0
language:
  - ru
  - en
library_name: gguf
pipeline_tag: text-generation
tags:
  - saltic
  - code
  - code-generation
  - gguf
  - lora
  - qlora
  - grpo
  - trl
  - unsloth
  - gemma4
model-index:
  - name: saltic-coder-gemma4-e2b-v0.4
    results:
      - task:
          type: text-generation
          name: Генерация кода на Saltic
        dataset:
          type: saltic-bench-r1
          name: Saltic bench, ступень 1 (14 задач)
        metrics:
          - type: pass@1
            value: 64.3
            name: pass@1, %
          - type: pass@4
            value: 78.6
            name: pass@4, %
          - type: compile_rate
            value: 82.1
            name: собирается, %
---

# Saltic Coder

**[Saltic](https://github.com/zephyr-m/saltic) — это язык программирования**, компилируемый в родной
код процессора. **Saltic Coder** — маленькая модель, которая пишет на нём программы.

Знание языка лежит в весах модели: документация и примеры в контекст не нужны.

- **База:** Gemma 4 E2B (около 2 млрд рабочих параметров) — `unsloth/gemma-4-E2B-it`.
- **Метод:** QLoRA через Unsloth, r = 16; у `v0.4-r64-sft` — r = 64, на бесплатной T4 в Kaggle.
- **Адаптер LoRA** лежит рядом, в папке `saltic-coder-gemma4-e2b-v0.4-lora/`.

## Файлы

| файл | точность | размер | когда брать |
|---|---|---|---|
| `saltic-coder-gemma4-e2b-v0.4.BF16.gguf` | полная (родная для Gemma) | 8,7 ГБ | **лучшее качество**; Saltic не смазан |
| `saltic-coder-gemma4-e2b-v0.4.Q8_0.gguf` | 8 бит | 5,0 ГБ | почти без потерь, если влезает |
| `saltic-coder-gemma4-e2b-v0.4.Q4_K_M.gguf` | 4 бита | 3,4 ГБ | влезает в 4 ГБ видеопамяти, но Saltic путает |
| `saltic-coder-gemma4-e2b-v0.4-r64-sft.*.gguf` | те же три | | другая ветка: ранг 64, только обучение с учителем (тег `v0.4-r64-sft`). **На ступени 1 сильнее всех: pass@1 68 %** |
| [v0.3](https://huggingface.co/Zephyr-M/saltic-coder/tree/v0.3), [v0.2](https://huggingface.co/Zephyr-M/saltic-coder/tree/v0.2) в тегах | те же три | | прошлые версии, для сравнения |

В `main` лежит последняя версия; прошлые — в тегах `v0.2`, `v0.3`, `v0.4-r64-sft`… (Files → ветка/тег).

Знание Saltic сидит в тонком слое адаптера, и сжатие бьёт по нему первым. Если Q4 путает
синтаксис, сравни с Q8 и BF16 на той же задаче.

## Версии

| версия | что | бенч: решено | pass@1 | собирается |
|---|---|---|---|---|
| **v0.4** | второй круг самообучения поверх v0.3 (GRPO, 2,5 ч), r = 16 | **11 / 14** | **64 %** | **82 %** |
| v0.4-r64-sft | с базы заново, адаптер r = 64 (~96 млн параметров вместо ~24), те же данные, что у v0.1 + v0.2 (программы ×3), 634 шага | 11 / 14 | 68 % | 89 % |
| v0.3 | самообучение v0.2 с компилятором (GRPO, 2,5 ч): 205 задач и 408 починок по настоящей ошибке компилятора; вес адаптера тот же | 11 / 14 | 57 % | 86 % |
| v0.2 | доучивание v0.1: 205 учебных программ с выводом через `io.show` ×3 + 400 старых примеров, 127 шагов, 34 мин | 11 / 14 | 50 % | 73 % |
| v0.1 | весь код на Saltic: ~200 тыс. строк, 4 466 примеров «файл» и «навык» | 0 / 14 | 0 % | 39 % |
| база | Gemma 4 E2B без обучения | 0 / 14 | 0 % | 0 % |

v0.1 писала логику верно, но отдавала результат через `out`, а не печатала его, и выдумывала
синтаксис. 205 коротких канонических программ это исправили.

## Графики

Каждый прогон сам рисует графики в `charts/`: ошибку при обучении, награду при самообучении.

![v0.4: второй круг самообучения](https://huggingface.co/Zephyr-M/saltic-coder/resolve/main/charts/saltic-coder-gemma4-e2b-v0.4.png)

**Поправка 23.12.2026.** Раньше здесь было написано, что v0.4 — самообучение поверх ранга 64. Это
неверно: из-за ошибки запуска прогон взял адаптер v0.3 (r = 16). Сами файлы и цифры бенча верные.

Ранг 64 одним обучением с учителем обошёл ранг 16 с самообучением. Второй круг самообучения
поверх v0.3 поднял pass@1 с 57 до 64 %: `reverse` решается 4 из 4 (было 1), `wallet-error` — 4 из 4
(было 2), `gcd` — 2 (было 0); просели `join` (3 → 1) и `primes` (1 → 0).

![v0.3: самообучение — средняя награда растёт с 0,44 до 0,62](https://huggingface.co/Zephyr-M/saltic-coder/resolve/main/charts/saltic-coder-gemma4-e2b-v0.3.png)

v0.3 решила столько же задач бенча, но другие: строковые `words`, `reverse` и `join`, которых v0.2
не умела, теперь решены, а `fizzbuzz`, `lamp-enum` и `gcd` она забыла — подмешать их в следующее обучение.

![v0.2: доучивание на учебных программах](https://huggingface.co/Zephyr-M/saltic-coder/resolve/main/charts/saltic-coder-gemma4-e2b-v0.2.png)

## Бенч

Ступень 1 — 14 задач: функции, циклы, Box, enum, ошибки и `rescue`. Ступень 2 (с v0.4) —
ещё 36 задач посложнее, без пересечения с учебными программами. Судят только компилятор Saltic
и вывод программы, человек ничего не оценивает. На задачу — 4 ответа, решено = прошёл хотя бы один.

v0.4 на всех 50: решено 29, pass@1 41 %, собирается 78 %; ступень 2 — 18 из 36, pass@1 32 %.
Не решает `fizzbuzz` и `lamp-enum` (как v0.3), на ступени 2 — строки (`swapcase`, `snake-case`,
`common-prefix`, `pangram`), скобки, спираль и задачи на массивы (`kadane`, `leaders`, `equilibrium`).

## Запуск — скопируй одну строку

Модель скачается сама при первом запуске, дальше берётся из кэша. Потом открой
http://localhost:8080 — там чат, температура уже 0. Это же адрес API в формате OpenAI:
`http://localhost:8080/v1/chat/completions`.

**Q4 — 3,4 ГБ, влезает в 4 ГБ видеопамяти:**

```bash
llama-server --hf-repo Zephyr-M/saltic-coder --hf-file saltic-coder-gemma4-e2b-v0.4.Q4_K_M.gguf -ngl 99 -c 4096 --temp 0
```

**Q8 — 5 ГБ, почти без потерь:**

```bash
llama-server --hf-repo Zephyr-M/saltic-coder --hf-file saltic-coder-gemma4-e2b-v0.4.Q8_0.gguf -ngl 99 -c 4096 --temp 0
```

**BF16 — 8,7 ГБ, полная точность:**

```bash
llama-server --hf-repo Zephyr-M/saltic-coder --hf-file saltic-coder-gemma4-e2b-v0.4.BF16.gguf -ngl 99 -c 4096 --temp 0
```

Видеопамяти меньше, чем весит файл, — замени `-ngl 99` на `-ngl 20`: часть слоёв уйдёт на процессор.

**NixOS, без установки llama.cpp** — то же самое через `nix shell`, например Q8:

```bash
nix shell nixpkgs#llama-cpp -c llama-server --hf-repo Zephyr-M/saltic-coder --hf-file saltic-coder-gemma4-e2b-v0.4.Q8_0.gguf -ngl 99 -c 4096 --temp 0
```

**Как спрашивать** — так же, как учили: задача одной фразой, в конце «Ответь кодом в одном блоке
```saltic```», без режима рассуждений. Например:

```text
Напиши программу на Saltic, которая выводит сумму чисел от 1 до 100. Ответь кодом в одном блоке ```saltic```
```

## Известные ограничения

- Знание пока держится на формате запроса: на свободный вопрос в чате модель может уйти в
  выдуманный синтаксис (`out` вместо `io.show`, диапазон в `drum`, переменная без `@`).
- Забывание: самообучение подтянуло строки, но выбило `fizzbuzz`, `lamp-enum` и `gcd`.
- 14 задач бенча — мало; бенч растёт вместе с языком.

## Откуда

Данные, бенч и обучение — [zephyr-m/saltic-coder](https://github.com/zephyr-m/saltic-coder)
(Actions → saltic-coder). Лицензия — Apache 2.0, как у Gemma 4.
