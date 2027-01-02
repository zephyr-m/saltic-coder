---
base_model: {{BASE}}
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
  - grpo
  - trl
  - unsloth
model-index:
  - name: saltic-coder-{{MODEL}}-full-v0.1
    results:
      - task:
          type: text-generation
          name: Генерация кода на Saltic
        dataset:
          type: saltic-bench-r1
          name: Saltic bench, ступень 1 (14 задач)
        metrics:
          - type: pass@1
            value: 0
            name: pass@1, %
          - type: pass@4
            value: 0
            name: pass@4, %
          - type: compile_rate
            value: 0
            name: собирается, %
---

<p align="center">
  <img src="https://raw.githubusercontent.com/zephyr-m/saltic-coder/main/docs/mascot.png" width="200" alt="Цыплёнок Saltic Coder машет крылышком">
</p>

# Saltic Coder · {{NAME}}

Маленькая модель, которая пишет программы на [Saltic](https://github.com/zephyr-m/saltic), языке программирования, который собирается в родной код процессора. Знание языка лежит в самой модели: документация и примеры в запросе не нужны.

**Сёстры:** [Gemma](https://huggingface.co/zephyr-m/saltic-coder) · [Granite](https://huggingface.co/zephyr-m/saltic-coder-granite-4.2-3b) · [SmolLM](https://huggingface.co/zephyr-m/saltic-coder-smollm3-3b). Данные, экзамен и код обучения: [GitHub](https://github.com/zephyr-m/saltic-coder).

- **Основа:** [{{BASE_NAME}}](https://huggingface.co/{{BASE}}).
- **Метод:** LoRA через Unsloth, r = 64, на бесплатной T4 в Kaggle.
- **Без размышлений:** модель сразу отвечает кодом.

## Запуск

Нужен [llama.cpp](https://github.com/ggml-org/llama.cpp). Модель скачается сама при первом запуске:

```bash
llama-server --hf-repo zephyr-m/saltic-coder-{{MODEL}} \
  --hf-file saltic-coder-{{MODEL}}-full-v0.1.BF16.gguf \
  -ngl 99 -c 4096 --temp 0{{FLAGS}}
```

Чат откроется на http://localhost:8080, там же API в формате OpenAI. Не хватает видеопамяти: замени `-ngl 99` на `-ngl 20`.

Спрашивай так, как модель учили: задача одной фразой и просьба ответить кодом.

````text
Напиши программу на Saltic, которая выводит сумму чисел от 1 до 100.
Ответь кодом в одном блоке ```saltic```
````

## Экзамен

50 задач, по 4 попытки на каждую. Каждый ответ собирает настоящий компилятор Saltic, программа запускается, и её вывод сверяется с правильным. Решено: верна хотя бы одна попытка. В обучении этих задач нет.

<!-- auto:unsolved -->
<!-- /auto:unsolved -->

<!-- auto:compare -->
<!-- /auto:compare -->

## Версии

| версия | что | решено: ступень 1 · все 50 | верных попыток: ступень 1 · все 50 | собирается: все 50 |
|---|---|---|---|---|

<!-- auto:tags -->
<!-- /auto:tags -->

## Файлы

| файл | что это | размер |
|---|---|---|
| `saltic-coder-{{MODEL}}-full-v0.1.BF16.gguf` | модель целиком, исходная точность | {{SIZE}} |
| `saltic-coder-{{MODEL}}-full-v0.1-lora/` | адаптер LoRA: надеть на основу самому или учить дальше | |

Сжатых версий нет: знание Saltic сидит в тонком слое, и сжатие бьёт по нему первым.

## Как училась

<!-- auto:chart -->
<!-- /auto:chart -->

## Что умеет плохо

- На свободный вопрос в чате может выдумать синтаксис: знание держится на формате запроса.
- Задачи посложнее (ступень 2) решает примерно в половине случаев или реже.
- 50 задач мало: разница в пару задач между версиями может быть случайной.

Лицензия Apache 2.0, как у основы.
