<p align="center">
  <img src="docs/mascot.png" width="220" alt="Цыплёнок Saltic Coder машет крылышком">
</p>

<h1 align="center">Saltic Coder</h1>

<p align="center">
  Маленькие модели, которые пишут на языке <a href="https://github.com/zephyr-m/saltic">Saltic</a>.<br>
  Скачал один раз, и работает у тебя на компьютере без интернета.
</p>

<p align="center">
  <a href="https://huggingface.co/zephyr-m">🤗 Все модели на Hugging Face</a> ·
  <a href="https://saltic.dev">🕷️ saltic.dev</a> ·
  <a href="saltic_coder/README.md">📖 Как это устроено</a>
</p>

**Модель врёт, компилятор нет.** Каждый ответ собирает настоящий компилятор Saltic, программа запускается, и её вывод сверяется с правильным. Так считаются все баллы ниже.

## Модели

Учатся по одному рецепту и сдают один экзамен: 50 задач, по 4 попытки на каждую.

| Модель | Основа | Решено | Верных ответов | Собирается | Файл |
| -- | -- | -- | -- | -- | -- |
| [SmolLM](https://huggingface.co/zephyr-m/saltic-coder-smollm3-3b) `full-v0.1` | SmolLM3 3B | **29 / 50** | 34,5 % | 70,5 % | 6,2 ГБ |
| [Gemma](https://huggingface.co/zephyr-m/saltic-coder) `full-v0.2` | Gemma 4 E2B | 27 / 50 | **41,5 %** | **85,5 %** | 9,3 ГБ |
| [Granite](https://huggingface.co/zephyr-m/saltic-coder-granite-4.2-3b) `full-v0.2` | Granite 4.2 3B | 26 / 50 | 33,5 % | 74 % | 7,3 ГБ |
| Dory | NVIDIA Dory 2.0 4B | скоро | | | |

*Решено* — верна хотя бы одна попытка из четырёх. *Верных ответов* — доля верных среди всех 200 попыток. Gemma и Granite уже прошли самообучение с компилятором, SmolLM ещё нет.

Модели хранятся в исходной точности, без сжатия. Каждая версия закреплена своим тегом на Hugging Face, рядом лежат адаптер LoRA, графики обучения и баллы.

## Попробовать

Нужен [llama.cpp](https://github.com/ggml-org/llama.cpp). Модель скачается сама:

```bash
llama-server --hf-repo zephyr-m/saltic-coder \
  --hf-file saltic-coder-gemma4-e2b-full-v0.2.BF16.gguf \
  -ngl 99 -c 4096 --temp 0
```

Открой http://localhost:8080 и спроси так, как модель учили:

````text
Напиши программу на Saltic, которая находит наибольший общий делитель
чисел 48 и 18 алгоритмом Евклида (рекурсивный навык Box) и выводит его.
Ответь кодом в одном блоке ```saltic```
````

Правильное решение этой задачи из экзамена:

```
use io

Euclid = Box {
    skill gcd(a, b) {
        (b == 0) {
            out a
        }
        out gcd(b, a % b)
    }
}

program() {
    @euclid = Euclid {}
    @g = euclid.gcd(48, 18)
    io.show("{g}")
    out none
}
```

Не хватает видеопамяти: замени `-ngl 99` на `-ngl 20`, часть модели уйдёт на процессор.

## Как они учатся

1. **Данные.** Код языка, программ и библиотек Saltic и 205 коротких учебных программ. Каждая из них собирается и печатает то, что должна.
2. **Обучение.** LoRA на бесплатной видеокарте Kaggle: учится тонкий слой поверх готовой модели.
3. **Самообучение.** Модель решает задачи сама, компилятор ставит оценку (GRPO).
4. **Экзамен.** Те же 50 задач, которых в обучении нет.

![Обучение SmolLM: ошибка падает](https://huggingface.co/zephyr-m/saltic-coder-smollm3-3b/resolve/main/charts/saltic-coder-smollm3-3b-full-v0.1.png)

## Запустить обучение

- На Kaggle: Actions → saltic-coder → Run workflow (секреты Kaggle и HF_TOKEN).
- Dory на своей видеокарте с 24 ГБ, одной командой для Windows: [home/README.md](home/README.md).
- Все числа обучения: [saltic_coder/config.toml](saltic_coder/config.toml).

## Проверки

```bash
ruff check .
pytest
python -m saltic_coder.bench --self-test --compiler "$(tools/install_saltic.sh)"
```

## Лицензия

[Apache 2.0](LICENSE): бери, меняй, используй где угодно, сохрани только упоминание автора.
