# saltic-coder

Маленькая модель, которая пишет на [Saltic](https://github.com/zephyr-m/saltic): данные из
репозиториев языка, учебные программы, бенч с компилятором-судьёй и дообучение Gemma 4 E2B
на Kaggle. Подробно — [saltic_coder/README.md](saltic_coder/README.md).

- Обучение: Actions → saltic-coder → Run workflow (секреты Kaggle и HF_TOKEN).
- Проверки: `ruff check .`, `pytest`, `python -m saltic_coder.bench --self-test --compiler "$(tools/install_saltic.sh)"`.
