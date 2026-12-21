saltic := "../saltic"

# датасет из трёх репозиториев, лежащих рядом
collect:
    python scripts/collect.py --repos ../saltic ../saltic-soft ../saltic-registry --out data

# эталоны бенча: должно быть всё зелёное
refs:
    python scripts/bench.py --references --saltic-home {{saltic}}

# бенч против локальной модели (llama-server или Ollama на :8080)
bench url="http://localhost:8080/v1":
    python scripts/bench.py --url {{url}} --saltic-home {{saltic}} --n 4 --k 4 --report out/bench_local.json

notebook:
    python scripts/make_notebook.py
