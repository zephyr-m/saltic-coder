# Обучение Dory на домашней видеокарте (Windows, RTX 3090)

Инструкция для агента на компьютере с видеокартой. Учим NVIDIA Dory 2.0 писать на языке Saltic: обучение идёт в контейнере Docker, на самом Windows ничего, кроме Docker Desktop, не ставится.

Никаких ключей и паролей не нужно. Скачивается только открытое: образ PyTorch, веса модели с Hugging Face, код с GitHub.

## Что нужно

| | Сколько | Как проверить |
| -- | -- | -- |
| Видеокарта | 24 ГБ, свободно хотя бы 21 ГБ | `nvidia-smi` |
| Драйвер NVIDIA | 580 или новее | `nvidia-smi` |
| Место на диске, где Docker | 40 ГБ | |
| Память для Docker | 12 ГБ или больше | `docker info` → Total Memory |
| Docker Desktop с WSL 2 | | `docker version` |
| Время | около 4–5 часов, точнее скажет сам прогон | |

Мало памяти у Docker: в файл `%USERPROFILE%\.wslconfig` написать две строки, `[wsl2]` и `memory=16GB`, потом `wsl --shutdown` и заново открыть Docker Desktop.

## Запуск (PowerShell)

Сначала убедиться, что Docker видит карту:

```powershell
docker run --rm --gpus all pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime nvidia-smi
```

Дальше закрыть игры и тяжёлые программы, выключить сон и запустить:

```powershell
powercfg /change standby-timeout-ac 0
mkdir $HOME\dory; cd $HOME\dory
Invoke-WebRequest https://raw.githubusercontent.com/zephyr-m/saltic-coder/main/home/dory.sh -OutFile dory.sh
docker run -d --name dory --gpus all --shm-size 4g -v dory-work:/root/work -v dory-cache:/root/.cache -v "${PWD}:/result" pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime bash /result/dory.sh
docker logs -f dory
```

Закрыть окно с логом можно, обучение от этого не остановится. Тот же лог лежит в `live.log`.

## Что увидишь

1. Загрузка: образ, веса около 8 ГБ, подготовка данных.
2. «Проба самого тяжёлого шага прошла … памяти на пике N ГБ». Если карты не хватает, всё остановится здесь, в самом начале.
3. Экзамен до обучения. Ноль решённых здесь нормален: Saltic модель ещё не видела.
4. Обучение, 691 шаг или около того. После двадцатого шага появится строка «обучению осталось примерно N мин».
5. Каждые 100 шагов: «сохранено на шаге N».
6. Экзамен после обучения и «✅ ГОТОВО».

## Оборвалось

Погас свет, перезагрузился Windows, понадобилась карта:

```powershell
docker stop dory       # поставить на паузу самому
docker start -a dory   # продолжить с последнего сохранения
```

Теряется не больше 100 шагов.

Ошибку показать так: `docker logs --tail 80 dory`. Числа обучения (`--tokens` и другие) самому не менять: их решает Зефир.

## Готово

Отправить Зефиру файл `result.zip` из папки `dory`. Внутри обученный адаптер, баллы и лог.

Когда Зефир подтвердит, что всё дошло, убрать за собой:

```powershell
docker rm -f dory
docker volume rm dory-work dory-cache
docker image rm pytorch/pytorch:2.13.0-cuda13.0-cudnn9-runtime
```

Сон вернуть: `powercfg /change standby-timeout-ac 30` (или сколько было).
