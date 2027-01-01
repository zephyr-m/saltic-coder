#!/bin/bash
# Обучение Dory на домашней видеокарте, внутри контейнера (ZEP-429). Как запускать: home/README.md.
# Ключей здесь нет и не нужно: всё скачивается из открытых мест, итог остаётся файлом result.zip.
# Оборвалось — та же команда docker start: готовые шаги пропускаются, обучение идёт с последнего сохранения.
set -eo pipefail
export PATH=/opt/conda/bin:$PATH PIP_BREAK_SYSTEM_PACKAGES=1 PIP_ROOT_USER_ACTION=ignore
TOKENS=6144  # токенов на карте за раз, одобрено Зефиром 01.01.2027: у 3090 24 ГБ. Примеров на шаг это не меняет
mkdir -p /root/work /result
cd /root/work

say() { echo "▶ $*"; }

if [ -z "$REHEARSAL" ]; then
  say "видеокарта"
  nvidia-smi --query-gpu=name,driver_version,memory.total,memory.used --format=csv,noheader
  free=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  if [ "$free" -lt 21000 ]; then
    echo "СТОП: на карте свободно $free МБ, нужно хотя бы 21000. Закрой игры, браузер и другие программы на видеокарте."
    exit 2
  fi
fi

if [ ! -f ready ]; then
  say "инструменты"
  command -v git > /dev/null || { apt-get update -qq && apt-get install -y -qq git > /dev/null; }
  python3 -m pip install -q huggingface_hub matplotlib six
  rm -rf build && mkdir build
  say "код Saltic Coder и репозитории Saltic"
  git clone -q "${CODER:-https://github.com/zephyr-m/saltic-coder.git}" build/coder
  if [ -n "$COMMIT" ]; then git -C build/coder checkout -q "$COMMIT"; fi
  for r in saltic saltic-soft saltic-registry; do
    git clone -q --depth 1 "https://github.com/zephyr-m/$r.git" "build/$r"
    echo "  · $r: $(git -C "build/$r" log -1 --format=%h)"
  done
  echo "  · saltic-coder: $(git -C build/coder log -1 --format=%h)"
  chmod +x build/saltic/bootstrap/saltic
  say "пакет NVIDIA для Dory"
  python3 -m pip wheel -q --no-deps -w build "git+https://github.com/NVIDIA-NeMo/Automodel.git@81f606b"
  say "учебные данные"
  work=$PWD
  (
    cd build/coder
    python3 -m saltic_coder.bench --self-test --compiler "$work/build/saltic/bootstrap/saltic" --saltic-home "$work/build/saltic"
    python3 -m saltic_coder.collect --repos "$work/build/saltic" "$work/build/saltic-soft" "$work/build/saltic-registry" --out "$work/build/data"
    python3 -m saltic_coder.vast --pack --work "$work/build" --train-args="--keep --tokens $TOKENS --bench-rows 25"
  )
  tar xzf build/parcel.tar.gz
  rm -rf build
  touch ready
fi

say "обучение"
rm -f done
bash remote.sh 2>&1 | tee -a /result/live.log
code=$(cat done)
if [ -n "$REHEARSAL" ]; then exit "$code"; fi
if [ "$code" != 0 ]; then
  echo "Не дошло до конца, код $code. Лог: live.log. Продолжить с места обрыва: docker start -a dory"
  exit "$code"
fi
say "итог в один файл"
cp /result/live.log out/
python3 - <<'PY'
import zipfile
from pathlib import Path

with zipfile.ZipFile("/result/result.zip", "w", zipfile.ZIP_STORED) as z:
    for f in sorted(Path("out").rglob("*")):
        if f.is_file() and not f.name.startswith("point."):
            z.write(f, f.relative_to("out"))
PY
echo "✅ ГОТОВО. Отправь Зефиру файл result.zip, он в папке, откуда запускали."
