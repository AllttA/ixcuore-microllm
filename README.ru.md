<p align="center">
  <img src="assets/banner.png" alt="IXCuore MicroLLM: лёгкий вывод языковых моделей на машинах с малыми ресурсами" width="100%">
</p>

# IXCuore MicroLLM

<p align="center">
  <a href="LICENSE"><img alt="License: MIT" src="https://img.shields.io/badge/license-MIT-A855F7?style=flat-square&labelColor=2E1065"></a>
  <a href="docs/ARCHITECTURE.md"><img alt="C11" src="https://img.shields.io/badge/language-C11-A855F7?style=flat-square&labelColor=2E1065"></a>
  <a href="docs/BENCHMARKS.md"><img alt="PSP-3000" src="https://img.shields.io/badge/tested%20on-PSP--3000-A855F7?style=flat-square&labelColor=2E1065"></a>
  <a href="docs/ARCHITECTURE.md"><img alt="Offline" src="https://img.shields.io/badge/inference-offline-A855F7?style=flat-square&labelColor=2E1065"></a>
  <a href="models/README.md"><img alt="INT8 / FP32" src="https://img.shields.io/badge/weights-INT8%20%2F%20FP32-A855F7?style=flat-square&labelColor=2E1065"></a>
  <a href="../../releases/tag/v0.1.0"><img alt="Release v0.1.0" src="https://img.shields.io/badge/release-v0.1.0-A855F7?style=flat-square&labelColor=2E1065"></a>
</p>

<p align="center">
  <a href="../../releases/tag/v0.1.0"><b>Скачать v0.1.0</b></a> ·
  <a href="docs/">Документация</a> ·
  <a href="docs/BENCHMARKS.md">Замеры</a> ·
  <a href="docs/TRAINING.md">Обучение</a>
</p>

*[English version](README.md). Если версии расходятся, верна английская.*

Небольшой движок вывода языковых моделей на переносимом C11 для машин с несколькими мегабайтами
памяти и без GPU. Первая цель — **Sony PSP**: MIPS Allegrex 333 МГц, 32 или 64 МиБ памяти,
векторный блок VFPU. Тот же код собирается и для ПК; проверен на x86-64 Linux (Ubuntu 22.04 в
WSL2, gcc 11.4).

Движок вырос из IXCuore OS, домашней оболочки для PSP (пока не опубликована). В ней он ведёт
ассистента прямо на консоли, без сети и облака. Здесь — только движок, инструменты обучения и
экспорта, тесты, замеры и небольшая обученная модель: TinyStories на 7,2 млн параметров, которая
пишет детские сказки на PSP-3000 со скоростью 17 токенов в секунду.

## Демонстрация на реальном устройстве

Физическая PSP-3000 запускает демонстрационный EBOOT версии v0.1.0 с моделью 7,2 млн параметров
в int8: сначала самопроверка, затем сказка с начала «Once upon a time» со скоростью 16,9 токена
в секунду, слово в слово тот же текст, что и у сборки для ПК. Самопроверка ускорена в 8 раз;
сказка показана с той скоростью, которую измерила PSP.

- [Видео, 16:9](https://youtu.be/Ynmj_w70c_s)
- [Short, 9:16](https://youtu.be/AqXFnBJ57uo)

![Скорость на физической PSP-3000](docs/img/psp3000_tokens_per_second.svg)

## Какую задачу решает

1. **Двух копий модели не помещается.** Загрузчик читает файл потоком прямо в единственный блок
   модели. Размер блока известен заранее (`lm_bytes_q8`).
2. **Скорость ограничена чтением памяти.** Веса int8 с масштабом float32 на строку или группу
   столбцов. Ядра VFPU разворачивают их по четыре значения. На PSP int8 в **1,5–2,3 раза
   быстрее** float32.
3. **Подсказки медленные.** Подсказка в int8 проходит сеть по четыре токена за раз. KV-кэш служит
   кэшем подсказки: в диалоге пересчитывается только новое.
4. **Проверять на консоли трудно.** Сборка для ПК выполняет тот же C и выдаёт те же токены, что
   VFPU. Тесты с санитайзерами на ПК можно переносить на консоль.

## Замеры

Все числа измерены, у каждого указан источник. Подробности и журналы — в
[docs/BENCHMARKS.md](docs/BENCHMARKS.md).

**Обученная модель на физической PSP-3000** (TinyStories, 7,2 млн параметров, 07.12.2026):

| веса | файл | потери на отложенных данных | загрузка | генерация |
|---|---|---|---|---|
| int8 | 7,3 МБ | 1,4630 | 0,52 с | 17,1 ток/с |
| float32 | 28,6 МБ | 1,4629 | 1,96 с | 7,4 ток/с |
| int8, 15,7M (по желанию) | 15,9 МБ | 1,3740 | 1,12 с | 8,2 ток/с |

PSP пишет тот же текст, что и сборка для ПК, слово в слово. int8 стоит 0,0001 нат потерь; жадный
текст int8 совпадает с float32 для 6 из 10 фиксированных подсказок.

**Скорость движка на физической PSP-3000**, 333 МГц, случайные веса, 64 жадных токена, медиана
четырёх запусков с разбросом меньше 0,1 % (самостоятельное приложение `platforms/psp`, больше
ничего не запущено, 07.12.2026):

| параметров | float32 | int8 | блок int8 |
|---|---|---|---|
| 0,14 M | 290 ток/с | 443 ток/с | 279 КиБ |
| 0,98 M | 49,5 ток/с | 94,0 ток/с | 1,5 МиБ |
| 3,0 M | 17,1 ток/с | 35,4 ток/с | 4,1 МиБ |
| 7,2 M | 7,56 ток/с | 17,6 ток/с | 8,6 МиБ |
| 15,7 M | не поместилась | 8,5 ток/с | 18,2 МиБ |

- VFPU в 1,86 раза быстрее переносимого C при расхождении логитов не больше 1e-6.
- Одни и те же токены выдают PSP-3000, PPSSPP и ПК.
- C совпадает с PyTorch с относительной ошибкой 7e-7.
- Токенизатор совпадает с SentencePiece.
- Приложение для PSP занимает 213 КБ.

**Какая PSP тянет какую модель** (скорость генерации обученных моделей v0.1.0):

| модель | PSP-1000 (проверил [GameBrew](https://www.gamebrew.org/wiki/IXCuore_MicroLLM_PSP)) | PSP-2000 | PSP-3000 (проверили мы) |
|---|---|---|---|
| 7,2M int8 | 15,9 ток/с | должна работать, не проверено | 17,1 ток/с |
| 15,7M int8 | 8,0 ток/с | должна работать, не проверено | 8,2 ток/с |
| 7,2M float32 | не хватает памяти | должна работать, не проверено | 7,4 ток/с |

«Не хватает памяти» относится к этой модели, а не ко всем моделям float32. Подробно — в разделе
[PSP compatibility](docs/BENCHMARKS.md#psp-compatibility). Спасибо GameBrew за независимое
тестирование на PSP-1000.

**Ещё не измерено:** PSP-2000 и PSP Go, длинная подсказка с обученной моделью на PSP, любые машины,
кроме PSP и ПК x86.

## Быстрый старт

Нужны компилятор C11 и `make`. Проверено на x86-64 Ubuntu 22.04 (WSL2) с gcc 11.4; другие системы
и компиляторы должны работать, но ещё не проверялись.

```sh
make && make test
./build/microllm bench
./build/microllm generate tinystories-7m-q8.bin "Once upon a time" -n 100   # модель из релиза v0.1.0
python examples/make_corpus.py
python training/prepare.py --text build/example/corpus.txt --vocab 256 --out build/example
python training/train.py --data build/example --size 1 --vocab 256 --steps 1500 --out build/example/run
python training/export.py build/example/run/model.pt --data build/example --q8 --out build/example/model.bin
./build/microllm generate build/example/model.bin "One day Mia" -n 60
make psp      # нужен pspdev; EBOOT.PBP копировать в ms0:/PSP/GAME/MICROLLM/
```

На PSP: `EBOOT.PBP` (из релиза или `make psp`) в `ms0:/PSP/GAME/MICROLLM/`, рядом по желанию
модель как `MODEL.BIN` и однострочная подсказка `PROMPT.TXT`. Нужна custom firmware или другой
способ запуска homebrew. Можно также установить приложение с моделью 7,2M int8 прямо на PSP
из [PSPStore](https://pspstore.baboonlabs.io/app/ixcuore-microllm).

Библиотека — четыре файла в `src/`; полный пример — [examples/minimal.c](examples/minimal.c),
описание API — [docs/API.md](docs/API.md).

## Модели

В релизе v0.1.0 одна эталонная модель, обученная для проекта на
[TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) (CDLA-Sharing-1.0):
7,2 млн параметров, int8 и float32, веса под MIT, и по желанию модель на 15,7 млн в int8 (потери
ниже, скорость вдвое меньше). Она пишет простые детские сказки и ничего
больше. Карточка, контрольные суммы и лицензии — в [models/README.md](models/README.md), рецепт
(74 минуты на одной RTX 3060) — в [docs/TRAINING.md](docs/TRAINING.md).

Модели IXCuore OS не публикуются. Они обучены на Википедии (CC BY-SA) и на диалогах, собранных из
публичных чатов; распространяются ли условия CC BY-SA на веса — вопрос не решённый, а в данных
чатов могут быть личные данные, поэтому эти модели остаются закрытыми.

## Сравнение

На PSP уже работали и другие проекты:
- [llama2-psp](https://github.com/caiomadeira/llama2-psp) — модель TinyStories на 260K;
- [статья на granda.org](https://granda.org/en/2026/05/16/an-llm-on-a-sony-psp/) — модель llama2.c
  `stories15M` в int8 на PSP-2000, по словам автора 1–2 ток/с;
- [LLMPSP](https://github.com/thatblend/LLMPSP) — Falcon-H1-Tiny-90M-Instruct в 4 битах с ядрами
  VFPU, по словам автора около 2 ток/с с разгоном.

Наши цифры с ними не сравнимы: модели, словари, контекст, квантизация, модели PSP, частоты и
способы замера разные. Подробно — в [docs/COMPARISON.md](docs/COMPARISON.md).

## Упоминания в сообществе

- [PSPStore](https://pspstore.baboonlabs.io/app/ixcuore-microllm) — установка на PSP из магазина
- [GameBrew](https://www.gamebrew.org/wiki/IXCuore_MicroLLM_PSP) — IXCuore MicroLLM в каталоге homebrew для PSP
- [Reddit, r/PSP](https://www.reddit.com/r/PSP/comments/1ygdub2/i_released_an_opensource_language_model_engine/) — исходное обсуждение релиза
- [YouTube](https://youtu.be/Ynmj_w70c_s) — демонстрация на физической PSP-3000

## Ограничения

- Только маленькие модели: эталонная пишет детские сказки и далека от ассистента общего назначения.
- Одна архитектура: llama-подобный декодер без GQA.
- Только веса int8 и float32.
- На ПК int8 пока медленнее float32 (нет SIMD).
- Нет байтового отката в токенизаторе.
- Один поток, одна последовательность.
- Только little-endian.

Участие в проекте — [CONTRIBUTING.md](CONTRIBUTING.md), перенос на другие машины —
[docs/PORTING.md](docs/PORTING.md). Лицензия — MIT.

IXCuore MicroLLM — часть IXCuore, мейнтейнер — [AllttA](https://github.com/AllttA).
