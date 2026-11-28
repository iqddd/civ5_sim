# Тактический симулятор Civilization V

Автономная генерация карт, бои двух армий по правилам CP Only и обучение политик для этих боёв. Файлы игры, SDK и Community Patch используются при подготовке и сборке.

| Подсистема | Где искать |
|---|---|
| Карты | `civ5map` генерирует Pangaea через SDK и Lua, вырезает участки и создаёт автономный HTML для просмотра |
| Боевой движок | `civ5sim` организует матчи и реплеи. `native/` исполняет физику боя. [Интерфейсы и форматы](docs/combat-engine.md) |
| Тактический ИИ | `cp` и `cpv2` управляют отрядами через нативный планировщик. [Интерфейсы и стенд](docs/combat-ai.md) |
| RL | `civ5rl` реализует BC, PPO, сбор и оценки. [Архитектура](docs/rl-architecture.md), [операции](docs/rl-operations.md) |

Начните с [карты документации](docs/README.md). Точки входа перечислены в [справочнике CLI](tools/README.md).

## Сборка и первый запуск

Команды из корня репозитория для PowerShell. На Linux используйте Python выбранного окружения. Для нативной сборки нужны MSVC x64 на Windows или компилятор C++17 на Linux. Исходники игры и SDK остаются в своих каталогах, результаты сборки пишутся в `build/`.

```powershell
python -m venv .venv
.venv/Scripts/python.exe -m pip install -r requirements.txt
.venv/Scripts/python.exe tools/build_native.py
.venv/Scripts/python.exe tools/build_combat.py
.venv/Scripts/python.exe tools/build_combat_ai.py
```

Сборка карты принимает `--sdk`, боевого ядра — `--game` и `--cp`. Карты читают файлы установленной игры при генерации. Бои после сборки используют библиотеку и `build/combat_rules.json`.

```powershell
.venv/Scripts/python.exe -m civ5map generate --seed 42 --count 10
.venv/Scripts/python.exe -m civ5map crop artifacts/pangaea-42/world.json --x 20 --y 15 --out artifacts/manual.json
.venv/Scripts/python.exe -m civ5map view artifacts/manual.json --out artifacts/manual-view.html
.venv/Scripts/python.exe -m civ5sim match scenarios/cp-contact-match.json --out build/cp-contact
.venv/Scripts/python.exe -m civ5sim replay build/cp-contact/replay.json
.venv/Scripts/python.exe tools/view_combat.py build/cp-contact --port 8766
```

Генератор сохраняет карту мира и выбранные вырезки в `artifacts/pangaea-42/`. Панель матчей открывается по адресу [127.0.0.1:8766](http://127.0.0.1:8766). Навигация и работа с реплеями описаны в [справочнике Combat Viewer](docs/combat/combat-viewer.md).

## Формат и вырезка

Карта `schema: 1` хранит клетки по строкам, `index = y * width + x`, ось Y направлена на север. `row_parity` сохраняет чётность строк исходного мира при вырезке. Реки принадлежат рёбрам E, SE и SW. `boundary_rivers` хранит реки, чьи клетки-владельцы остались за границей вырезки.

Автоотбор требует связную проходимую область минимум на 65% поля и минимум по 10 её клеток в каждой крайней полосе шириной 3 клетки. `spawn_candidates` задаёт возможные позиции. Параметры генерации, происхождение вырезки и хеши сохраняются в `metadata`. Разделение корпусов по мирам описано в [архитектуре RL](docs/rl-architecture.md).

## Проверки

```powershell
.venv/Scripts/python.exe -m pip install -r requirements-dev.txt
.venv/Scripts/python.exe -m unittest discover -s tests -v
.venv/Scripts/python.exe -m pytest tests/test_civ5rl_dependencies.py
```

Интеграционные проверки, которым нужны установленные файлы игры или собранные библиотеки, явно сообщают о пропуске. Проверки портированных исходников, просмотрщика и производительности перечислены в [справочнике CLI](tools/README.md).
