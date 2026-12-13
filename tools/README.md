# Инструменты проекта

Команды выполняются из корня репозитория. Для параметров конкретного инструмента используйте `--help`. Рабочие последовательности для RL приведены в [операционном справочнике](../docs/rl-operations.md).

| Задача | Точки входа | Результат |
|---|---|---|
| Сборка карты и боя | [build_native.py](build_native.py), [build_combat.py](build_combat.py), [build_combat_ai.py](build_combat_ai.py) | Библиотеки и извлечённые правила в `build/`. Перед планировщиком соберите ядро |
| Целостность исходников CP | [check_combat_ai_sources.py](check_combat_ai_sources.py) | Сверка локального CP с закреплённым реестром SHA-256 |
| Матч или реплей | `python -m civ5sim match`, `python -m civ5sim replay` | Записанный матч или проверка физической последовательности |
| Просмотр и проверка интерфейса | [view_combat.py](view_combat.py), [check_combat_viewer.py](check_combat_viewer.py), [check_combat_refresh.py](check_combat_refresh.py) | Локальная панель, проверка навигации и обновления. Ресурс панели — `combat_viewer.html` |
| Диагностика CP | [diagnose_combat.py](diagnose_combat.py), [resume_combat_replay.py](resume_combat_replay.py), [diagnose_cp_replay.py](diagnose_cp_replay.py) | Разбор запросов, продолжение с границы хода или поиск первого расхождения |
| Проверка планировщика | [tactical_corpus.py](tactical_corpus.py), [check_planner_refactor.py](check_planner_refactor.py) | Тактические запросы, сравнение результатов двух библиотек и физическая проверка планов |
| Замеры боя и планировщика | [benchmark_combat.py](benchmark_combat.py), [benchmark_combat_ai.py](benchmark_combat_ai.py), [benchmark_decision_diagnostics.py](benchmark_decision_diagnostics.py) | Накладные расходы ядра, матчи CP и CPv2, цена записи диагностик |
| Корпус и BC | [run_cp_imitation.py](run_cp_imitation.py) | Генерация карт для корпуса, подготовка данных, обучение и оценки |
| PPO | [run_ppo.py](run_ppo.py) | Запуск настроенного протокола, отчёты, поддерживаемые пауза и продолжение, пилот CPv2 |
| Сравнительные доигрывания и обучение | [run_comparison.py](run_comparison.py) | Ветки реплеев, корпуса предпочтений, обучение голов и проверка кандидатов |
| Управление RL и разбор результатов | [ctl_rl.py](ctl_rl.py) | Прогресс, бюджеты, аудит, упаковка оценок, сводки и [варианты команды реплея](../docs/rl-operations.md#замена-команды-в-policycp-реплее) |
| Удалённый запуск | [remote_rl.py](remote_rl.py) | [Штатный запуск на Vast](../docs/rl-operations.md#удалённое-исполнение) с подготовкой входов в Drive и окружением `Civ5 RL CUDA 13.2`, состояние, выгрузка и завершение |
| Исторические исходники запуска | [rl_source_evidence.py](rl_source_evidence.py) | Проверка и восстановление исходных файлов из Git и патчей в отдельный каталог |
| Измерения RL | [bench_rl.py](bench_rl.py), [benchmark_ppo_replay.py](benchmark_ppo_replay.py), [profile_rl_runtime.py](profile_rl_runtime.py), [tune_rl_collection.py](tune_rl_collection.py) | Полный цикл или отдельная фаза, трассы, CPU-профиль, сравнение процессов инференса и ручной подбор воркеров |

`benchmark_rl_machine.py` отключён и возвращает `NotImplementedError`. Файлы `_*.py`, `rl_collection_hardware.py` и `rl_cpu_replay.py` импортируются инструментами как библиотеки. Скрипты с закреплёнными историческими планами перечислены в [архиве инструментов](archive/README.md).
