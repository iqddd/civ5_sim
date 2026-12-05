# Журнал экспериментов

Родители, условия, корпуса, результаты обучения и сравнения политик.
История оптимизаций исполнения — в [отдельном changelog](optimization-changelog.md).
Конфиги и артефакты указаны относительно
корня репозитория. W/D/L — победы/ничьи/поражения learner против обычного
stateful CP, если не оговорено иначе. Ничья не считается победой.
Development, additional validation, sampling и argmax нельзя объединять в
одну метрику; additional/confirmation validation не являются закрытым test.

В парных Development-сравнениях часто встречается большой обмен победами
при небольшой чистой разнице. Например, ансамбль M2-c2p-preview/c2p-end-turn@2 Mi прибавил 57 побед
и потерял 66, а whole-turn fit прибавил 74 и потерял 76. Число приобретённых
и потерянных побед характеризует чувствительность отдельных боёв. Чистая разница
с парным доверительным интервалом оценивает изменение средней доли побед.
Для вывода о систематической перестройке стратегии нужны повторяющиеся
изменения выбора на одинаковых публичных историях.

## Имена моделей

Сквозной номер `M` получают рабочие модели, подтверждённые на Additional-256.
Пути, SHA-256, непосредственные родители и счёт W/D/L сохранены в
[справочнике моделей](../configs/model-registry.json).

| Чемпион | Изменение | Additional-256 против CP | Additional-256 против CPv2 |
|---|---|---:|---:|
| `M1-c2-gae` | PPO с GAE для C2 | 146/256 (57,0%) | — |
| `M2-c2p-preview` | Публичный прогноз атак | 181/256 (70,7%) | — |
| `M3-c2p-selfplay` | Смешанный сбор с self-play и CP | 195/256 (76,2%) | 119/256 (46,5%) |
| `M4-c2pa-clean` | Внимание по командам и очищенные контакты | 202/256 (78,9%) | 136/256 (53,1%) |

Результат `M3-c2p-selfplay` против CPv2 получен при повторной оценке с очищенным
энкодером в опыте `c2pa-clean`. Промежуточные и неподтверждённые модели получают
имя опыта и веху. `c2pa-dirty@2Mi` и `c2pa-clean@2Mi` относятся к разным сериям.

## Цепочка RL

В столбце «Родитель» сокращён префикс `artifacts/rl/`; имена конфигов находятся
в `configs/`. Родительские пути описывают сохранённую lineage, а не обещают
наличие весов на диске: ранние D0/D1 и BC checkpoints локально отсутствуют. Для завершённых опытов числа сверены с доступными сохранёнными
отчётами; это вычитка результатов, а не повторный научный аудит всех артефактов.

| Этап | Конфиг | Родитель / старт | Статус и главный результат | Артефакт и протокол |
|---|---|---|---|---|
| D0, общая диагностика | `rl-diagnostic.json` | Начальная сеть | Локальный отчёт не найден; проверенного W/D/L здесь нет | `artifacts/rl/diagnostic-results/`; [протокол](archive/rl-protocols/rl-diagnostic-protocol.md) |
| D0, одно решение | `rl-diagnostic-one-decision.json` | `diagnostic-results/seed-17/checkpoints/initial.pt` | Локальный отчёт не найден; наличие протокола не доказывает завершение | `artifacts/rl/diagnostic-one-decision/`; [протокол](archive/rl-protocols/rl-d0-one-decision-protocol.md) |
| D1, перенос | `rl-diagnostic-d1.json` | `diagnostic-one-decision/seed-17/checkpoints/update-000006.pt` | Локальный отчёт не найден; позднее направление сообщает ноль training-побед, это не итоговый evaluation W/D/L | `artifacts/rl/diagnostic-d1/`; [протокол](archive/rl-protocols/rl-d1-transfer-protocol.md) |
| D0-M, несколько выстрелов | `rl-diagnostic-multishot.json`; спецификация `rl-diagnostic-multishot.spec.json` | Тот же D0 checkpoint | Зафиксированная спецификация; локальный итог не найден | `artifacts/rl/diagnostic-multishot/`; [протокол](archive/rl-protocols/rl-multishot-protocol.md) |
| BC 10×10 | `rl-cp-imitation.json` | Новая Policy C, seed 17; свой `initial.pt` | Завершён, epoch 03; sampling T=1, validation 64: **0/4/60** | [Отчёт](../artifacts/rl/cp-imitation/report.md); [подготовка](archive/rl-protocols/rl-cp-imitation.md), [полный этап](archive/rl-protocols/rl-cp-imitation-next-step.md) |
| BC continuation | `rl-cp-imitation-continuation.json` | `cp-imitation/checkpoints/epoch-03.pt` | Plateau на epoch 50, выбран epoch 30; sampling 64: **5/18/41**, argmax **10/12/42** | [Отчёт](../artifacts/rl/cp-imitation-continuation/report.md); [протокол](archive/rl-protocols/rl-cp-imitation-continuation.md) |
| BC more-data | `rl-cp-imitation-more-data.json` | `cp-imitation-continuation/checkpoints/best.pt` (epoch 30) | Завершён, выбран epoch 10; sampling 64: **5/14/45**, argmax **10/26/28** | [Отчёт](../artifacts/rl/cp-imitation-more-data/report.md); [протокол](archive/rl-protocols/rl-cp-imitation-more-data.md) |
| BC own-states | `rl-cp-imitation-own-states.json` | `cp-imitation-more-data/checkpoints/best.pt` (epoch 10) | Два цикла, выбран cycle 02 step 500; sampling 64: **2/32/30**, argmax **18/26/20**. Основной sampling-прирост не доказан | [Отчёт](../artifacts/rl/cp-imitation-own-states/report.md); [протокол](archive/rl-protocols/rl-cp-imitation-own-states.md) |
| PPO after-imitation | `rl-ppo-after-imitation.json` | `cp-imitation-own-states/cycle-02/checkpoints/step-0500.pt` | Decision limit; выбранный argmax additional 256: **51/81/124**, равен базовая оценка | [Отчёт](../artifacts/rl/ppo-after-imitation/report.md); [протокол](archive/rl-protocols/rl-ppo-after-imitation.md) |
| PPO controlled обновлений | `rl-ppo-controlled-updates.json` | `ppo-after-imitation/checkpoints/initial.pt`, не конечный PPO | Decision limit, выбран update 43; argmax additional 256: **91/46/119** против **51/81/124**, парный ДИ прироста [+9,4; +21,9] п.п. | [Отчёт](../artifacts/rl/ppo-controlled-updates/report.md); [протокол](archive/rl-protocols/rl-ppo-controlled-updates.md) |
| PPO scale-up | `rl-ppo-scale-up.json` | `ppo-controlled-updates/checkpoints/update-0043.pt` | Завершён, выбран update 361; argmax additional 256: **117/26/113** против **91/46/119** | [Отчёт](../artifacts/rl/ppo-scale-up/report.md); [протокол](archive/rl-protocols/rl-ppo-scale-up.md) |
| PPO scale-up continuation | `rl-ppo-scale-up-continuation.json` | `ppo-scale-up/checkpoints/update-0361.pt` | Завершён, выбран update 759; argmax additional 256: **141/25/90** против **117/26/113** | [Отчёт](../artifacts/rl/ppo-scale-up-continuation/report.md); [протокол](archive/rl-protocols/rl-ppo-scale-up-continuation.md) |
| PPO target-scale | `rl-ppo-target-scale.json` | `ppo-scale-up-continuation/checkpoints/update-0759.pt` | Остановлен пользователем; сохранён update 242, новый кандидат не выбран. Development argmax 128: начальная оценка **1/12/115**, update 206 **1/17/110** | [Отчёт](../artifacts/rl/ppo-target-scale/report.md); [протокол](archive/rl-protocols/rl-ppo-target-scale.md) |
| BC target-scale | `rl-cp-imitation-target-scale.json` | `ppo-scale-up-continuation/checkpoints/update-0759.pt` | Завершён, epoch 10; argmax development 128: **27/33/68**; additional 256: **45/71/140** против **4/39/213** | [Отчёт](../artifacts/rl/cp-imitation-target-scale/report.md); [протокол](archive/rl-protocols/rl-cp-imitation-target-scale.md) |
| PPO after-target-BC, T=1 | `rl-ppo-after-target-bc.json` | `cp-imitation-target-scale/checkpoints/epoch-10.pt` | **Свидетельства расходятся:** локальный status/state — paused, 54 073 решения; исторический sampling-протокол говорит об остановке на 530 088. Исходный development **27/33/68**; финал не установлен | [Локальный отчёт](../artifacts/rl/ppo-after-target-bc/report.md); [условия](archive/rl-protocols/rl-ppo-after-target-bc-direction.md), [поздняя запись](archive/rl-protocols/rl-target-bc-sampling-direction.md) |
| Sampling исходного target BC | `rl-target-bc-sampling.json` | Тот же BC epoch 10, без обучения | Development 128 на режим: argmax **27/33/68**, T=1 **1/17/110**, T=0,5 **13/31/84** | [Отчёт](../artifacts/rl/target-bc-sampling/report.md); [протокол](archive/rl-protocols/rl-target-bc-sampling-direction.md) |
| PPO target-BC T=0,5 | `rl-ppo-target-bc-t05.json` | Исходный target BC epoch 10, новый PPO Adam | Decision limit, выбран update 37; argmax development **32/34/62**, additional 256 **53/76/127** против **45/71/140**; CI [−3,91; +11,33] п.п., положительный прирост не подтверждён | [Отчёт ревью](../artifacts/rl/ppo-target-bc-t05/review-20261108/report.md); [протокол](archive/rl-protocols/rl-ppo-target-bc-t05-direction.md) |
| BC target more-data | `rl-cp-imitation-target-more-data.json` | `cp-imitation-target-scale/checkpoints/epoch-10.pt`, новый BC Adam; reference `ppo-target-bc-t05/checkpoints/update-0037.pt` | Завершён (1 000 816 свободных меток: 200 483 старых + 800 333 новых, 10 эпох / 9 780 шагов Adam); argmax development 128: epoch 02 **26/36/66**, epoch 05 **30/31/67**, epoch 10 **32/30/66** — сравнялся с PPO update 37 (**32/34/62**), по правилу равенства удержан reference, confirmation 256 не запускался | [Отчёт](../artifacts/rl/cp-imitation-target-more-data/report.md), [аудит](../artifacts/rl/cp-imitation-target-more-data/derived/audit/audit.md), [разбор](../artifacts/rl/cp-imitation-target-more-data/review-20261109/report.md): CE 2,01→1,55 при 0,0 п.п. против PPO37, CI [−7; +7]; CP–CP — 35% побед на сторону |
| BC target C2 | `rl-cp-imitation-target-c2.json` | Новая Policy C2 с нуля, seed 17 (корпус 1 000 816 меток; бейзлайны `BC10`, `PPO37`, `BC-1M epoch 10`) | Завершён (20 эпох / 19 560 шагов Adam); Fixed CE 1,34 (56,35%), Holdout-126 CE 1,44 (53,55%) против 1,59 (49,96%) у `BC-1M`; argmax Development-512: CP–CP **185/142/185** (36,13%), BC10 **117/156/239** (22,85%), PPO37 **121/162/229** (23,63%), `BC-1M` **124/149/239** (24,22%), C2, эпохи 05/10/15/20 — **103/156/253**, **116/155/241**, **135/153/224**, **138/155/219** (26,95%); +2,73 п.п. к `BC-1M`, CI [−1,95; +7,81] п.п. — ниже порога +5,0 п.п., confirmation 256 не запускался | [Отчёт](../artifacts/rl/cp-imitation-target-c2/report.md), [аудит](../artifacts/rl/cp-imitation-target-c2/derived/audit/audit.md), [разбор](../artifacts/rl/cp-imitation-target-c2/review-20261110/report.md): 10×10 +6,6 п.п., 16×16 −3,5 п.п. (43% ничьих); офлайн-BC упёрся в потолок учителя |
| Сверка C2, эпоха 20 на 60 раундах | `c2-dev512-h60-baseline/resolved-config.json` | `cp-imitation-target-c2/checkpoints/epoch-20.pt`, без обучения (`max_rounds = 60`) | Development-512 (60 раундов): CP–CP **240/32/240** (46,88%; ничьи 6,25% против 27,73% при 30 раундах), C2, эпоха 20 argmax **193/38/281** (37,70%; +10,74 п.п. к 30 раундам, CI [+8,40; +12,89] п.п.; −9,18 п.п. к CP–CP), C2, эпоха 20 sampling, T=0,5 **161/38/313** (31,45%; −6,25 п.п. к argmax, CI [−12,30; −0,39] п.п.). Сверка 370 досрочных партий и префиксов 142 ничьих на 30 раундах CP–CP побитово совпала | [Отчёт](../artifacts/rl/c2-dev512-h60-baseline/report.md), [сводка](../artifacts/rl/c2-dev512-h60-baseline/summary.json), [аудит](../artifacts/rl/c2-dev512-h60-baseline/derived/audit/audit.md) |
| PPO C2 h60 GAE | `rl-ppo-c2-h60-gae.json` | `cp-imitation-target-c2/checkpoints/epoch-20.pt`, новый PPO Adam (`max_rounds = 60`, `T = 0,5`, GAE `gamma = 0,997`, `lambda = 0,95`) | Завершён по лимиту решений: 4 194 506 решений, 199 обновлений, Adam 16 740/0; активное время 14 842,8 с из продлённых 18 000 с. Development-512 начальная оценка **193/38/281**, 1 Mi **237/45/230**, 2 Mi **263/33/216**, 3 Mi **285/20/207**, 4 Mi **278/29/205**. Выбран M1-c2-gae (3 Mi, 55,66%); Additional-256 **146/17/93** (57,03%) против **99/25/132** (38,67%), +18,36 п.п., парный 95% ДИ по мирам [+10,94; +26,17] п.п. Инстанс 60175475 удалён; проверки журнала, чекпойнтов, оценок и bootstrap пройдены, общий аудит `incomplete`: полный исторический паспорт отсутствует. Смены runtime-кода и +1 ч бюджета записаны отдельно | [Отчёт](../artifacts/rl/ppo-c2-h60-gae/report.md), [Подтверждение](../artifacts/rl/ppo-c2-h60-gae/confirmation.json), [разбор результата и предложение продолжения](../artifacts/rl/ppo-c2-h60-gae/derived/review-20261111/report.md), [аудит](../artifacts/deployments/ppo-c2-h60-gae-budget-plus1h/audits/1b49c2a4-be5b-4aad-9127-5aff11f148d9/audit.json), [завершение и удаление](../artifacts/deployments/ppo-c2-h60-gae-budget-plus1h/completion.json), [протокол](archive/rl-protocols/rl-ppo-after-target-bc-direction.md) |
| PPO C2 h60 GAE continuation | `rl-ppo-c2-h60-gae-continuation.json` | `M1-c2-gae`; модель/критик/Adam 12 644 сохранены, новые RNG | **Завершён 12 ноября: no_development_gain.** 2 109 119 новых решений, 117 обновлений, 7 476,2 активных секунд; Adam 21 064 (8 420 новых принятых, 4 отклонённых). CUDA FP32 Development: базовая оценка **285/20/207**, 1 Mi **273/23/216**, 2 Mi **283/25/204**; порог 296 побед не достигнут. Выбран родитель, Additional пропущен, `test` закрыт. Полные артефакты выгружены, обязательные проверки аудита пройдены; RTX 5090 инстанс 60301703 удалён, новая аренда не выполнялась | [Отчёт](../artifacts/rl/ppo-c2-h60-gae-continuation/report.md), [аудит](../artifacts/deployments/ppo-c2-h60-gae-continuation-5090/audits/dc2fc982-1749-4951-944b-0a3c6dc271e1/audit.json), [удаление](../artifacts/deployments/ppo-c2-h60-gae-continuation-5090/instance-deletion.json); [устройство](rl-architecture.md#ответвление-ppo-с-сохранением-adam), [команды](rl-operations.md#подготовка-tuning-и-запуск), [разбор плато и парное сравнение](../artifacts/rl/ppo-c2-h60-gae-continuation/derived/review-20261112/report.md) |
| PPO C2 h60 GAE gamma=1 | `rl-ppo-c2-h60-gae-gamma1.json` | M1-c2-gae; общий корпус и актор Adam сохранён, value Adam адаптирован | **Завершён 13 ноября по лимиту решений.** 4 203 012 решений, 193 обновлений, 16 597 принятых PPO-шагов, активное время около 15 695 с. Development 0/1/2/3/4 Mi: **285/20/207**, **277/21/214**, **307/21/184**, **318/23/171**, **299/25/188**. Выбран update 147. Additional 256: **155/16/85** против родительских **146/17/93**, разница **+3,52 п.п.**, CI95 **[−2,34; +9,77] п.п.** OOM перед 169 восстановлен на новом хосте; финальный аудит пройден, артефакты выгружены, инстанс 60413155 удалён, `test` закрыт | [Отчёт](../artifacts/rl/ppo-c2-h60-gae-gamma1/report.md), [Подтверждение](../artifacts/rl/ppo-c2-h60-gae-gamma1/confirmation.json), [диагностика памяти](../artifacts/diagnostics/gamma1-cudagraph-20261113/report.md), [удаление](../artifacts/deployments/ppo-c2-h60-gae-gamma1-resume-5090/instance-deletion.json) |
| PPO C2 h60 gamma=1 continuation | `rl-ppo-c2-h60-gae-gamma1-continuation.json` | Ветка `gamma = 1`, обновление 147; полный Adam общий корпус и актор 25171, value12615 и критик сохранены | **Завершён 13 ноября: no_development_gain.** 2 097 907 решений, 92 обновлений, активное время 6498,48 с. Development 0/1/2 Mi: **318/23/171**, **299/28/185**, **316/30/166**; порог 329 не достигнут, выбран родитель, Additional пропущен. Adam: +7915/20 отклонённых; итог 33086/20530. Один процесс, без OOM; все 7723 файла выгружены, аудит пройден, инстанс 60496476 удалён. `test` закрыт | [Отчёт](../artifacts/rl/ppo-c2-h60-gae-gamma1-continuation/report.md), [аудит](../artifacts/rl/ppo-c2-h60-gae-gamma1-continuation/derived/audit-final/audit.json), [удаление](../artifacts/deployments/ppo-c2-h60-gae-gamma1-continuation-5090/instance-deletion.json), [подготовка](../artifacts/preparations/ppo-c2-h60-gae-gamma1-continuation/report.md) |
| PPO C2 gamma1 lambda0,99 | `rl-ppo-c2-h60-gae-gamma1-lambda099.json` | Ветка `gamma = 1`, обновление 147; Adam 25171/12615 и критик сохранены | **Завершён 13 ноября: no_development_gain.** 2 115 021 решений, 95 обновлений, активное время 5877,36 с. Development 0/1/2 Mi: **318/23/171**, **319/24/169**, **316/23/173**; порог 329 не пройден. Выбран update 48; Additional **165/13/78 (64,45%)** против 155/16/85 (60,55%), разница +3,91 п.п., парный 95% ДИ по мирам [−3,91; +11,72] п.п. Один процесс без OOM; Adam: +8221/10 отклонений, итог 33392/20836; `next_episode` 76733. Все 10283 файла выгружены, аудит пройден, инстанс 60519908 удалён, `test` закрыт | [Отчёт](../artifacts/rl/ppo-c2-h60-gae-gamma1-lambda099/report.md), [Подтверждение](../artifacts/rl/ppo-c2-h60-gae-gamma1-lambda099/confirmation.json), [аудит](../artifacts/deployments/ppo-c2-h60-gae-gamma1-lambda099-5090/audits/7452105d-c9e4-45af-bfc6-a0a6bbe8ecdb/audit.json), [удаление](../artifacts/deployments/ppo-c2-h60-gae-gamma1-lambda099-5090/instance-deletion.json) |
| PPO C2P с прогнозом атак | `rl-ppo-c2-h60-gae-gamma1-lambda099-attack-preview.json` | Ветка `lambda = 0.99`, обновление 48; Adam 29390/16834, критик сохранены; новая проекция 640 параметров и пустой Adam | **Завершён 14 ноября по decision_limit.** 4 195 203 новых решения, 227 обновлений, активное время 13 635,26 с. Development 0/1/2/3/4 Mi: **319/24/169, 326/29/157, 343/24/145, 359/24/129, 348/33/131**; порог 330 пройден. Выбран M2-c2p-preview (70,12%). Additional **181/17/58 (70,70%)** против 165/13/78 (64,45%): разница +6,25 п.п., парный 95% ДИ по мирам [+1,17; +11,33] п.п. Adam: +16615/22 отклонения; итог 46005/33449/16615. Один процесс без OOM; `next_episode` 100008. Все 15405 файлов выгружены и проверены, аудит пройден, инстанс 60540636 удалён; `test` закрыт | [Отчёт](../artifacts/rl/ppo-c2-h60-gae-gamma1-lambda099-attack-preview/report.md), [Подтверждение](../artifacts/rl/ppo-c2-h60-gae-gamma1-lambda099-attack-preview/confirmation.json), [аудит](../artifacts/deployments/ppo-c2-h60-gae-gamma1-lambda099-attack-preview-5090/audits/8dd481c4-3a0e-4484-ae7a-bb0877118b99/audit.json), [удаление](../artifacts/deployments/ppo-c2-h60-gae-gamma1-lambda099-attack-preview-5090/instance-deletion.json) |
| `M2-c2p-preview`, отключение памяти GRU | Локально, CUDA FP32, `argmax`, 60 раундов | Сравнение обычной памяти и сброса GRU перед каждым решением. Веса и явные контакты сохранены | **Завершено: 128 пар, 256 боёв.** С памятью W/D/L 120/23/113, очки 51,37%, 95% ДИ по мирам [45,70%; 56,84%]. Модели менялись физическими сторонами и правом первого хода при одинаковых сценариях и seeds. Убедительного преимущества памяти в этой серии нет. Реплеи проверены, закрытый `test` не использовался, удалённый PPO не затронут | [Отчёт](../artifacts/matches/c2p-u171-gru-memory-ablation-128pairs/report.md), [Сводка](../artifacts/matches/c2p-u171-gru-memory-ablation-128pairs/summary.json) |
| `M2-c2p-preview`, память GRU против CP | Локально, CUDA FP32, `argmax`, 60 раундов, обычный CP | Те же 128 расстановок и обе стороны. Обычная память и нулевой вход GRU на каждом своём решении, явная история сохранена | **Завершено: 512 боёв, 256 на режим.** Обычная память 179/10/67 (69,92%), нулевая 148/17/91 (57,81%). Парная разница +12,11 п.п., 95% ДИ по мирам [+7,81; +17,19] п.п. (16 миров, 10 000 выборок). Контакт 83/4/51 против 78/11/49 (+3,62 п.п., ДИ [−4,17; +10,00]), разделённые старты 96/6/16 против 70/6/42 (+22,03 п.п., ДИ [+13,56; +32,14]). Сторона 0: +11,72 п.п., сторона 1: +12,50 п.п. Реплеи проверены, веса сохранены, `test` закрыт. Прирост от памяти заметнее на разделённых стартах | [Отчёт](../artifacts/matches/c2p-u171-memory-vs-cp-128pairs/report.md), [Сводка](../artifacts/matches/c2p-u171-memory-vs-cp-128pairs/summary.json) |
| `M2-c2p-preview`, сброс в конце хода | Локальный `end_turn` против сохранённого `legacy` на Development-512 | Замороженная политика на обновлении 171. Те же 512 случаев и seeds, CP, CUDA FP32, `argmax`, 60 раундов | **Завершено: 512 новых матчей.** `end_turn` 361/31/120 (70,51%) против `legacy` 359/24/129 (70,12%). Разница +0,39 п.п., парный 95% ДИ по мирам [−3,32; +4,30] п.п. Контакт 167/15/74 против 158/10/88, разделённые 194/16/46 против 201/14/41. Убедительного общего изменения нет. Новые реплеи проверены, веса сохранены, `test` закрыт. Разные GPU (RTX 5090 для `legacy`, RTX 4060 Ti локально) ограничивают численную сопоставимость | [Отчёт](../artifacts/matches/c2p-u171-dev512-end-turn-comparison/report.md), [Сводка](../artifacts/matches/c2p-u171-dev512-end-turn-comparison/summary.json), [стартовые потери: метод и выводы](../artifacts/matches/c2p-u171-dev512-end-turn-comparison/first-turn-losses-report.md) |
| PPO C2P, адаптация к сбросу в конце хода | configs/rl-ppo-c2p-h60-end-turn.json | M2-c2p-preview; Adam 41882/29326/12492 и критик сохранены | **Завершён.** Возобновлён с update 20 на RTX 5090: 2100293 решения, update 107, 7416,7 активных секунд; Adam 8112 принято/19 отклонено. Development: родитель 361/31/120; 1Mi339/38/135; 2Mi348/41/123. Выбран родитель; Additional пропущен. Доставка 5173 файлов и полный аудит проверены; инстанс 60749391 удалён | [Отчёт](../artifacts/rl/ppo-c2p-h60-end-turn/report.md), [аудит](../artifacts/deployments/ppo-c2p-h60-end-turn-5090-warmup/audits/final-complete/audit.json), [удаление](../artifacts/deployments/ppo-c2p-h60-end-turn-5090-warmup/instance-deletion.json) |
| PPO C2P смешанный self-play | `rl-ppo-c2p-h60-selfplay.json` | M2-c2p-preview, `end_turn`, наследование Adam актора и адаптация критика | **Завершён по лимиту решений.** 4 197 816 решений, 112 роллаутов, 8 167,7 активных с, 6 315 принятых шагов Adam и 0 отклонённых. Development‑512 против CP, родитель и вехи 1/2/3/4 Mi: 361/31/120, 358/34/120, 374/34/104, 372/29/111, 371/28/113. Выбран `M3-c2p-selfplay` (3 Mi, J=51). На Additional‑256 против CP: 195/14/47 против 176/14/66, +7,42 п.п., парный 95% ДИ [0,00; +14,84] п.п. H2H: 141/18/97, баланс +17,19 п.п., 95% ДИ [+3,91; +30,86] п.п. Кандидат прошёл критерий подтверждения. Аудит пройден, инстанс 61530420 удалён. | [Итоговый отчёт](../artifacts/rl/ppo-c2p-h60-selfplay/derived/final-report.md), [Additional](../artifacts/rl/ppo-c2p-h60-selfplay/confirmation.json), [аудит](../artifacts/deployments/ppo-c2p-h60-selfplay-5090-m2/audits/173330ab-c370-4d86-90af-4e9617abf263/audit.json) |
| PPO C2PA смешанный self-play | `rl-ppo-c2pa-h60-selfplay.json` | C2P self-play `M3-c2p-selfplay`, `action_context_v1` (+99 072 парам.), наследование 3 групп Adam + новая группа `action_context` (`lr=5e-6`) | **Завершён 22 ноября по лимиту решений; рабочая модель остаётся `M3-c2p-selfplay`.** 4 195 722 решений, 113 роллаутов, 5 988,7 активных с на RTX 5090, 6 330 принятых шагов Adam и 0 отклонённых. Development‑512 против CP, родитель и вехи 1/2/3/4 Mi: **372/29/111**, **379/30/103**, **377/24/111**, **375/29/108**, **375/32/105**; H2H‑512 против `u0`: **238/36/238**, **234/36/242**, **251/36/225**, **259/26/227**, **262/35/215**. Выбран `c2pa-selfplay@4Mi` (`update-0113.pt`, 4 Mi, J = 50). Additional‑256 против CP: **191/12/53 (74,61%)** против **195/14/47 (76,17%)**, −1,56 п.п., 95% ДИ [−8,20; +5,08] п.п.; H2H‑256: **131/15/110**, +8,20 п.п., 95% ДИ [−5,08; +21,48] п.п. При нулевом `out_proj` и `lr=5e-6` блок `action_attention` остался вблизи нуля (вклад в центрированные логиты 0,00165 RMS, 0/842 смен argmax на 16 боях Dev). Аудит пройден, инстанс 61956309 удалён; `test` закрыт. | [Отчёт](../artifacts/rl/ppo-c2pa-h60-selfplay-optimized/report.md), [Подтверждение](../artifacts/rl/ppo-c2pa-h60-selfplay-optimized/confirmation.json), [аудит](../artifacts/deployments/c2pa-5090-optimized/audits/f3db3104-f55c-407e-8f5d-8be1efdb7050/audit.md), [удаление](../artifacts/deployments/c2pa-5090-optimized/instance-deletion.json) |
| Фиксированный ансамбль `M2-c2p-preview` и `c2p-end-turn@2Mi` | Вероятности 50/50, T = 0,5, локальный CUDA FP32, без обучения | Две замороженные модели, `end_turn`, 60 раундов, тот же Development-512 | **Критерий продолжения не пройден.** 352/34/126 (68,75%) против 361/31/120 у родителя, разница −1,76 п.п., 95% ДИ по мирам [−6,45; +2,73] п.п. Прибавилось 57 побед, потеряно 66. Additional пропущен. Реплеи проверены, веса сохранены | [Отчёт](../artifacts/rl/c2p-u171-u107-ensemble-end-turn/report.md), [Сводка](../artifacts/rl/c2p-u171-u107-ensemble-end-turn/summary.json) |
| C2P, сравнение развилок | configs/rl-c2p-rollout-comparison-4090.json | M2-c2p-preview обучаемая политика и политика доигрывания; `c2p-end-turn@2Mi` для альтернатив; новый Adam | **Завершён 16 ноября: no_development_gain.** Сбор (7486,2 с на RTX 4090): 208 исходных боёв, 831 отобранная развилка, 806 завершённых (12 896 продолжений). Принято 61 учебная пара (7,57%; both_zero 597, one_zero 119, opposite_signs 29). Обучение (211,8 с): 2 эпохи, 4 шага Adam (pair_loss 0,455→0,330, итоговый полный KL=0,01254≤0,015). Development-512: **352/36/124 (68,75%)** против родительских **361/31/120 (70,51%)**, разница −1,76 п.п., парный 95% ДИ по мирам [−5,86; +2,15] п.п. (переходы W→L 37, L→W 34). Выбран родитель, Additional пропущен. Все 841 файл выгружены и проверены (passport и evaluation_completeness passed), инстанс 60833461 удалён; `test` закрыт | [Отчёт](../artifacts/rl/c2p-rollout-comparison-4090/report.md), [результат](../artifacts/rl/c2p-rollout-comparison-4090/result.json), [аудит](../artifacts/deployments/c2p-rollout-comparison-4090-run/audits/b7f8ed9d-1ac3-44ad-81a9-5beb33b56a30/audit.json), [подготовка](../artifacts/preparations/c2p-rollout-comparison/report.md) |
| C2P, сбор корпуса развилок v2 | `rl-c2p-rollout-comparison-v2-collection.json` | M2-c2p-preview для доигрывания, `c2p-end-turn@2Mi` для альтернатив; двухступенчатый фильтр; только сбор | **Завершён 16 ноября**, RTX 4090 / EPYC 7742, инстанс 60913593: 1028 исходных боёв, 4096 завершённых развилок, 330 пар; first_group_zero3396, прочие отклонения 370. Активное время 5383,3 с включая PPMd-финализацию; доставка 4120 файлов проверена. Аудит incomplete: общий аудитор не поддерживает учёт этого протокола; замороженный паспорт отдельно проверен. | [Корпус](../artifacts/rl/c2p-rollout-comparison-v2-collection/), [Запуск](../artifacts/deployments/c2p-rollout-comparison-v2-4090-run/) |
| C2P, обучение на корпусе развилок v2 | `rl-c2p-rollout-comparison-v2-training-4090.json` | M2-c2p-preview, новый Adam; замороженный v2-корпус 330 пар/12096 опор | **Завершён 16 ноября: kl_limit.** После 11 попыток Adam (первая эпоха) полный KL=0,063773>0,015; откат к исходному проверенному состоянию, 0 сохранённых шагов. Кандидат побитово равен родителю, Adam пуст; Development/Additional пропущены. Этап 576,9 с с подготовкой/архивированием, код 0; доставка проверена, замороженный паспорт проверен отдельно, общий аудит `incomplete`. **Инстанс 60913593 сохранён по указанию пользователя** | [Результат](../artifacts/rl/c2p-rollout-comparison-v2-training-4090/result.json), [обучение](../artifacts/rl/c2p-rollout-comparison-v2-training-4090/training.json), [Запуск](../artifacts/deployments/c2p-rollout-comparison-v2-training-4090/) |
| Пилот C2PA, CPv2 + CP + self-play, 27 ноября | `rl-ppo-c2pa-h60-cpv2-pilot.json` | `M3-c2p-selfplay`, `end_turn`, `two_visible_compact_v1` | RTX 5080 16 ГБ. Два пилота по три роллаут на тренировочных мирах. При LR новых веток 5e−5 и 1e−4 RMS вклада action attention перед R3 составил 0,00249 и 0,00392 при допуске от 0,015. Доля смен argmax составила 0,063% и 0,087% при допуске от 0,2%. Критик прошёл оба прогона: EV на контактных боях против CPv2 перед R3 составила 0,419 и 0,576. Полный прогон на 5090 не запускался. Development, Additional и закрытый `test` не использовались. | [Первый пилот](../artifacts/rl/ppo-c2pa-h60-cpv2-pilot/derived/pilot-report.json), [повтор](../artifacts/rl/ppo-c2pa-h60-cpv2-pilot-retry/derived/pilot-report.json) |
| C2PA-pre-GELU, CPv2 + CP + self-play | `rl-ppo-c2pa-pre-gelu-h60-cpv2.json` | `M3-c2p-selfplay`, `end_turn`, `two_visible_compact_v1` | В единственном пилоте на RTX 5080 после 171 принятого шага RMS вклада attention 0,01928, смены argmax 0,663%, EV перед R3 на контактах CPv2 0,527. На RTX 5090 ранний стоп `no_development_gain` после 2 131 652 решений, 59 роллаутов, 3 178 принятых шагов и 3 785 активных секунд. На Development-512 от 0 до 1 и 2 Mi победы над CPv2 составили **255 → 269 → 278** (`c2pa-dirty@2Mi`), над CP **393 → 400 → 393**, баланс H2H с `M3-c2p-selfplay` **0 → −9 → −10**. Для продолжения требовалось 280 побед над CPv2 хотя бы на одной вехе. Выбрана исходная модель, Additional и `test` не использовались. | [Пилот](../artifacts/rl/ppo-c2pa-pre-gelu-h60-cpv2-pilot/derived/pilot-report.json) · [Полный опыт](../artifacts/rl/ppo-c2pa-pre-gelu-h60-cpv2/report.md) |
| C2PA-pre-GELU, очищенные контакты, 28 ноября | `rl-ppo-c2pa-pre-gelu-h60-cpv2-clean-contacts.json` | `M3-c2p-selfplay` | Очищенный энкодер применялся к обеим сторонам. Смесь 60% CPv2, 10% CP, 20% current, 5% u0, 5% archive. Энтропия затухала с 0,002 до нуля за 4 Mi. Пилот на RTX 5070 Ti прошёл допуск после 162 шагов Adam, RMS attention 0,01682, EV на контактных боях CPv2 перед R3 0,536. На RTX 5090 ранний стоп `no_development_gain` после **3 179 437 решений**, 88 роллаутов, 4 668 принятых шагов и 5 517 активных секунд. На Development-512 (0/1/2/3 Mi) победы над CPv2 **251 → 238 → 257 → 273** (веха 2 Mi — `c2pa-clean@2Mi`) при пороге **285**, над CP **392 → 394 → 395 → 394**, баланс H2H **0 → +13 → +39 → +21**. Выбран `M4-c2pa-clean`. На Additional-256 против CPv2 **136/23/97** против **119/21/116** у исходной модели, прирост **+6,64 п.п.** с кластерным ДИ 95 **[+1,56; +11,72] п.п.** Против CP **202/11/43**, H2H **129/25/102**. `promoted=true`, целевой порог 192 побед против каждого бота ещё не подтверждён. Закрытый test не использовался. Серверный аудит опыта с очищенными контактами пройден. Локально сохранён пакет результатов с архивом оценок PPMd (37 120 файлов внутри). Инстанс `63004186` удалён после подтверждённой выгрузки. | [Пилот](../artifacts/rl/ppo-c2pa-pre-gelu-h60-cpv2-clean-contacts-pilot/derived/pilot-report.json) · [Отчёт](../artifacts/rl/ppo-c2pa-pre-gelu-h60-cpv2-clean-contacts/report.md) · [Подтверждение](../artifacts/rl/ppo-c2pa-pre-gelu-h60-cpv2-clean-contacts/confirmation.json) · [Аудит](../artifacts/deployments/c2pa-clean-contacts-5090-replacement/audits/dd650103-a273-4137-9e97-0540e647a38f/audit.json) · [Подтверждение удаления](../artifacts/deployments/c2pa-clean-contacts-5090-replacement/instance-deletion.log) |
| PPO с наградой за обмены | `rl-ppo-m4-round-exchange.json` | `M4-c2pa-clean` | Пилот на RTX 5060 Ti 16 ГБ прошёл допуск (15 / 13 / 31 принятый шаг). На 4 370 позициях R3 против CPv2 EV выросла с 0,462 до 0,502, MSE снизилась с 0,1484 до 0,1345. На RTX 5090 опыт остановился на 3 Mi по `no_development_gain`. Победы над CPv2 на 0/1/2/3 Mi — **273 → 271 → 277 → 260** при пороге **301**. Полный KL остановил все 85 обновлений, 67 в первой эпохе и 18 во второй. Медиана — 11 принятых шагов. Additional не подтвердил выбранную веху 2 Mi. | [Пилот](../artifacts/rl/ppo-m4-round-exchange-pilot/pilot-report.json) · [Парный замер KL](../artifacts/rl/ppo-m4-round-exchange-pilot/pilot-kl/benchmark.json) · [Отчёт](../artifacts/rl/ppo-m4-round-exchange/report.md) |
| PPO с наградой за обмены, v2 | `rl-ppo-m4-round-exchange-v2.json` | `M4-c2pa-clean`, эпизоды с 194 241 | Пилот с мягкой адаптацией критика принял по 63 шага. На 4 740 позициях CPv2 перед R3 MSE снизилась с 0,11665 до 0,11055, EV выросла с 0,49373 до 0,51282. На RTX 5090 прогон завершился на 3 Mi по `no_development_gain`. На Development-512 максимум составил 282 победы над CPv2 при пороге 301. На Additional-256 выбранная модель дала 137 побед над CPv2, 202 над CP и очный баланс +22. Продвижение не подтверждено. Следующий идентификатор эпизода — 212 930. | [Пилот](../artifacts/rl/ppo-m4-round-exchange-v2-pilot-soft-critic/pilot-report.json) · [Отчёт](../artifacts/rl/ppo-m4-round-exchange-v2/report.md) |
| PPO с учебной наградой за ничью | `rl-ppo-m4-loss-averse-v1.json` | `M4-c2pa-clean`, эпизоды с 212 930 | Шкала W/D/L `1 / 0,25 / 0`, критик и пять групп Adam от M4. Пилот прошёл допуск с 57/60/60 принятыми шагами. На RTX 5090 ранний стоп на 3 Mi после 80 сборов и 4 683 шагов. Победы над CPv2 на 0/1/2/3 Mi — **273 → 272 → 267 → 264** при пороге 301. На Side 1 с 5–7 юнитами против CPv2 счёт на 3 Mi вырос с **26/8/52 до 38/10/38**, против CP снизился с **54/5/27 до 43/14/29**. Очный баланс с M4 на 3 Mi составил +36. Отбор оставил M4. | [Пилот](../artifacts/rl/ppo-m4-loss-averse-v1-pilot/pilot-report.json) · [Отчёт](../artifacts/rl/ppo-m4-loss-averse-v1/report.md) |
| PPO с T=0,75 и условной наградой за ничью Side 1 | `rl-ppo-m4-t075-side1-draw-v1.json` | `M4-c2pa-clean`, сохранённые критик и Adam, эпизоды с 230 628 | На RTX 5080 пилот принял **63/60/60** шагов, прошёл behavior replay и начислил учебную награду за **38 из 75** ничьих. На 9 417 позициях до R3 MSE критика выросла с 0,12012 до **0,12801** при потолке 0,12512. EV упала с 0,44886 до **0,41099** при минимуме 0,41886. Пилот остановил опыт до основного запуска. | [Допуск пилота](../artifacts/rl/ppo-m4-t075-side1-draw-v1-pilot/pilot-report.json) |
| Повтор пилота Side 1 с другими шагами критика | `rl-ppo-m4-t075-side1-draw-v1-pilot-retry.json` | Тот же M4 и Adam, новые RNG namespaces, `value = 2e-5`, `value_actions = 4e-6` | На RTX 5080 пилот **прошёл допуск** с 60/60/60 принятыми шагами и behavior replay. На 8 956 позициях R3 MSE снизилась с 0,11438 до 0,11335, EV выросла с 0,51085 до 0,51172. Относительный сдвиг `value_actions.weight` после R2 составил 4,41% против 21,35% в первом пилоте. | [Допуск](../artifacts/rl/ppo-m4-t075-side1-draw-v1-pilot-retry/pilot-report.json) · [Сдвиг весов](../artifacts/rl/ppo-m4-t075-side1-draw-v1-pilot-retry/derived/critic-weight-shifts.json) |

Сила на целевых картах 10/12/16 с армиями 5–13 не следует из побед на 10×10.
Выбор по development и проверка additional отражают процедуру конкретного
протокола, а не независимое закрытое подтверждение обобщения.
Таблица сохраняет результаты до последующих изменений кода; она не обещает
воспроизведение нынешним evaluator без проверки паспортов и платформы.

### Второй этап M5

[Профиль продолжения](../configs/rl-ppo-m5-stage2.json) наследует
`update-0209.pt`, критик и Adam M5. Новый сбор начинается с эпизода 275 950.
Гипотеза состоит в том, что меньшая премия за ничью на Side 1 и равный вес
эпизодов сохранят победы в малых боях, а обучение против CPv2.06 повысит
конверсию раздельных стартов. Основная оценка сравнивает победы над CPv2.06,
сохранение результата против исторического CPv2 и CP и очный баланс с M5.
Базовые победы на Development-512 составляют 224, 326 и 401 против
CPv2.06, исторического CPv2 и CP соответственно.

[Пилот RTX 5090](../artifacts/rl/ppo-m5-stage2-pilot/pilot-report.json)
прошёл допуск с 60 принятыми шагами в каждом из трёх роллаутов.
На 8 076 позициях R3 MSE критика снизилась с 0,12842 до 0,11654,
explained variance выросла с 0,50168 до 0,53096.
[Профиль полного этапа](../configs/rl-ppo-m5-stage2-5090.json) задаёт
8700 активных секунд по [замеру пилота](../artifacts/rl/ppo-m5-stage2-pilot/stage2-budget.json).

[Полный этап](../artifacts/rl/ppo-m5-stage2/report.md) завершился на 3 167 798
решениях за 2757 активных секунд. На вехах 1, 2 и 3 Mi получено 240, 247 и
245 побед над CPv2.06 на Development-512 при пороге продолжения 250.
Выбранный чекпойнт 2 Mi набрал 327 побед против исторического CPv2 и 427
против CP. На Additional-256 у него 115 побед против CPv2.06 и 206 против CP,
у M5 — 122 и 204. Чекпойнт не прошёл подтверждение.

### M5 против CPv2.06 с пошаговым PPO

[Clean-v1](../configs/rl-ppo-m5-cpv206-clean-v1.json) проверяет совместный эффект
пошагового PPO, награды за спасённую ничью Side 1 по режиму старта, доли
CPv2.06 65% и бонуса нормированной энтропии 0,001. Допуск после 3 Mi требует
244 побед над CPv2.06 хотя бы на одной из первых трёх вех.
[Пилот RTX 5090](../artifacts/rl/ppo-m5-cpv206-clean-v1-pilot/pilot-report.json)
прошёл допуск с 63, 60 и 57 принятыми шагами Adam. На 10 966 позициях R3
MSE критика снизилась с 0,16398 до 0,15618, explained variance выросла
с 0,36298 до 0,37841. [Полный профиль](../configs/rl-ppo-m5-cpv206-clean-v1-5090.json)
задаёт 7800 активных секунд по [замеру пилота](../artifacts/rl/ppo-m5-cpv206-clean-v1-pilot/stage2-budget.json).

[Полный прогон](../artifacts/rl/ppo-m5-cpv206-clean-v1/report.md)
завершился на 8 395 008 решениях за 7311 активных секунд. На Dev-512
выбранный чекпойнт 8 Mi набрал 280/59/173 против CPv2.06, 342/44/126
против исторического CPv2 и 424/30/58 против CP. На Additional-256
он набрал 136/30/90 против CPv2.06 и 214/11/31 против CP. Очный баланс
с M5 составил +27. Чекпойнт прошёл подтверждение продвижения.
На Additional-256 прирост против CPv2.06 относительно M5 составил 16 побед
на раздельных стартах и четыре на контактных стартах Side 1. На фиксированных
траекториях пилота ошибка среднего прогноза критика в первый ход уменьшилась
относительно M5. Минимальную ошибку из трёх моделей дал чекпойнт прошлого
этапа на 2 Mi. [Парные срезы и калибровка](../artifacts/rl/ppo-m5-cpv206-clean-v1/paired-comparison.json)

### Продолжение M6

[M6](../configs/model-registry.json) — подтверждённый чекпойнт clean-v1 на 8 Mi.
[Продолжение](../configs/rl-ppo-m6-cpv206-continuation.json) наследует его
критик и Adam, начинает сбор с эпизода 319 815 и использует тот же профиль
PPO ещё на 8 Mi решений. Порог остановки — две соседние вехи с числом побед
над CPv2.06 ниже 280 на Dev-512.

[Зеркало CPv2.06](../artifacts/rl/cpv2.06-mirror-dev512/summary.json) на
Dev-512 дало 52/13/63 в 128 контактных боях с оцениваемой стороной Side 1.
M6 дал 49/13/66 на тех же позициях.

[Прогон](../artifacts/rl/ppo-m6-cpv206-continuation/report.md) остановился
на 4 215 970 решениях за 4022 активные секунды. Число побед над CPv2.06
на вехах 1–4 Mi составило 279, 283, 258 и 265. На 2 Mi очная серия против
M6 закончилась 218/73/221. Штатный отбор оставил M6, Additional-256 пропущена.

**M6, локальная проверка голов A1/A2.** Замороженные ствол и GRU, восемь эпох,
выбор по независимым мирам включая эпоху 0. На 2 858 перемещениях CPv2.06
в 32 отложенных боях обе головы получили 17,21% точного top-1: validation
выбрала эпоху 0 у обеих. На первом роллауте M6 продолжения (203 боя)
отложенная EV в 43 боях изменилась с 0,3663 до 0,3528, на раздельных
стартах с 0,3255 до 0,2914. Обе проверки ниже порога +0,03. Полный PPO
пропущен. [A1](../artifacts/rl/m6-unit-head-probes/actor.json),
[A2](../artifacts/rl/m6-unit-head-probes/critic.json).

Проба A1 сравнила две идентичные отобранные политики. Проба A2 одновременно
изменила агрегацию и убрала обученную сводку критика. Обе гипотезы о пользе
в PPO остались открыты. В опыте [ppo-m6-a1](../configs/rl-ppo-m6-a1.json)
проверяется только A1 при сохранённом критике M6. Контроль R76–100 выиграл
1771 из 3602 тренировочных боёв против CPv2.06 (49,17%). Пороги A1 —
52,5% в том же окне и 296 побед на Development-512 при штатном отборе.
Additional-256 и продвижение следуют правилу трёх соперников.

Пилот A1 на RTX 5090 прошёл допуск. После 192 шагов RMS 0,08264,
606 смен argmax в 36 838 свободных решениях (1,645%). На контактных
боях R3 EV критика 0,4921 у M6 и 0,4966 после R2. Из первых сборов
обоих пилотов 215 общих эпизодов совпали вплоть до последней команды;
контроль собрал ещё один эпизод. Прогноз на 8 Mi — 8555 активных секунд,
лимит — 9600. [Отчёт пилота](../artifacts/rl/ppo-m6-a1-pilot/a1-pilot-report.json),
[замер бюджета](../artifacts/rl/ppo-m6-a1-pilot/stage2-budget.json).

Полный A1 остановился после R74 на 3 158 148 решениях за 4108 активных
секунд. Вехи Dev-512 над CPv2.06 дали 293 / 275 / 266. Две подряд ниже 280,
окно R76–R100 отсутствует, Additional не проводилась, осталась M6.
На R1–R74 A1 совершил 33 отклонения Adam против 7 у контроля и завершил
2,45 эпохи в среднем против 2,95. Активная скорость 769 против 1042 решений/с.
В 22 сохранённых переходах R51–R74 симметричная подстановка весов отнесла
23,7% KL к A1 и 76,3% к остальной сети. Эта оценка относится к принятым
границам обновлений. [Локальный разбор](../artifacts/rl/ppo-m6-a1/kl-report.md).

**Офлайн-проверка критика M6.** 1 500 боёв, 294 880 решений, 34/9/14 тренировочных
миров в train/validation/test. У штатной головы R1, добавочного внимания V1 и
расширения V2 на 96 нейронов лучшей на validation оказалась эпоха 0. На свободных
решениях против CPv2.06 у V1 при LR ×5 за 2 580 шагов обучающая EV выросла
с 0,3738 до 0,5788, а validation EV снизилась с 0,3960 до 0,3316.
На test выбранный R1 совпал с M6: EV 0,4026 на 40 224 свободных решениях
в 244 боях против CPv2.06, ΔEV 0. Допуск +0,03 не пройден.
[Протокол](../configs/rl-m6-critic-probe.json), [тест](../artifacts/rl/m6-critic-probe/report.md),
[кривые по всем эпохам](../artifacts/rl/m6-critic-probe/derived/learning-curves.png).

**Ценность позиции M6 по доигрываниям.** Две серии по 1 200 позиций, 16 независимых
продолжений M6 при T=0,75 против CPv2.06 из каждой. На объединённом D1+D2 потолок EV
0,465, критик улавливает 0,507 предсказуемого разброса (97,5% ДИ 0,456…0,556,
1 112 позиций на 32 мирах). На парном тесте из 26 миров средняя метка дала линейному
зонду +0,035 относительно одиночной и −0,009 относительно M6. Дообученная штатная
голова прибавила +0,016. Порог +0,10 не пройден. При полной видимости противника
P(M6) выросла до 0,753. Итог по основному срезу после резерва остался неопределённым.
[Протокол](../configs/rl-m6-position-value.json), [отчёт](../artifacts/rl/m6-position-value/derived/report.md),
[первый просмотр](../artifacts/rl/m6-position-value/initial.json), [резерв](../artifacts/rl/m6-position-value/reserve.json).

**Локализация скрытых врагов в M6.** На первом собственном ходе при контактном старте
из клеточных эмбеддингов линейно извлекается 0,917 выигрыша публичной оценки A над постоянным
prior по секторной CE, из выхода GRU — 0,258 (237 позиций, 26 тестовых миров).
На 230 позициях D2 со стёртым следом восстановленная публичная история улучшила A на
0,092 ната [97,5% ДИ 0,033…0,155]. Относительный выигрыш полной GRU над обнулённой
ΔR_rec = 0,093 [−0,492…0,743]. По заранее заданному правилу следующий опыт относится
к пространственной или слотовой памяти. [Протокол](../configs/rl-m6-hidden-enemy-probe.json),
[секторные и клеточные оценки](../artifacts/rl/m6-hidden-enemy-probe/report.md).

**Ёмкость памяти M6 по префиксам.** На 33 087 учебных решениях обучены
штатная GRU (F0), внимание ко всей карте перед GRU (F2) и поклеточная GRU
с обменом по направлениям (F4), с переносом и со сбросом. После двух сеток
и 72 обучений тест остался закрыт. На второй сетке размах validation J между
тремя seed у F2 составил 0,0631 с переносом и 0,0976 со сбросом при допуске
0,05. F0 и F4 уложились в допуск в обоих плечах. На шести валидационных мирах
F4 с переносом снижала CE на D2/cleared относительно сброса на 0,0615 ната
на первой сетке и на 0,1035 на второй. Обобщение этого эффекта остаётся открытым.
[Протокол](../configs/rl-m6-memory-capacity.json), [отчёт](../artifacts/rl/m6-memory-capacity/report.md).

**Поклеточное считывание F0/F2/F4.** Выполнены 54 обучения на замороженном стволе M6.
После выбора 18 наборов весов на шести валидационных мирах однократно оценены 26 тестовых миров.
В 230 позициях D2 со стёртым следом перенос улучшил BCE с поправкой на D1 у всех трёх форм
(F0 +0,0071, F2 +0,0047, F4 +0,0055 ната). У F0 и F2 оба 95% ДИ для прироста recall включили ноль.
F2 также не подтвердила парное преимущество над F0 по BCE с переносом и по проваленному ранговому критерию.
F4 улучшила Recall@H на 1,91 п.п. [0,03; 3,79], но на 226 позициях с живой целью со стёртым следом
точечный прирост Recall стёртых составил −2,15 п.п. [−4,66; 0,27]. Итог по протоколу — `none`.
[Конфиг](../configs/rl-m6-cell-memory-capacity.json), [парные интервалы и результаты по seed](../artifacts/rl/m6-cell-memory-capacity/report.md).

**M6, сводка карты перед GRU (F2).** [Кандидат](../configs/rl-ppo-m6-f2.json)
и [пилот](../configs/rl-ppo-m6-f2-pilot.json) наследуют PPO контрольного продолжения.
Основная веха — 4 Mi. На 2 Mi досрочная остановка требует отставания от контроля
на обеих вехах, потери ≥16 побед на второй и верхней границы парного 95% ДИ ниже нуля.
Продление обсуждается при >280 победах на 3 Mi и ≥296 на 4 Mi до открытия Additional.
Механизм оценивается по MSE критика на первом решении с 16 исходами M6 и считыванию
направления последнего публичного наблюдения после стирания контакта.
Пилот RTX 5090 завершил три роллаута (126 842 решения, 189 принятых шагов).
До первого обновления все команды совпали в 216 общих боях с пилотом контроля.
После R2 на 9 441 решении R3 контактных боёв с CPv2.06 EV критика составила 0,581 при
пороге 0,556. Прогноз на 4 Mi — 4 053 активных секунды, лимит — 4 500 с.
[Пилот](../artifacts/rl/ppo-m6-f2-pilot/pilot-report.json),
[парные бои](../artifacts/rl/ppo-m6-f2-pilot/first-rollout-comparison.json),
[бюджет](../artifacts/rl/ppo-m6-f2-pilot/stage2-budget.json).

Полный прогон завершил 101 роллаут (4 235 182 решения, 69 мин активного времени).
На Dev-512 против CPv2.06 F2 выиграла 264 / 263 / 256 / 289 боёв на 1–4 Mi,
контроль равного бюджета — 279 / 283 / 258 / 265. На Additional-256 у F2
141/32/83, у контроля 141/24/91, у M6 136/30/90. Парный прирост F2 над
контролем по победам — 0,00 п.п. [−8,59; +8,98]. Кандидат не прошёл продвижение.
На 248 первых решениях контактного старта MSE относительно 16 доигрываний M6
снизилась против контроля на 0,0092 при 2 Mi и на 0,0043 при 4 Mi. Для раздельных
стартов и удержания направления стёртого контакта интервалы включили ноль на обеих вехах.
[Боевые результаты](../artifacts/rl/ppo-m6-f2/report.md),
[проверка чтения карты и памяти](../artifacts/rl/ppo-m6-f2/derived/map-pool-diagnostics.md).

**Пилот ε группы F2.** У нового пилота ε группы `map_pool` уменьшен с 10⁻⁵
до 10⁻⁶. Оба пилота от M6 завершили по 189 шагов Adam. На R3 нормы сдвигов
ключей и запросов составили 14,3× и 12,6×
от значений прежней F2. На 21 413 фиксированных решениях против CPv2.06 переход
к равномерному вниманию дал средний TV 0,00000477 (у прежней F2 — 0,00000377)
и ноль смен argmax в обоих пилотах. При отключении ветки у новой F2 сменилось
36 команд. Пороги TV и смены команды не достигнуты, условная боевая серия пропущена.
[Профиль](../configs/rl-ppo-m6-f2-eps-pilot.json),
[сравнение и условия допуска](../artifacts/rl/ppo-m6-f2-eps-pilot/derived/map-pool-pilot.md).

**F2 v2, масштаб 8 и ε группы 10⁻⁸.** После 181 шага Adam медианная доля
шага у запросов и весов ключей достигла 97,4% и 88,9%. На 21 413 общих
решениях при замене обученных весов клеток равномерными средний TV составил
0,0000708 при пороге 0,0025, смен первого выбора — 0 при минимуме 43.
Отключение всей ветви изменило 184 команды. На контактных решениях R3
критик после R2 также вышел за пределы допуска по MSE и EV. Опыт завершён
на R3 до боевой серии. [Профиль](../configs/rl-ppo-m6-f2-v2-pilot.json),
[парные измерения, критик и прогноз стоимости](../artifacts/rl/ppo-m6-f2-v2-pilot/derived/map-pool-pilot.md).

**M6, поклеточная память F4.** [Пилот](../configs/rl-ppo-m6-f4-pilot.json)
проверяет влияние переноса через ответ противника. Ядро и выход имеют
отдельные группы Adam с LR 2×10⁻⁴ и 2×10⁻⁵ и ε 10⁻⁸. После R3 оба режима
воспроизводят одни и те же публичные префиксы с начала боя. Из 21 413 свободных
решений 3 505 приходятся на начало следующего собственного полухода. На них
условия допуска требуют TV ≥ 0,0025, нижнюю границу 95% ДИ > 0,001, хотя бы
8 смен argmax и положительную нижнюю границу ДИ их доли. Интервалы строятся
по 57 мирам. Технический допуск включает проверку behavior replay, KL, шагов
Adam и критика относительно M6 на тех же контактных позициях. При допуске
512 пар с общими бросками сравнивают полный перенос со сбросом на границе полухода.

Пилот завершил 189 шагов Adam в трёх роллаутах на RTX 5090. После ответа
противника средний TV составил 0,001952 [0,001824; 0,002072], сменилось
8 из 3 505 первых команд. Полное отключение поклеточной ветви на всех свободных
решениях дало TV 0,002511 и 78 смен из 21 413. Допуск критика пройден,
порог TV для переноса через полуход остался недостигнутым. На этом проверка
остановилась до парных боёв. [Результаты пилота](../artifacts/rl/ppo-m6-f4-pilot/derived/cell-memory-pilot.md).

**M6 с двумя прошлыми картами.** [Пилот](../artifacts/rl/ppo-m6-map-history2-pilot/pilot-report.json)
прошёл допуск. В R1 все 216 боёв воспроизвели команды контроля. За три роллаута
приняты 192 шага Adam. На 9 432 контактных решениях MSE критика M6 и кандидата
после R2 составила 0,13929 и 0,13133, EV — 0,4342 и 0,4578. На R3 отключение
кадров изменило первый выбор в 461 из 38 780 решений.
[Полный прогон](../configs/rl-ppo-m6-map-history2-5090.json) начался с M6 и эпизода 319 815.
Правило `paired_control_harm` на 2 Mi не сработало. На Dev-512 против CPv2.06
вехи дали 289 / 276 / 276 / 272 победы против 279 / 283 / 258 / 265 у равного
контроля. Отбор сохранил M6 (280 побед), Additional-256 остался закрыт.
На 16 независимых мирах конечный чекпойнт 4 Mi сыграл 286/43/183 с историей
и 287/50/175 при её отключении. Равный контроль дал 279/51/182. Включение
кадров изменило команды в 474 из 512 боёв, разница побед составила −0,20 п.п.
с парным 95% ДИ от −3,13 до +2,54 п.п.
[Результаты](../artifacts/rl/ppo-m6-map-history2/derived/map-history-summary.md) ·
[Манифест независимых миров](../artifacts/preparations/m6-map-history2/manifest.json).
На 96 архивных боях при первом свободном выборе в полуход стирания последняя
клетка врага оставалась в снимках в 445 из 456 случаев. Удаление только этой
записи при том же предшествующем состоянии GRU сменило команду в 2 из 445 случаев.
[Разбор входа, весов и градиентов](../artifacts/rl/ppo-m6-map-history2/derived/microscope/report.md).
При стирании только исчезнувших вражеских отметок тот же чекпойнт сыграл 283/45/184.
Полные снимки изменили команды в 309 из 512 пар, дали 22 победы и стоили 19
(+0,59 п.п., парный 95% ДИ от −2,15 до +3,13 п.п.). [Парные бои](../artifacts/rl/ppo-m6-map-history2/derived/enemy-trace-battles/report.md)
В 81 из 309 разошедшихся пар позиции позже совпали вплоть до RNG, в 77 — уже при первой передаче хода. [Сверка состояний](../artifacts/rl/ppo-m6-map-history2/derived/enemy-trace-battles/reconvergence.json)

Пилот прогноза открытия при перемещении от M6 прошёл технические проверки R1–R3.
На 16 независимых мирах преимущество координат для парных BCE-зондов составило
+0,37 п.п. concordance; боевая голова R3 уступила зонду без координат на 4,76 п.п.
Прямое вмешательство в прогноз изменило 0 из 7 281 первых команд. Допуск к 2 Mi
не пройден. [Отчёт и оценки по мирам](../artifacts/rl/ppo-m6-reveal-pilot/derived/summary.md).
При замене прогноза фактом открытия первый выбор R3 изменился в 4 из 7 281 позиций.
С выученным коэффициентом источника произвольные вероятности команд могли изменить
первый выбор максимум в 24 позициях. [Подстановки и предел явного пути](../artifacts/rl/ppo-m6-reveal-pilot/derived/frozen-path.md).

Пилот прямого обучения GRU восстанавливать последнюю публично виденную клетку врага
прошёл технические проверки за три роллаута от M6. На 2 509 позициях в 16 независимых
мирах полная история сократила отставание от однокадрового считывания относительно
контроля на 0,01091 ната [0,00747; 0,01416]. У самого кандидата однокадровое
считывание осталось точнее на 0,02808 ната [0,00033; 0,05750].
По заранее заданному правилу опыт завершён на R3. Боевой эффект остаётся открытым.
[Четыре считывателя, допуск и выборка](../artifacts/rl/ppo-m6-enemy-trace-pilot/derived/summary.md)
При стирании последней серии наблюдений одного врага к следующей проверке сохранялось
в медиане 14,4% первоначальной разницы состояний GRU кандидата и 14,0% у контроля.
На 165 валидационных позициях первые команды сменились у кандидата один раз, у контроля — ни разу.
[Вмешательство и следующий шаг](../artifacts/rl/ppo-m6-enemy-trace-pilot/derived/summary.md#как-меняется-влияние-последнего-наблюдения-между-командами)
Для офлайн-сравнения на замороженной M6 выбрали сохранение последнего состояния GRU за
свой полуход и сводку всех его наблюдений. Контролем служило обычное чтение M6 после ответа.
Предварительный подсчёт на архивных train и validation дал 4 550 и 1 299 свободных решений
со стёртым следом после ответа противника. [Число решений по срезам](../artifacts/rl/ppo-m6-enemy-trace-pilot/derived/turn-summary-coverage.json)
[Проект опыта и условия перехода к боям](../artifacts/rl/ppo-m6-enemy-trace-pilot/derived/summary.md#предложение--отдельная-запись-за-свой-полуход)

На 16 новых мирах замороженной M6 сравнили четыре пустых слота, записи последнего
состояния GRU и покомпонентные максимумы за полуход. На 13 365 решениях после
ответа обе записи повысили CE относительно пустых слотов: на 0,06692 ната
[0,01154; 0,12714] и 0,05856 [0,00591; 0,11784] соответственно (совместные 95% ДИ).
Попадание в пределах одного гекса составило 17,59% / 18,38% / 18,51%.
По зарегистрированному правилу ни один способ записи не прошёл в боевой пилот.
[Отчёт, поздние решения и три парных сравнения](../artifacts/rl/m6-turn-record/report.md)
В отдельном сравнении исходной M6 на тех же 512 расстановках штатные поклеточные
отметки скрытых врагов дали против CPv2.06 267/49/196, их отключение — 257/60/195.
С отметками приобретено 56 и потеряно 46 побед, +1,95 п.п. [−2,15; +6,45].
В 392 из 472 первых расхождений на карте оставались только свежие отметки.
Контроль давности от двух ходов соперника предложен для проверки этого входа.
[Парные бои и аудит наблюдений](../artifacts/rl/m6-turn-record/report.md#использование-активных-отметок-исходной-m6)

Стёртый след, удовлетворяющий условиям чтения, встречался в 219 из 267 побед
и в 187 из 245 ничьих и поражений исходной M6. Предложена боевая проверка:
при одинаковом текущем входе и разных публичных историях выяснить, когда
история меняет выгодный манёвр и может ли сеть использовать её для победы.
[Покрытие и предложение](../artifacts/rl/m6-turn-record/report.md#где-исход-боя-может-зависеть-от-памяти)

Пилот выбора фланга дал 0 пригодных пар из 64 на восьми тренировочных мирах.
В 52 парах хотя бы в одной версии на развилке оставался виден стрелок.
Ещё три пары дошли до побитового сравнения с одинаковыми легальными командами,
но текущие карты различались по активным отметкам. Доигрываний не было.
Для проверки пользы истории сначала нужна воспроизводимая пара с одинаковым
текущим входом после исчезновения стрелков и стирания отметок.
[Результаты и разбор двух расстановок](../artifacts/rl/m6-flank-memory-pilot/report.md)

На карте №28 после изменения второго маршрута разведчика, HP и размещения стрелков
построена одна воспроизводимая пара. После двух ответов CP прежние клетки открыты
и пусты, совпали все текущие тензоры M6 и 33 легальные команды. M6 в обоих
префиксах выбрала ход воина на 10. У map-history2 первый выбор различался.
Перенос только координат стрелков в старшем снимке при фактической GRU изменил
вероятности, сохранив первый выбор в обеих версиях. Четыре ветви проверены на
одном seed. Для сравнения пользы фланга остаются пары на новых мирах с одинаковой
давностью наблюдения и независимые броски.
[Развилка, реплеи и подстановка в снимке](../artifacts/rl/m6-flank-memory-pilot/report.md#pair-28-witness)

На четырёх учебных мирах построены четыре пары с одинаковой давностью последнего
наблюдения стрелков и совпадающим текущим входом. В 128 доигрываниях разработки
ход к прежнему флангу стрелков дал 28 против 10 побед на первом фланге и 20
против 16 на втором (по 32 на манёвр и фланг). На 32 новых мирах среди 2 048
заранее заданных пар пригодных не оказалось. Проверка остановлена до предложений
моделей. Независимой оценки пользы правильной истории и сравнения со свободной
M6 нет. [Протокол, отбор и результаты](../artifacts/rl/m6-flank-intervention/report.md)

На всех четырёх парах разработки M6 выбрала одинаковую первую команду при обеих
историях, как и map-history2. На тех же 64 сочетаниях физической позиции и броска
свободная команда M6 дала 41 победу, выбранное по разработке правило — 48.
На прежних маршрутах раздельный подбор дал четыре пары в четырёх из 32 миров.
При отборе маршрута по рельефу и видимости на восьми других тренировочных мирах
получены две пары на каждом из четырёх миров и ни одной на остальных четырёх,
при лимите 128 односторонних префиксов с CP на мир. Выборки для независимого
боевого решения пока нет.
[Команды и доигрывания разработки](../artifacts/rl/m6-flank-intervention/development/free-actions-followup/result.json) ·
[Повтор генератора](../artifacts/rl/m6-flank-intervention/terrain-generator-reproduction/result.json)

Независимая очередь фланговых развилок завершена на 216 новых родителях.
Среди первых 96 годны 20 миров при боевой квоте 32, всего годны 44 при квоте
команд 72. В описательном сравнении M6 и map-history2 сменили первый выбор
по 3 раза на 88 развилках (по 3/44 миров, на разных развилках).
Среди 90 одиночных пар смены составили 0 и 1 соответственно. Боевые исходы
не открывались, порог +2,5 п.п. для новых годных миров не проверен.
[Полная очередь, команды и результаты](../artifacts/rl/m6-flank-queue/report.md)

В этих 176 физических позициях свободная M6 выбрала предписанное перемещение
к прежнему флангу 20 раз, противоположное — 21 раз, другую команду — 135 раз.
Для отдельного описательного сравнения обоих манёвров со свободной M6 и оценки
подмены истории у M6 на всех 44 мирах потребуется 3 936 уникальных продолжений.
[Разбор выбора и объёма](../artifacts/rl/m6-flank-queue/choice-audit.json)

## Тактический ИИ и отдельные исследования

<a id="combat-ai-и-отдельные-исследования"></a>

| Исследование | Установленное свидетельство | Где читать |
|---|---|---|
| CPv2.06, совместный план группы и память о контактах | На фиксированных сериях против M5 выиграл **20/20** малых боёв (argmax) и **18/20** больших со сменой сторон (T=0,5). На Dev-512 с argmax получил **241/47/224**, или **252,75 очка** против **217** у CPv2.05. Вне пяти знакомых расстановок прирост **+36,5** за 502 боя, на 11 исходных картах вне подбора **+25,25** за 352 боя. На остальных 52 боях 13×13 побед стало 24 против 13. | [Малая серия](../artifacts/rl/cpv2-06-vs-m5/candidate-01/small20/summary.json), [большая серия](../artifacts/rl/cpv2-06-vs-m5/candidate-01/large20/summary.json), [парное сравнение Dev-512](../artifacts/rl/cpv2-06-vs-m5/dev512-generalization.json) |
| CPv2.05, развёртывание крупной группы | Против M5 на сериях подбора выиграл **20/20** малых боёв и **5/5** больших. На Dev-512 результат **205/48/259**, или **217 очков** против 206 у CPv2.04. После исключения обеих сторон пяти знакомых расстановок разница **+8,25** за 502 боя. На 11 исходных картах вне подбора разница **−1** за 352 боя. На 52 боях 13×13 вне знакомых расстановок разница **−2,25**. | [Малая серия](../artifacts/matches/m4-t075-side1-draw-v1-8mi-showcase-20/cpv2.05/summary.json), [13×13](../artifacts/matches/m4-t075-side1-draw-v1-8mi-showcase-20/cpv2.05-13v13/summary.json), [действия в бою](../artifacts/rl/cpv2-05-vs-m5/large-battle-activity.json), [парное сравнение Dev-512](../artifacts/rl/cpv2-05-vs-m5/dev512-generalization.json) |
| CPv2.04, прогноз ответа и лимит позиций | На одних и тех же 512 боях против M5, максимум 72 завершённых варианта, очки W + 0,25 × D. При лимите 240 позиций оценка с тремя прогнозными полуходами дала **206** против **130,25** у оценки сразу после плана (0,763 и 0,215 CPU-с/бой). При лимите 480 — **191** против **137** (0,774 и 0,220 CPU-с/бой). Параметры основной версии сохранены. | [240 позиций](../artifacts/rl/cpv2-04-vs-m5/dev512-forecast-ablation.json), [480 позиций](../artifacts/rl/cpv2-04-vs-m5/dev512-forecast-ablation-480.json) |
| CPv2.04, координатор с выбором боевого плана внутри TacticAI | На Development-512 против M5 бот получил **194/48/270**, или **206 очков** по W + 0,25 × D. При старте в контакте — 94/20/142, при раздельном старте — 100/28/128. На тех же расстановках CPv2.03 набрал 221,5 очка. | [Оценка](../artifacts/rl/cpv2-04-vs-m5/dev512-tacticai.json) |
| CPv2.04, допуск риска и выбор плана | На 20 открытых расстановках M5, при базовом допуске 0 и 1 рискованной конечной позиции, обычный выбор дал **16/1/3** в обоих случаях. Пустых боевых поисков за серии — 43 и 25. При обязательном выборе исполнимого плана TacticAI результаты составили **7/1/12** и **8/0/12**. Расписание запросов и правила на случай отсутствия плана одинаковы. | [80 боёв по расстановкам](../artifacts/rl/cpv2-04-vs-m5/risk-arbitration-public20.json) |
| CPv2.04, продолжение боевого плана после случайного урона | На 20 открытых расстановках против M5 бот получил **16/1/3**, на карте 10009 победил. У координатора с повторным поиском при новом контакте и строгим сравнением урона было **14/2/4**, у опубликованного ранее варианта **13/4/3**. На исходной позиции 037 выстрел нанёс 30 вместо 27, вторую стрелу бот выпустил из той же очереди. | [Серия](../artifacts/matches/cpv2-04-rng-continuation/summary.json), [проверка решений](../artifacts/rl/cpv2-04-vs-m5/rng-continuation.json) |
| CPv2.03, выбор задач TacticAI координатором CP v1 | На слепом Development-512 против M5 бот получил **209/50/253**, или **221,5** по W + 0,25 × D при пороге 219. Результат CPv2.02 — 219,75. На карте 10011 CPv2.03 победил в 49-м раунде. Координатор выбрал атаку TacticAI 12 раз, прикрытие 6 раз и построение CPv2.02 63 раза. На 20 открытых расстановках счёт бота **14/1/5**. | [Допуск](../artifacts/rl/cpv2-03-vs-m5/comparison.json), [бой 10011](../artifacts/rl/cpv2-03-vs-m5/battle-04.json), [реплеи](../artifacts/matches/m4-t075-side1-draw-v1-8mi-showcase-20/cpv2.03/summary.json) |
| CPv2.02, поддержка союзников стрелками | На тех же Development-512 против M5 результат бота **205/59/248**, или **219,75** по W + 0,25 × D (CPv2.01 — 218). Без привязки выхода стрелка к действиям союзников оценка составила 213,75. На показательной карте 10009 лучник №4 с первого контакта занял позицию. К концу 7-го раунда он нанёс 95 урона, у CPv2.01 — 55. В 20 показательных матчах CPv2.02 выиграл 10, сыграл вничью 2 и проиграл 8, CPv2.01 — 12/2/6. | [Допуск](../artifacts/rl/cpv2-02-vs-m5/comparison.json), [первый вариант](../artifacts/rl/cpv2-02-vs-m5/unrestricted-deployment.json), [команды лучника](../artifacts/rl/cpv2-02-vs-m5/archer-4.json), [реплеи](../artifacts/matches/m4-t075-side1-draw-v1-8mi-showcase-20/cpv2.02/summary.json) |
| CPv2.01, пересмотр ожидания под ударом | Development-512 против `m4-t075-side1-draw-v1@8Mi` (update 209, argmax). С точки зрения бота CPv2 **144/42/326**, CPv2.01 **204/56/252**. По правилу W + 0,25 × D получено **218 против 154,5**. Контакт **105/22/129**, раздельный старт **99/34/123** у CPv2.01. На шести позициях battle-04 прежнее групповое ожидание сменилось четырьмя перемещениями и двумя выстрелами. В 20 показательных боях число полуходов с пропущенным доступным выстрелом и уроном от противника в ответ снизилось с 9 до 2. | [Допуск](../artifacts/rl/cpv2-01-vs-m5/comparison.json), [решения](../artifacts/rl/cpv2-01-vs-m5/replay-decisions.json), [пропущенные выстрелы](../artifacts/rl/cpv2-01-vs-m5/showcase-holds.json), [реплеи](../artifacts/matches/cpv2-01-vs-m5-showcase/summary.json) |
| CPv2, контакт `two_visible_compact_v1` | Производный `Development-512` (разделённые без изменений; в контактных каждая сторона видит ровно 2 юнитов врага, остальные `n − 2` вне обзора вплотную к своим видимым, 0 смежных вражеских пар на старте). Против `M3-c2p-selfplay` В/Н/П `CPv2`: контакт **109/20/127 (42,58%)**, без контакта **106/22/128 (41,41%)**, суммарно **215/42/255** (глазами `M3-c2p-selfplay`: **255/42/215, 49,80%**; за B на контакте победы `M3-c2p-selfplay` выросли с 29 до 52/128). Зеркало `M3-c2p-selfplay vs M3-c2p-selfplay` на контакте: сторона 0 **74/5/49 (57,81%)** против прежних 92/9/27 (71,88%) | [Оценка против CPv2](../artifacts/rl/cpv2/two-visible-compact/development-512.json), [зеркало M3-c2p-selfplay](../artifacts/rl/cpv2/two-visible-compact/mirror-u84-contact-256.json), [манифест](../artifacts/rl/cpv2/two-visible-compact/manifest.json) |
| CPv2 против CP | Прямой Development-512, 256 сохранённых расстановок со сменой сторон, 60 раундов, end_turn. W/D/L CPv2 **342/43/127 (66,80%)**. Контакт **160/23/73 (62,50%)**, без контакта **182/20/54 (71,09%)** | [Агрегаты по расстановке и стороне](../artifacts/rl/cpv2/direct-vs-cp-dev512.json) |
| CPv2, разведка после простоя в начале боя | Battle-04: разведывательный шаг в 4-м раунде, победа в 21-м (ранее в 25-м). Все 239 команд battle-03 совпали. Против M3-c2p-selfplay на Development-512 W/D/L CPv2: контакт **123/15/118**, без контакта **106/22/128 (41,41%)**, на 7 побед меньше предыдущей версии. Безусловная отправка разведчика со второго хода дала лишь 79/256 неконтактных побед | [Оценка](../artifacts/rl/cpv2/supported-opening-patrol/development-512.json), [показательная серия](../artifacts/matches/u84-vs-cpv2-showcase-20-supported-patrol/summary.json) |
| CPv2, разведка после полного лечения вне контакта | Battle-03 в показательной серии: первые 90 команд совпали с исходным реплеем, движение началось на 10-м раунде вместо 25-го. Development-512 против M3-c2p-selfplay: контакт **123/15/118** (48,05%), без контакта **113/23/120** (44,14%), суммарно **236/38/238**. Промежуточные версии дали 121 и 96 побед с ранним выходом из сбора, 121 и 111 со сбросом при новом контакте | [Итоговая оценка](../artifacts/rl/cpv2/recovered-scout/development-512.json), [показательная серия](../artifacts/matches/u84-vs-cpv2-showcase-20-recovered/summary.json) |
| CPv2 против замороженного C2P M3-c2p-selfplay | Алгоритмический координатор и поиск с доигрыванием двух ответов. Независимая проверка на тренировочных мирах (144 боя): контакт 35/72 побед, без контакта 36/72. Одна слепая оценка по сохранённому Development-512, argmax, 60 раундов, end_turn. W/D/L CPv2: без контакта **115/21/120 (44,92%)**, контакт **120/19/117 (46,88%)**. Оба порога (40% и 30%) пройдены | [Агрегаты Development](../artifacts/rl/cpv2/development-512.json), [отдельная серия](../artifacts/rl/cpv2/validation4.json), [порядок запуска](combat-ai.md#cpv2) |
| Ознакомительные бои PPO M1-c2-gae, 12 ноября | Argmax против CP: **6/1/13** в 20 боях на 20 разных открытых картах 10×10 из 20 миров; симметричные случайные составы 2–6 (по четыре боя каждого размера), по 10 боёв за сторону, оба противника не видны на старте, 60 раундов. Все реплеи проверены; серия для просмотра, не Development/Additional | [Серия и результаты](../artifacts/matches/ppo-u150-argmax-10x10-2to6-20261112/report.md), [проверка панели](../artifacts/matches/ppo-u150-argmax-10x10-2to6-20261112/viewer-checks.json) |
| APPROACH / локальные цели | Один переигранный матч; HP greedy/CP 399/0 → 259/0. Остальные 63 не запускались; общей оценки силы/ускорения нет | [Отчёт](../artifacts/combat-ai/approach-local-targets-20261103/report.md); [история](archive/combat-ai/combat-ai-port-plan.md) |
| Исследование сброса памяти CP | Самостоятельный протокол сравнения stateful/stateless CP. По наличию документа итог не установлен | [Протокол](archive/combat-ai/cp-reset-study.md) |
| CP–CP и лимит раундов, 9 ноября | 192 валидационные расстановки, одна траектория на 100 раундов. Ничьи: 25,5% при 30, 8,9% при 60, 3,6% при 100; 25 из 29 односторонних ничьих при лимите 30 позже выиграл лидер. Решение: train/dev 60, test 100 | [Отчёт](../artifacts/rl/cp-mirror-round-limits/report.md) |

Исторические протоколы, планы и дисковые инвентаризации перечислены в
[архивном индексе](archive/README.md). Для завершённого опыта исходный путь
протокола относится к ревизии, указанной в его паспорте.

## Сравнительное обучение и доигрывания

| Этап | Конфиг | Родитель / старт | Статус и главный результат | Артефакт и протокол |
|---|---|---|---|---|
| C2P, пошаговый KL по всему корпусу | `rl-c2p-rollout-comparison-v2-full-corpus.json` | `M2-c2p-preview` (обновление 171), новый Adam, корпус v2: 330 пар и 12 096 опор | **Завершено локально на RTX 4060 Ti.** Бюджет 2400 с, фактически 588,5 с. 1 принятый шаг из 4 попыток, `retry_limit`, принятый KL 0,01136. Парный Development: кандидат 359/36/117, родитель 361/31/120. Разница −0,39 п.п., 95% ДИ [−4,69; +3,71] п.п. Прирост не подтверждён, Additional отключён | [Результат](../artifacts/rl/c2p-rollout-comparison-v2-full-corpus/result.json), [Замер](../artifacts/preparations/c2p-full-corpus-local-timing/summary.json) |
| C2P, обучение только голов | `rl-c2p-rollout-comparison-v2-heads.json` | `M2-c2p-preview`, новый Adam только для голов, закреплённый корпус v2: 330 пар и 12 096 опор | **Завершено локально на RTX 4060 Ti.** 10/10 принятых шагов, 482,2 с с подготовкой и упаковкой, KL 0,003887. Для альтернатив предпочтения 0 → 10/175, argmax 0 → 9. Для исходного выбора предпочтения 155 → 149/155, argmax 155 → 145. Изменились 428/12 096 argmax на опорах. Парный Development: 360/38/114 против 361/31/120, −0,195 п.п., 95% ДИ [−3,125; +2,734] п.п. Прирост не подтверждён, Additional не было. Замороженные веса совпали побитово, счётчики Adam голов равны 10 | [Отчёт](../artifacts/rl/c2p-rollout-comparison-v2-heads/report.md), [Обучение](../artifacts/rl/c2p-rollout-comparison-v2-heads/learning.jsonl), [Замер](../artifacts/preparations/c2p-heads-local-timing/summary.json), [Проверка](../artifacts/preparations/c2p-heads-smoke/precheck.json) |
| C2P, продолжение обучения голов | `rl-c2p-rollout-comparison-v2-heads-continuation.json` | Состояние после шага 10, полный Adam и RNG. Опорная политика для KL — `M2-c2p-preview` | **Завершено локально на RTX 4060 Ti.** 25 принятых шагов суммарно (15 новых), 28 попыток. Шаг 26 отклонён при LR 1e-5, 5e-6 и 2,5e-6, принятый KL 0,014908. Всего 797,94/1800 с, из них 482,22 с унаследованы. Курсор 16 500, та же циклическая перестановка. Альтернативы: предпочтения 16/175, argmax 13. Исходный выбор: 144/155 и 138. Development 350/33/129 против повторно использованной оценки `M2-c2p-preview` 361/31/120, −2,15 п.п., 95% ДИ [−7,42; +2,93] п.п. Рабочая модель — `M2-c2p-preview`. Additional не было | [Отчёт](../artifacts/rl/c2p-rollout-comparison-v2-heads-continuation/report.md), [Обучение](../artifacts/rl/c2p-rollout-comparison-v2-heads-continuation/learning.jsonl), [Проверка](../artifacts/preparations/c2p-heads-continuation-smoke/precheck.json) |
| C2P, положительное масштабирование логитов | Сохранённые замороженные FP32-признаки, инференс головы на CPU | `M2-c2p-preview` и головы после шага 25, те же 330 пар и 12 096 опор | **Завершено без обучения или боёв.** При масштабе логитов `M2-c2p-preview` 0,818039 и KL кандидата 0,014908 парный loss равен 0,586664 против 0,595553 после обучения и 0,677231 у исходной модели. Ни один argmax не изменился. Снижения loss недостаточно, чтобы утверждать тактическое улучшение, установить механизм кандидата или опровергнуть качество меток | [Диагностика](../artifacts/rl/c2p-rollout-comparison-v2-heads-continuation/derived/logit-scale-diagnostic/report.md) |
| C2P, регрессия ценности действий | `rl-c2p-action-value.json` | Замороженный `M2-c2p-preview`, все 4096 развилок и 38 368 продолжений, разбиение миров 33/12/12 | **Завершено локально на RTX 4060 Ti.** 100 эпох и 1000 шагов за 4,37 с. Подготовка 108,09 с, 1028 попаданий в кэш, политика не загружалась. Выбрана эпоха 12 (G на отборе −0,259 п.п.). Подтверждение, 866 развилок из 12 миров: голова 73,180%, родитель 73,005%, альтернатива 73,328%, G −0,149 п.п., 95% ДИ [−0,901; +0,430] п.п. Критерий для опыта с политикой не пройден. Рабочая модель — `M2-c2p-preview` | [Отчёт](../artifacts/rl/c2p-action-value-v1/report.md), [Результат](../artifacts/rl/c2p-action-value-v1/result.json) |
| M4 против CPv2, ранний контакт | `rl-m4-contact-turn-diagnostic.json` | M4-c2pa-clean и критик v2@3Mi, 57 тренировочных миров | 256 позиций, 10 240 доигрываний. Отбор одного из четырёх ходов M4 по независимым броскам дал **+4,00 п.п.** побед [95% ДИ +1,70…+6,42]. После первой публично предсказуемой команды оба критика дали −0,24 п.п. на полной выборке. В 182 из 194 приобретённых побед обе ветви открывали клетки. | [Отчёт и срезы](../artifacts/rl/m4-contact-turn-diagnostic/report.md) |
| M4 против CPv2, замена одной команды | `rl-m4-contact-single-action.json` | M4-c2pa-clean, те же 256 позиций и парные seeds | 8 192 доигрывания с возвратом к argmax сразу после первой команды. Отбор по независимым броскам дал **+3,81 п.п.** побед [95% ДИ +1,53…+6,23], на Side 1 **+3,44 п.п.** [+0,92…+6,13]. Оба условия допуска к сбору одношагового корпуса выполнены. | [Отчёт и срезы](../artifacts/rl/m4-contact-single-action/report.md) |
| M4, сравнение команд по прогнозам W/D/L | `rl-m4-contact-ranker.json` | M4-c2pa-clean, 57 тренировочных миров, CPv2/CP 85/15 | 4 096 развилок, 65 524 доигрывания. На selection пространственная голова опередила простую на 0,15 п.п. при пороге 0,50. Простая голова, эпоха 20 и τ=0,120, на confirmation дала **G = −0,18 п.п.** [95% ДИ −1,54…+0,52] сверх лучшего постоянного ранга и +0,35 п.п. над M4. Допуск не пройден. | [Отчёт и срезы](../artifacts/rl/m4-contact-ranker/report.md) |
| M4, температура сэмплирования против CPv2 | `rl-m4-temperature-turn-diagnostic.json` | M4-c2pa-clean, 256 закреплённых контактных позиций на 57 тренировочных мирах, 128 парных Development-боёв на температуру | При T=0,5 / 0,75 / 1,0 потолок выбора одного хода дал **+2,44 / +3,71 / +4,69 п.п.** к argmax на отложенных бросках. На армиях 8–13 с картами 12×12 и 16×16 T=1,0 дал ещё **+4,94 п.п.** к потолку T=0,5 [95% ДИ +1,20…+8,93]. В полных партиях выиграно **59 / 57 / 48 из 128**. Относительно T=0,5 у T=0,75 **−1,56 п.п.** [−11,72…+8,59], у T=1,0 **−8,59 п.п.** [−16,41…−0,78]. | [Отчёт и срезы](../artifacts/rl/m4-temperature-turn-diagnostic/report.md) |
| C2P, сравнение вариантов полного хода | `rl-c2p-turn-comparison.json` | Замороженный `M2-c2p-preview`, исходные бои v2 из 33 тренировочных миров | **Сбор завершён локально.** 512 позиций из разных боёв, 4 варианта × 4 броска = 8192 проверенных продолжения. 2934,21 с с подготовкой, упаковка PPMd измерялась отдельно. W/D/L: argmax 1400/146/502, варианты sampling 1/2/3: 1410/136/502, 1405/146/497, 1403/155/490. Описательные парные разницы побед +0,488/+0,244/+0,146 п.п. Обучение и вывод об улучшении политики не проводились. Источники и веса родителя сохранены, архив проверен, код выхода 0 | [Результат](../artifacts/rl/c2p-turn-comparison-v1/result.json), [Отбор](../artifacts/rl/c2p-turn-comparison-v1/selection.json), [Парное сравнение](../artifacts/rl/c2p-turn-comparison-v1/derived/turn-review/report.md): отбор на двух бросках и оценка на двух других дали +1,17 п.п., 95% ДИ по мирам [0,00; +2,44]. В 654/818 перестановках команд итоговые снимки совпали |
| C2P, подтверждение закреплённых вариантов хода | `rl-c2p-turn-comparison-confirmation.json` | Замороженный `M2-c2p-preview`, 71 закреплённая позиция из 29 тренировочных миров | **Завершено локально.** 1136 проверенных продолжений, новые парные броски 4–11 и исходные потоки sampling. Отбор 378/72/118 против argmax 280/102/186 (по 568). Разница с равными весами позиций **+17,25 п.п.**, кластерный 95% ДИ по мирам **[+10,80; +24,07] п.п.** (10 000 выборок, seed 20261103). Знаки по позициям 41/21/9 (положительные/нулевые/отрицательные) описательны. Учтены все 71 позиция, включая 37/568 пар с одинаковым граничным состоянием. Подтверждена средняя польза отбора на группе. Выбору по публичной истории модель не обучалась. Сбор 612,67 с с подготовкой, проверенный PPMd 14,49 МБ. Параллельная игра влияла на замеры, узкие места не атрибутированы. Политика не обучалась и не продвигалась | [Кандидаты](../artifacts/rl/c2p-turn-comparison-v1/derived/turn-review/candidates.json), [План анализа](../artifacts/rl/c2p-turn-comparison-confirmation-v1/analysis-plan.json), [Результат](../artifacts/rl/c2p-turn-comparison-confirmation-v1/result.json), [Продолжения](../artifacts/rl/c2p-turn-comparison-confirmation-v1/continuations-summary.json) |
| C2P, обучение предпочтениям полного хода | `rl-c2p-turn-comparison-fit.json` | M2-c2p-preview; 8192 отборочных и 1136 подтверждающих продолжений; 33 тренировочных мира | **Завершён 19 ноября: прирост не подтверждён.** Обучение на RTX 4090 (Vast.ai, инстанс 61390071, удалён): **16/16** принятых шагов (2 эпохи, 0 отклонений, `accepted_step_limit`), 404,34 с из 3600 с бюджета; итоговый `full_kl = 0,001561 ≤ 0,015`, сдвиг argmax на `146/7000` опорах (2,09%; вне учебных продолжений `144/6963`, 2,07%). Парный Development-512 (локальный CUDA детерминированный FP32, 60 раундов, `end_turn`): кандидат **360/42/110 (70,31%)** против родительских **361/31/120 (70,51%)**, разница **−0,20 п.п.**, парный 95% ДИ по мирам **[−4,10; +3,91] п.п.** (переходы `L/D → W` 29 [21/8] против `W → L/D` 30 [13/17]; поражений −10, ничьих +11). Additional отключён протоколом; рабочая модель остаётся M2-c2p-preview | [Результат](../artifacts/rl/c2p-turn-comparison-fit-v1/result.json), [Обучение](../artifacts/rl/c2p-turn-comparison-fit-v1/training.json), [Шаги](../artifacts/rl/c2p-turn-comparison-fit-v1/steps.jsonl), [Запуск](../artifacts/deployments/c2p-turn-comparison-fit-v1-4090-run2/deployment.json), [Конфиг](../configs/rl-c2p-turn-comparison-fit.json) |
