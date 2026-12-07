# Работа с RL-запусками

Команды выполняются из корня репозитория. На Windows используйте
`.venv\Scripts\python.exe` вместо `python`.
`CONFIG` — JSON-конфиг, `RUN` — каталог результатов, `CHECKPOINT` — файл модели,
`ROLLOUT` — сохранённый сбор, `DEPLOYMENT` — каталог удалённого запуска,
`OUT` — отдельный каталог вывода. Условия опытов и результаты — в
[журнале прогонов](experiment-ledger.md#runs). Для выбора весов используйте [паспорт чемпионов](experiment-ledger.md#champions) и [реестр чекпойнтов](../configs/model-registry.json).

| Задача | Раздел |
|---|---|
| Полный PPO, включая CPv2 | [Локальный запуск](#локальный-запуск), [Vast.ai и пилоты](#удалённое-исполнение) |
| Возобновление или пауза | [Код и сохранённое состояние](#код-и-сохранённое-состояние), [пауза](#пауза-и-закрытие) |
| Текущие метрики и ETA | [Прогресс](#прогресс-процесса-ema-и-eta), [разбор времени и GPU](#производительность-и-gpu) |
| Отчёт, аудит, выгрузка | [Анализ сохранённого запуска](#анализ-сохранённого-запуска), [`evaluation.storage`](#передача-больших-наборов-json) |
| CPU/GPU-замеры и настройка | [Бенчмарки](#replay-полный-цикл-и-диагностика), [подбор runtime](#профилирование-collection-и-подбор-runtime) |
| Сравнительные протоколы | [Сравнительное обучение по доигрываниям](#сравнительное-обучение-по-доигрываниям) |

## Локальный запуск

Для смешанного PPO выберите конфиг из [журнала экспериментов](experiment-ledger.md).
Например, `configs/rl-ppo-c2pa-pre-gelu-h60-cpv2-clean-contacts.json` задаёт
смешанный сбор с CPv2, CP и self-play. Перед полным запуском отдельно подтвердите
его бюджет и выполните нужный пилот. [Параметры сбора и выбор числа процессов](#выбор-числа-процессов-сбора)

```powershell
python tools/run_cp_imitation.py prepare-corpus --config CONFIG --out CORPUS_OUT --game GAME_DIRECTORY --workers 4
python tools/run_cp_imitation.py train --config CONFIG
python tools/run_cp_imitation.py evaluate --config CONFIG
python tools/run_ppo.py run --config CONFIG
python tools/run_ppo.py resume --config CONFIG
```

`prepare-corpus` создаёт корпус из карт и параметров CONFIG. Обучение и оценки
пишут результаты в output конфига. Доступные фазы зависят от протокола;
список показывает `python tools/run_cp_imitation.py --help` или
`python tools/run_ppo.py --help`.
В target BC `--workers` задаёт число CPU-воркеров для сбора и подготовки
учебных данных. Для оценочных матчей используйте `--evaluation-workers`.

Для сравнения GRU с первого боя запустите оба конфига
`rl-ppo-gru-public-frame-pilot-{control,candidate}.json` через
`tools/run_ppo.py run`. Каждый завершает три роллаута и пишет
`initial-checks.json` и `pilot-result.json`. Сумма полей
`estimated_seconds_2Mi` даёт прогноз активного времени первой пары.
После согласования бюджета используйте конфиги `seed1`. Каждый оценивает
первые полные обновления на 1 и 2 Mi против CPv2.06. На машине с обеими
выгрузками команда `python -m civ5rl.experiments.ppo.public_frame_pair seed1`
считает парный результат и доигрывает расхождения на закреплённых флангах.
Для допущенного повтора используйте `seed2`.

Для тёплого перехода с M6 используйте
`configs/rl-ppo-m6-public-frame-transfer-pilot.json` и обычную последовательность
`package`, `launch --mode run --diagnostic-cpv2 --evaluation-device cuda`, `pull`.
Для трёх новых сборов с половинным LR в R1 используйте `configs/rl-ppo-m6-public-frame-r1-half-pilot.json`.
Этот профиль сверяет и переиспользует сохранённую нулевую серию. В `updates.jsonl`
записываются хеши политики при сборе и после обновления, ставки и счётчики Adam.
Перед первым сбором выполняется одна оценка с полной маской и переносом GRU
на Dev-512 против CPv2.06. Нулевая веха записывается в `public-frame-zero.json`,
результаты сборов до обновления — в `collection-r1.json` … `collection-r3.json`.
Критики исходной M6 и кандидата после R2 сравниваются на одних целях R3.

Для адаптации с текущей видимостью используйте `configs/rl-ppo-m6-current-visibility-2mi.json`
и `launch --mode run --evaluation-device cuda`. Первые три обновления используют
основной учебный поток. До R4 решение о продолжении записывается в `r3-gate.json`.
Допущенный прогон продолжает сохранённый R3. На конечной вехе `paired-development.json`
содержит парные результаты переноса и сброса GRU до и после PPO.

Для замера трёх свежих C2 используйте `configs/rl-fresh-c2-scouting.json`, команду `run_comparison.py precheck` или удалённый `launch --mode run`. Перед запуском передайте исторический архив в каталог, заданный `source_archive`, либо на Vast в `/workspace/fresh-c2-corpus/source`. Переменная `CIV5RL_FRESH_C2_ARCHIVE` задаёт другой путь. Выход содержит результаты проверки префиксов, раздельные замеры шагов BC и прогноз на 20 эпох; полное обучение согласуется по этому прогнозу. Для согласованной тройки используйте `configs/rl-fresh-c2-bc.json` и `launch --mode run`. В подкаталогах `A`, `B` и `C` находятся журнал шагов, метрики отложенных боёв и последний завершённый чекпойнт. Оценка использует эпоху 20 каждого плеча.

После оценки свежих C2 связывайте `A/B/C/checkpoints/epoch-20.pt` с SHA-256 в `paired.json`. Парные исходы каждой из шести серий хранятся по `case_hash` в `evaluations.json`. В `flanks.json` каждая развилка содержит две физические позиции. Пару со сменой команды учитывают один раз, даже если подмена изменила решение на обоих флангах.

Для оценки устойчивой скорости и перекрытия передач снимайте окно внутри одного непрерывного запуска BC. Короткий замер с новым пулом входных буферов включает холодную доставку даже после прогрева компилятора. [Замеры C с холодными и прогретыми буферами](../artifacts/benchmarks/fresh-c2-c-performance/report.md)

## Удалённое исполнение

Файлы передаются напрямую по HTTPS, без системных прокси. Для шаблона Vast нужен проброс
`-p 8443:8443`. Внешний порт берётся из `https_port` результата аренды
или из `VAST_TCP_PORT_8443` на инстансе. SSH запускает временный сервер и
передаёт клиенту сертификат и токен сессии. При обрыве скачивания пакета
остановленного запуска CLI повторяет передачу из уже подготовленного пакета.
Для передачи через прямое SSH-подключение задайте `--transport ssh-stdio`
в командах `launch` и `pull`. При выгрузке каждого файла проверяется SHA-256.

Нужны CONFIG, JSON подключения с `instance_id`, `host`, `port` и пустой DEPLOYMENT.

### Аренда и CPU-допуск

Для PPO после трёх школ C2 пакетируйте конфиги `rl-fresh-c2-ppo-a.json`, `-b.json` и `-c.json` по очереди на одной машине. `launch --mode run` проверяет исходы родителей на четырёх случаях против каждого бота и останавливается после трёх роллаутов. Файл `r3-budget.json` фиксирует восстановление и скорость R2–R3. После согласования бюджета используйте `launch --mode resume` для того же плеча. Все три сбора входят в 3 Mi.

При переносе до R3 запросите паузу на границе обновления и выполните `pull --keep-instance`. Проверьте разделы аудита `passport`, `ppo_ledger` и `checkpoints_adam_rng`. На новом инстансе подготовьте отдельный deployment из коммита исполнения и используйте `launch --mode resume --host-resume-reason "причина переноса" --evaluation-device cuda`. История обновлений и лимит R3 сохраняются. Если R2 и R3 прошли на разных хостах, укажите скорости обоих циклов рядом с их общей оценкой.

После выгрузки тройки используйте `python tools/run_comparison.py report --config configs/rl-fresh-c2-ppo-comparison.json`. На R3 команда сводит стоимость, сбор и обновления по плечам. После 3 Mi она также связывает серии по идентификаторам боёв. Фаза `evaluate` на конечной тройке дополнительно воспроизводит 88 фланговых развилок.

```powershell
python tools/remote_rl.py rent --profile 5090 --parallel 2 --cpu-score-min 1250
```

География поиска по умолчанию — вся Северная Америка и Европа, включая страны
Центральной Америки, Карибского бассейна и европейские страны за пределами ЕС.
Для отдельного поиска список можно задать через `--countries`.
Для `rent --profile 5090` проект задаёт максимум $0,70/ч, диск 80 GB и до двух
параллельных кандидатов. У оффера должна быть заявлена скорость загрузки от
400 Мбит/с. При проверке хоста обычная загрузка должна достигать большего из
200 Мбит/с и 20% заявленной скорости, загрузка с Hugging Face — 200 Мбит/с.
Явные параметры CLI переопределяют соответствующие значения на одну аренду.
Из `SUCCESS` сохраните JSON
подключения для `package --instance`. Для CPU-зависимого сбора применяется
`--cpu-score-min`; для BC без сбора он не нужен. Модели CPU и Single Thread — в
[справочнике](../configs/vast-cpu-ratings.json). Неизвестная модель останавливает
отбор до заполнения справочника. CPU-балл равен
`cpu_cores_effective × 100 × (PassMark Single Thread / 2067)`.
Для отбора используется число логических CPU, заявленное в оффере.
После аренды сборщик определяет доступный CPU-бюджет внутри контейнера.

Кандидаты по умолчанию идут по убыванию PassMark
Single Thread, при равенстве — по возрастанию цены. При этой сортировке
хост `154209` (RTX 5090, Ryzen 9 9900X3D) проверяется первым, если проходит
фильтры. Если запасной кандидат проходит проверки раньше, менеджер ждёт
результата `154209`. При успехе выбирается `154209`, при отказе — запасной.
Когда предпочтительный хост недоступен, сохраняется первый успешный кандидат.
Флаг `--sort-by` позволяет
явно выбрать `single-thread`, `cpu-score` или `price`. Для отладочного
профиля F4 задайте `--sort-by single-thread`: этот порядок доступен и без
минимального балла выделенных CPU. Для пилота PPO добавьте `--cpu-score-min 1250`.
`--min-vram-gib` задаёт минимальную VRAM по данным оффера.
Для поиска по нескольким моделям GPU повторите `--gpu-name` для каждой модели,
например `--gpu-name "RTX 4090" --gpu-name "RTX 5090"`. Указанные модели
заменяют модель профиля. Остальные фильтры действуют для каждой модели.

Для продолжений C от R141 пакетируйте `configs/rl-fresh-c-r141-50.json` и `configs/rl-fresh-c-r141-80.json` в отдельные deployment. Используйте `launch --mode run --evaluation-device cuda` для каждой ветви. Первый сбор входит в 2 Mi. Проверка начальной границы сохраняется в `parent-prefix-check.json`, родословная и локальная нумерация обновлений — в `updates.jsonl`. После прогрева проверяйте ETA и оставшийся активный бюджет через `ctl_rl.py progress --deployment DEPLOYMENT --exclude-compilation`. По достижении 2 Mi выполняются четыре серии Dev-512. Перед запуском второй ветви выгрузите первую с `pull --keep-instance`.

### Выбор числа процессов сбора

**Штатный запуск смешанного PPO.** При `self_play.enabled=true` в PPO after target BC
запускайте `run` или `resume` напрямую. Без явного runtime-файла сбор использует
80 сред, `streaming` и `worker_reply_size=1`. Число CPU-воркеров равно целой
части доступного CPU-бюджета с учётом affinity, cpuset и квоты cgroup, в пределах
от 1 до 80. По умолчанию на одной GPU работают три процесса инференса.
При одном или двух воркерах число процессов равно числу воркеров.
Фактические значения записываются в `RUN/runtime.json`. Например, на
хосте с квотой 30,72 CPU и достаточным affinity штатный сбор получит 30 воркеров.

**Когда сравнивать 1, 2 и 3 процесса.** На незнакомом CPU со слабым отдельным
ядром имеет смысл один раз измерить полный прогретый сбор при тех же средах
и воркерах. На RTX 4090 третий процесс сократил время относительно двух на
EPYC 7542 с 22,47 до 17,90 с. На Ryzen 9 9950X при двух разных CPU-бюджетах
тюнер выбрал два процесса. На вариант приходился один замер после прогрева.
[Результаты по хостам](../artifacts/benchmarks/collector-cpu-portability/report.md)

Для ручного выбора задайте `inference_processes` в файле для `--runtime-config`.
Если поле в файле пропущено, используется один процесс. Для нескольких
процессов задайте `collection_scheduler: "streaming"` и `inference_processes ≤ cpu_workers`.
Среды (`num_envs`) и воркеры (`cpu_workers`) делятся между процессами.
Учитывайте их память при оценке пика VRAM для обучения. В пилоте на RTX 4090
во время PPO R3 три процесса сбора суммарно занимали 2,38 GiB по NVML.
[Замер VRAM по процессам](../artifacts/benchmarks/collector-integrated-epyc/63209302/report.md)

### Подготовка, tuning и запуск

Для запуска смешанного PPO нужны чистое рабочее дерево и HEAD в origin.

```powershell
git push origin HEAD
python tools/remote_rl.py package --config CONFIG --out DEPLOYMENT --instance INSTANCE_JSON
python tools/remote_rl.py launch --deployment DEPLOYMENT --mode run --evaluation-device cuda
python tools/ctl_rl.py progress --deployment DEPLOYMENT --watch --interval 900
```

`package` собирает входы и описание запуска в DEPLOYMENT. `launch` готовит
окружение и запускает процесс; при поддержке протокола `tune` подбирает runtime.
Перед новой удалённой задачей с архивным транспортом CLI проверяет наличие
кодека PPMd. На Debian и Ubuntu он устанавливает 7-Zip через apt, если
исполняемый файл отсутствует и SSH-пользователь имеет нужные права.
Если нужен замер числа процессов, используйте следующую последовательность
для нового DEPLOYMENT. CARRIER — один сохранённый rollout `.pt` как минимум
с 80 открытыми тренировочными эпизодами.

```powershell
python tools/remote_rl.py package --config CONFIG --out DEPLOYMENT --instance INSTANCE_JSON --extra-input CARRIER
python tools/remote_rl.py launch --deployment DEPLOYMENT --mode tune
python tools/remote_rl.py launch --deployment DEPLOYMENT --mode run --evaluation-device cuda
```

После успешного подбора `run` и последующий `resume` в этом deployment используют
серверный `recommended-runtime.json`. Подбор выполняется до начала обучения.
Перебор числа воркеров включается отдельно через `launch --mode tune --tune-workers`.
Удалённый after-target-BC PPO без self-play требует подтверждённого подбора.

Для отдельного профилирования смешанного PPO используйте `launch --mode profile`
с тем же `--extra-input CARRIER` на этапе `package`. После `pull --keep-instance`
в `DEPLOYMENT/profiles/` доступны результаты и исходные сжатые Kineto-трассы.
Профилирование сохраняет отдельные результаты.

#### Пилот CPv2

Для пилота используйте отдельные CONFIG, DEPLOYMENT и выходной каталог.
Здесь PILOT_CONFIG — `configs/rl-ppo-c2pa-pre-gelu-h60-cpv2-clean-contacts-pilot.json`,
а PILOT_RUN — локальный каталог результатов, заданный конфигом.

```powershell
python tools/remote_rl.py package --config PILOT_CONFIG --out DEPLOYMENT --instance INSTANCE_JSON
python tools/remote_rl.py launch --deployment DEPLOYMENT --mode run --diagnostic-cpv2
python tools/remote_rl.py pull --deployment DEPLOYMENT --keep-instance
python tools/run_ppo.py pilot-report --config PILOT_CONFIG --out PILOT_RUN
```

Пилот ограничен тремя роллаутами на тренировочных мирах. Development и
Additional отключены. `pilot-report` читает сохранённый R3, показывает вклад
внимания после PPO R3, число принятых шагов и хеши входов в `R3_post`.
Для [пилота M4](../configs/rl-ppo-m4-round-exchange-pilot.json) отчёт сравнивает
M4 и критик после R2 на средней трети решений в одних и тех же боях R3.
В [пилоте с мягкой адаптацией](../configs/rl-ppo-m4-round-exchange-v2-pilot-soft-critic.json)
MSE должна строго снизиться, а EV должна быть не ниже максимума из 0,48
и EV M4 за вычетом 0,02. Отчёт также сверяет хеш актора до и после
адаптации R1 и показывает относительное изменение параметров обеих голов критика.
Пилот с `experiment.pilot_min_accepted_steps` требует хотя бы одну полную
эпоху и заданное число принятых шагов Adam в каждом из трёх сборов.
Отчёт показывает обе метрики по сборам. В этом режиме сравнение расписаний KL
пропускается. Пилот раундовой награды без этого порога сохраняет
`pilot-kl/benchmark.json` с прогретыми замерами KL и проверкой восстановления пачки.
Для пилотов [loss-averse](../configs/rl-ppo-m4-loss-averse-v1-pilot.json) и
[Side 1](../configs/rl-ppo-m4-t075-side1-draw-v1-pilot.json)
`R3_pre` сравнивает M4 и критик после R2 на всех решениях контактных стартов
против CPv2 в R3. Допуск требует `MSE ≤ MSE(M4) + 0,005` и
`EV ≥ max(0,35; EV(M4) − 0,03)`, а также успешный behavior replay,
завершённую эпоху и ≥36 принятых шагов в каждом сборе.
На отладочной карте этот профиль использует скомпилированный PPO без
захвата графов прямого и обратного проходов, чтобы уложиться в 16 ГБ VRAM.
При отдельном запуске стенда используйте `ppo-update --configured-epochs
--compare-kl-schedules` с предобновлённым `checkpoints/pending.pt` и `rollouts/latest.pt` пилота.
Для текущего смешанного PPO порог ранней остановки виден в JSON прогресса как
`early_gain_required_wins`. [Правило расчёта](rl-architecture.md#смешанный-ppo-с-cpv2)

Для отдельного сравнительного сбора при `package` задайте
`--tuning-source SAVED_COLLECTION`: каталог завершённого сравнительного опыта.
`launch --mode tune` измерит число воркеров. `launch --mode run` прочитает
`recommended-runtime.json` на сервере.

#### Второй этап M5

Используйте [отдельный пилот M5](../configs/rl-ppo-m5-stage2-pilot.json)
со штатными `launch --mode run --diagnostic-cpv2` и `pilot-report`.
Допуск сравнивает критики на контактных позициях R3 против CPv2.06.
Если не прошла только калибровка критика, повторите пилот с
[двумя эпохами прогрева](../configs/rl-ppo-m5-stage2-pilot-warmup.json).
При успешном пилоте выберите соответствующий профиль
[без прогрева](../configs/rl-ppo-m5-stage2.json) или
[с прогревом](../configs/rl-ppo-m5-stage2-warmup.json).

Проведите пилот на RTX 5090 с теми же настройками сбора и PPO, что у полного
запуска. Замерьте сбор, PPO и KL. Рассчитайте активное
время 8 Mi решений по прогретым полным циклам и сверьте работу по трём эпохам
с 2048 решениями на минибатч. Прибавьте разовый прогрев и компиляцию,
умножьте результат на 1,10 и округлите вверх до 300 секунд. Команда
`run_ppo.py pilot-budget --config CONFIG --out PILOT_RUN` сохраняет замер
и выводит JSON профиля полного запуска. В `--config` укажите выбранный
профиль полного этапа. Сохраните выведенный JSON в `configs/` и используйте
его для упаковки. Профиль замера содержит фактическую конфигурацию сборщика.
При смене машины сравните доступный CPU-бюджет и параметры сборщика с пилотом.
Оценки считаются отдельно. После 3 Mi продолжение требует хотя бы одной из
первых трёх вех с заданным числом побед из 512 над CPv2.06. Порог второго
этапа M5 равен 250, для clean-v1 — 244. При `performance.cuda_expandable_segments=true`
удалённый запуск и возобновление передают PyTorch `PYTORCH_ALLOC_CONF=expandable_segments:True`.
При `experiment.record_sampling_metrics=true` в каждом обновлении сохраняются
нормированная энтропия политики сбора и средняя масса вероятности вне top‑4
по решениям с несколькими легальными командами.

Для [пилота A1](../configs/rl-ppo-m6-a1-pilot.json) используйте тот же
`--diagnostic-cpv2`. После R3 отчёт сравнивает логиты с отключённым
и включённым вкладом A1 на общих публичных историях. Допуск требует
центрированный RMS ≥0,015 и смену argmax ≥0,2% среди решений с выбором,
а также прохождение проверок сохранённого критика и PPO. Бюджет рассчитывается
для [полного A1](../configs/rl-ppo-m6-a1.json).

Для [продолжения M6](../configs/rl-ppo-m6-cpv206-continuation.json) запускайте
[его пилот](../configs/rl-ppo-m6-cpv206-continuation-pilot.json) и привязывайте
бюджет той же командой `pilot-budget`. Правило `two_below_baseline` проверяет
каждую веху Dev-512. Прогон останавливается после двух соседних вех с числом
побед над CPv2.06 строго ниже нулевой оценки родителя. Результат на уровне
родителя сбрасывает серию.

### Восстановление и завершение

Для [пилота ε группы map_pool](../configs/rl-ppo-m6-f2-eps-pilot.json)
сначала выполните `python tools/run_ppo.py map-pool-precheck --config CONFIG` на машине
с архивом прежнего пилота F2. Команда фиксирует 512 пар на учебных мирах и
проверяет абляцию на прежнем R3. Проведите три роллаута через обычный
`launch --mode run --diagnostic-cpv2`. После выгрузки выполните
`python tools/run_ppo.py map-pool-pilot --config CONFIG` на той же машине, что и precheck.
Команда публикует `derived/map-pool-pilot.json`. Если пройдены все пороги,
она разыгрывает зафиксированные пары и дополняет результат.

Для [пилота F2 v2](../configs/rl-ppo-m6-f2-v2-pilot.json) используйте ту же
последовательность. R3 сравнивает обученное и равномерное внимание на 21 413
решениях с выбором. Требуются средний TV ≥0,0025, нижняя граница парного
95% ДИ по мирам >0,001, смена argmax ≥0,2% и медианная доля шага Adam ≥0,50
отдельно у запросов и весов ключей. Отключение всей ветви, RMS и энтропия
внимания публикуются для интерпретации. Для рассмотрения 4 Mi нужны хотя бы
одна разошедшаяся пара из 512, верхняя граница 95% ДИ разницы побед ≥0
и потеря максимум 12 побед. `pilot-budget` для [полного профиля](../configs/rl-ppo-m6-f2-v2.json)
сохраняет прогноз по R2–R3 и выдаёт профиль для запуска при прохождении обоих этапов.

Для [пилота F4](../configs/rl-ppo-m6-f4-pilot.json) выполните
`tools/run_ppo.py cell-memory-precheck --config PILOT_CONFIG`. Затем на
отладочном профиле Vast используйте `package --extra-input artifacts/rl/ppo-m6-f2-pilot/rollouts/latest.pt`,
`launch --mode profile` и `pull --keep-instance`. На одном минибатче измеряются
три шага прогрева и пять шагов Adam для каждой модели, включая восстановление
префиксов, затем отдельно пишутся трассы Kineto. Медианы, число решений
и отношение времени F4/M6 находятся в `profiles/profile-N/summary.json`.
Для замера на тренировочной карте передайте `--configured-runtime` в
`tools/bench_rl.py cell-memory`. Трассы включат события CPU и CUDA,
размер микробатча и режим обучающих графов берутся из конфига PPO.
После замера подготовьте отдельный deployment на RTX 5090 и выполните
`launch --mode run --diagnostic-cpv2`. После выгрузки
`tools/run_ppo.py cell-memory-pilot --config PILOT_CONFIG --out PILOT_RUN`
записывает парные метрики и условия допуска в `derived/cell-memory-pilot.json`.
При прохождении условий команда проводит 512 закреплённых пар на тренировочных мирах.

Для [пилота с двумя картами](../configs/rl-ppo-m6-map-history2-pilot.json) до аренды выполните
`tools/run_ppo.py map-history-worlds --config CONFIG --game GAME_DIRECTORY` и
`map-history-precheck --config CONFIG`. Манифест и проверка публичного префикса
сохраняются в `artifacts/preparations/m6-map-history2/`. На RTX 5090 запустите
пилот с `--mode run --diagnostic-cpv2`; для сравнения шага с M6 добавьте при упаковке
`--extra-input artifacts/rl/ppo-m6-f2-pilot/rollouts/latest.pt` и выполните `--mode profile`.
У каждой фазы своя проверенная выгрузка. После R3 используйте `pilot-report` и
`pilot-budget` для полного профиля. Локальный отчёт сверяет обе армии с архивом
первого роллаута контрольного пилота. Для допуска должны совпасть команды во всех
общих эпизодах до первого обновления Adam. После полного опыта на машине с диагностическими
мирами `map-history-battles --config FULL_CONFIG` разыгрывает три серии на фиксированной вехе.

Для проверки парных развилок с угрозой на фланге запустите
`tools/run_ppo.py flank-memory-pilot --config configs/rl-ppo-m6-cpv206-continuation.json`.
В `artifacts/rl/m6-flank-memory-pilot` сохраняются манифест маршрутов, причины отказа
и число совместимых префиксов. Для первой совместимой пары сохраняются четыре ветви
с общим seed будущего урона. Их исходы служат проверкой воспроизведения.

Для сравнения первого свободного решения выполните с тем же конфигом
`flank-memory-witness`, затем `flank-memory-prepare` и `flank-memory-play`.
Для подготовки можно задать `--evaluation-workers N`. По умолчанию используется
выборка разработки. После закрепления направления и оценки стоимости повторите
подготовку и доигрывания с `--flank-split independent`. Обе стадии используют один
каталог `--out` (по умолчанию `artifacts/rl/m6-flank-intervention`).
Манифест и результаты поиска сохраняются до первого выбора моделей. При недоборе
пар доигрывания соответствующей выборки пропускаются.

Фаза `flank-memory-terrain` отдельно проверяет выход пар с предварительным отбором
маршрутов по рельефу и видимости. Передайте `--flank-manifest PATH` с полями
`worlds` и `maps` (для каждого мира список `path` и `sha256`) и новый каталог
`--out OUT`. На мир отводится до 64 маршрутов и до 128 воспроизведений одного
фланга с CP, включая парные проверки. В результате сохраняются расстановки,
хеши публичных префиксов и расход бюджета. Эта фаза обходится без загрузки моделей
и доигрываний. [Проверенный манифест](../artifacts/rl/m6-flank-intervention/terrain-generator-audit/protocol.json)

Для независимой очереди используйте тот же конфиг и общий каталог вывода
(по умолчанию `artifacts/rl/m6-flank-queue`). Выполните по порядку:

1. `flank-queue-reference` фиксирует идентичности ранее использованных карт.
2. `flank-queue-freeze --game GAME_DIRECTORY` создаёт очередь новых родительских миров и четыре вырезки на мир.
3. `flank-queue-select` закрывает отбор для боёв и для сравнения команд. Порядок задаётся очередью; число процессов задаёт `--evaluation-workers N`.
4. `flank-queue-choices --describe-partial` открывает предложения обеих моделей после отбора. При недоборе это описательная оценка. Одиночные пары из остальных просмотренных миров выводятся отдельно.
5. `flank-queue-battles` доигрывает уникальные предложения на допущенной боевой выборке. При недоборе сохраняет статус пропуска.

Для сравнения записей за полуход используйте `tools/run_ppo.py` с
`--config configs/rl-m6-turn-record.json`. Фаза `turn-record-prepare --game GAME_DIRECTORY`
создаёт независимые миры и воспроизводит архивные наблюдения замороженной M6.
`turn-record-fit` обучает записи и считыватели, затем сохраняет веса и правило выбора в
`frozen.json`. `turn-record-confirm` играет закреплённые расстановки, проверяет
реплеи и выводит три парных интервала и выбранный вариант в `result.json`.
Повторный вызов после завершения возвращает сохранённый результат.

Для пилота памяти последнего контакта используйте `configs/rl-ppo-m6-enemy-trace-pilot.json`.
До запуска `tools/run_ppo.py enemy-trace-prepare --config PILOT_CONFIG` закрепляет
архивные публичные префиксы и разбиение по мирам. Отдельная команда
`enemy-trace-calibrate --config PILOT_CONFIG --device cpu --out OUT` воспроизводит
измерение норм градиента на пяти минибатчах первого роллаута M6.
После трёх удалённых роллаутов с `--diagnostic-cpv2` выгрузите пилот и выполните
`enemy-trace-pilot --config PILOT_CONFIG --out PILOT_RUN --device cuda` на машине
с архивом префиксов. Четыре CE, точность в пределах одного гекса и три парных ДИ
публикуются в `derived/enemy-trace-pilot.json`. Для расчёта стоимости и допуска
к 2 Mi используйте `pilot-budget --config configs/rl-ppo-m6-enemy-trace.json --out PILOT_RUN`.

Пилот прогноза открытия при перемещении использует конфиг
`configs/rl-ppo-m6-reveal-pilot.json` и ту же команду запуска с `--diagnostic-cpv2`.
Упаковка включает закреплённые случаи и карты, манифест и контрольный первый роллаут пилота M6.
После трёх роллаутов удалённый запуск выполняет `move-reveal-pilot`.
Для отдельного повторения используйте эту фазу с тем же конфигом и каталогом запуска.
Результаты по мирам и допуск находятся в `derived/reveal-pilot.json`.
Полный профиль использует `pilot-budget` и фиксированную веху 2 Mi.
На ней `map-history-battles` сравнивает два режима доступа к исчезнувшим отметкам.

Для [F2](../configs/rl-ppo-m6-f2.json) используйте трёхроллаутный
[пилот](../configs/rl-ppo-m6-f2-pilot.json) с `--diagnostic-cpv2`, затем
`pilot-report` и `pilot-budget` для полного профиля на 4 Mi. На каждой вехе
результат Dev сравнивается по мирам с родителем и чекпойнтом контрольного
продолжения на первом законченном штатном роллауте, пересёкшем веху.
При выполнении условия продления запуск приостанавливается
с причиной `extension_budget_review`. После решения завершить опыт на 4 Mi
фаза `evaluate` выполняет штатный отбор и подтверждение.

На локальной копии корпуса `m6-position-value` команда
`python tools/run_ppo.py map-pool-diagnostics --config CONFIG --milestone 2097152`
воспроизводит публичные префиксы и сохраняет парные результаты в
`RUN/derived/map-pool-2097152.json`. Для второй вехи укажите `4194304`.
Положительная разница MSE означает меньшую ошибку кандидата. Для направления
публикуются CE и парные интервалы прироста от состояния сверх общего кадра
и от переноса состояния относительно обработки одного кадра каждой моделью.
Вместе с контролем воспроизводятся три режима одного чекпойнта F2 —
обученное внимание, равномерное внимание и нулевая выходная проекция.

```powershell
python tools/remote_rl.py status --deployment DEPLOYMENT
python tools/remote_rl.py pull --deployment DEPLOYMENT --keep-instance
python tools/remote_rl.py launch --deployment DEPLOYMENT --mode resume
```

После завершения или ошибки сначала выгрузите состояние, затем выполняйте resume.
Повтор `launch` активного job присоединяется к нему. Для переноса незавершённого запуска на другой хост сохраняйте RUN/execution.json,
checkpoints и входные данные; checkout должен соответствовать записанному commit.

Для трёхстороннего PPO `launch --mode resume --continue-after-dual-target`
восстанавливает сохранённую границу победной остановки, если первый Additional
дал 188–191 победу по более слабой из двух серий против ботов и H2H неотрицателен.
После переноса на другой инстанс используйте тот же commit и сохранённые нативные
библиотеки. Отбор новой модели использует вехи после исходной границы.

После финальных оценок выгрузить, проверить и удалить привязанный инстанс:

```powershell
python tools/remote_rl.py pull --deployment DEPLOYMENT --delete-instance
```

Команде нужны credentials/keyring менеджера Vast. При ошибке доставки или аудита
инстанс сохраняется. Для раздельного выполнения используйте `--keep-instance`,
проверьте delivery receipt и audit, затем команды менеджера:

```powershell
python C:\Users\Roman\.codex\skills\vastai-instance-manager\scripts\vastai_instance.py delete INSTANCE_ID
python C:\Users\Roman\.codex\skills\vastai-instance-manager\scripts\vastai_instance.py inspect INSTANCE_ID
```

### Разделение зон (`repositories`, `inputs`, `mirror`, `scratch`)

| Каталог | Назначение |
|---|---|
| DEPLOYMENT | Подключение, пакет запуска, job и подтверждения доставки |
| RUN | Научные результаты, checkpoints и метрики |
| `CIV5RL_SCRATCH_DIR` | Временные подготовленные входы; не выгружаются с результатами |

### Передача больших наборов JSON

```powershell
python tools/ctl_rl.py archive-evaluations --run RUN
python tools/ctl_rl.py restore-evaluations --run RUN
python tools/ctl_rl.py restore-evaluations --run RUN --match RELATIVE_MATCH_DIR --out OUT
```

`archive-evaluations` проверяет архив и заменяет `evaluation/` на
`evaluation.storage/`. `restore-evaluations` возвращает распакованные файлы для
просмотра или resume. Формат — PPMd, словарь 256 МиБ, order 32, solid 4 ГиБ.
С `--match` команда выгружает один каталог боя вместе с `replay.json` в `OUT`.
Укажите путь относительно `evaluation/`. Полный архив остаётся на месте.
Для paused запуска архивирование выполняется отдельной командой после остановки.

`package` и `launch` упаковывают большие входные наборы JSON. На обеих машинах
нужен `7zz`, `7z` или `7za`. В новых deployment после завершения прогона сервер
выполняет аудит и собирает `evaluation.storage/`. `pull` получает готовый архив,
чекпойнты, отчёты и телеметрию через проверяемое зеркалирование `remote-python-ssh`.
При сбое передачи повторите `pull`, чтобы забрать тот же пакет. Подтверждение
доставки и аудит находятся в DEPLOYMENT. Для отдельного повторного аудита
используйте `ctl_rl.py audit`.

### Жизненный цикл deployment

`status` показывает состояние удалённого процесса. `pull` ждёт завершения job,
скачивает результаты в RUN и сохраняет аудит. Для paused, прерванных и старых job
аудит выполняется локально после выгрузки. По умолчанию инстанс сохраняется.
`--delete-instance` удаляет его после успешной выгрузки и проверки.

## Прогресс процесса, EMA и ETA

```powershell
python tools/ctl_rl.py progress --run RUN
python tools/ctl_rl.py progress --run RUN --watch --interval 900
python tools/ctl_rl.py progress --deployment DEPLOYMENT --watch --interval 900 --json
python tools/ctl_rl.py progress --run RUN --alpha 0.1 --exclude-compilation
```

Без `--watch` выводится один срез. `--interval` задаётся в секундах;
`Ctrl+C` завершает просмотр, обучение продолжается. `--deployment` читает
прогресс по SSH, `--run` — с локального диска. После выгрузки и удаления
инстанса используйте `--run`.

| Показатель | Как читать |
|---|---|
| EMA | Сглаженная скорость; `--alpha` задаёт вес последнего измерения |
| PPO decisions/s | Завершённые решения / активное время сбора и PPO |
| BC labels/s или steps/s | Скорость обучения в единицах соответствующего лимита |
| Work ETA | Остаток основной работы при наблюдаемой скорости |
| Other / conditional | Обязательные оставшиеся фазы / условные оценки |
| Active budget | Остаток времени фаз, расходующих активный бюджет |
| `fits` | Помещается ли прогноз в бюджет; неизвестно при недостатке измерений |

EMA обновляется по завершённой работе, не по частоте опроса. После resume
скорость измеряется заново. Текущий незавершённый rollout показывается отдельно
как collected. Development/Additional приостанавливают активные часы:
их время входит в общий ETA, но не в active-budget `fits`.

`--exclude-compilation` вычитает записанное время Dynamo callbacks. Это оценка
без измеренной компиляции, а не ускорение работающего процесса. До первых
измерений скорость и ETA неизвестны. Для paused/error ETA означает время
работы после возобновления; простои и будущие сбои в него не входят.

Автоматический срез находится в `RUN/derived/progress/latest.json` и может
отставать от процесса примерно на интервал записи. Постоянной выгрузки всего
RUN в фоне нет. Ошибка SSH при просмотре не останавливает обучение.

## Анализ сохранённого запуска

Отчёт запуска и файлы аудита хранятся в `artifacts/`. В [журнале прогонов](experiment-ledger.md#runs) укажите веху, научный результат и ссылку на отчёт. Для пилота, перешедшего в полное обучение, поместите ссылку в строку этого прогона. Результаты отдельных диагностик собраны в [досье кампаний](experiment-ledger.md#campaigns).

```powershell
python tools/run_cp_imitation.py report --config CONFIG --device cpu
python tools/run_ppo.py report --config CONFIG
python tools/ctl_rl.py audit --run RUN --out OUT
python tools/ctl_rl.py compare --before BEFORE --after AFTER --expected-n MATCH_COUNT --out OUT
python tools/ctl_rl.py snapshot --run RUN --out OUT --block-size 5 --last 20
```

Фаза `report` читает сохранённый запуск и обновляет отчёт, графики и
производные сводки. Для неё достаточно CPU. Для continuation и more-data BC
свидетельства проверки реплеев и завершение сохраняет `evaluate`, для
own-state BC их сохраняют соответствующие рабочие фазы. More-data BC записывает
`coverage.json` при сборе и `battle-comparisons.json` при оценке. Own-state BC
дополняет `battle-comparisons.json` после каждой оценки. `report` не меняет эти
файлы. Если завершённая оценка не содержит парных сравнений, отчёт сообщает
об отсутствующем артефакте. Стоимость пилота
сохраняет `benchmark`. Сводка NVML сохраняется в `gpu-analysis.json`.

В PPO после target BC `selected.json` содержит путь к выбранному чекпойнту
и `model_name`. В отчёте против CPv2, CP и опорной модели отображаются имена
из [справочника моделей](../configs/model-registry.json). Новые кандидаты
обозначаются именем опыта и вехой, например `c2pa-clean@2Mi`.
Сквозной номер `M` присваивается при внесении модели в справочник после
подтверждения на Additional-256 и принятия её как новой опорной точки.

| Команда | Вход | Выход |
|---|---|---|
| `run_ppo.py report` | CONFIG и сохранённое состояние RUN | Отчёт опыта по записанным результатам |
| `audit` | Остановленный RUN | Проверки checkpoints, учёта шагов и полноты оценок |
| `compare` | Два каталога оценок на одинаковых случаях | Разница побед и парный bootstrap по мирам |
| `snapshot` | RUN; `--last` ограничивает число updates | JSON, Markdown и `learning-curves-detailed.png` |

Если `audit` возвращает `incomplete` для работающего запуска, используйте
`snapshot` для промежуточного просмотра. У `compare` число миров, количество
bootstrap-выборок и seed задаются `--clusters`, `--samples`, `--seed`.
В snapshot training win rate объединяется по эпизодам, PPO-метрики усредняются
по updates блока. Эти команды читают сохранённые результаты, не запускают матчи.

Повторить открытую серию с выбранной моделью:

```powershell
python tools/ctl_rl.py play-cases --manifest SHOWCASE_MANIFEST --checkpoint CHECKPOINT --out MATCHES_OUT
python tools/view_combat.py MATCHES_OUT --port 8767
```

На входе manifest серии `civ5rl.showcase` и пустой MATCHES_OUT. На выходе —
матчи на сохранённых расстановках и seeds, доступные в локальной веб-панели. Соперника можно
выбрать через `--opponent` со значением `cp`, `cpv2`, `cpv2.01`, `cpv2.02` или `cpv2.03`.
По умолчанию действуют правила сброса хода из расстановок. Флаг
`--turn-reset-mode end_turn` или `--turn-reset-mode legacy` задаёт их для всей серии.

### Замена команды в policy–CP реплее

```powershell
python tools/ctl_rl.py branch-replay --source MATCH_DIRECTORY --command 30 --action move --unit 8 --target 4 3 --check-only
python tools/ctl_rl.py branch-replay --source MATCH_DIRECTORY --command 30 --action move --unit 8 --target 4 3 --checkpoint CHECKPOINT --out BRANCH_OUT
```

Нужны исходный матч с `case.json`, checkpoint его политики и пустой BRANCH_OUT.
Номер команды начинается с единицы, координаты — с нуля. `--check-only`
проверяет законность замены без доигрывания. На выходе — доигранный матч,
replay, result, final и case. Ветка появляется после обновления каталога панели.

| Флаг | Действие |
|---|---|
| `--action skip` / `fortify` | Ожидание/укрепление; цель не нужна |
| `--actions FILE.json` | Последовательность команд вместо одной замены |
| `--forbid-move-to X Y` | Запрет move/swap на клетку до конца текущего хода |
| `--continue-to-round N` | Продолжить сохранённый бой до указанного раунда |
| `--device cpu` | Выбрать CPU вместо CUDA |

Файл `--actions` содержит непустой массив, например
`[{"kind":"move","unit":8,"target":39}]`, где target — `y*width+x`.
Последовательность начинается с `--command`, затем играет модель.

## Код и сохранённое состояние

Перед обучением или сбором закоммитьте изменения Python/native-кода. Подготовку,
smoke и анализ можно выполнять в рабочем дереве. Первый запуск фиксирует commit
в RUN/execution.json; эта запись хранится вместе с артефактами и не входит в Git.

Требования к идентичности описаны в [архитектуре](rl-architecture.md#состояние-запусков-и-resume).
Для resume прочитайте commit из `execution.json` и вернитесь к нему в том же
workspace, предварительно сохранив свою работу:

```powershell
git switch --detach COMMIT
python tools/run_ppo.py resume --config RUN/resolved-config.json
```

Для BC и сравнительных сборов используйте их CLI `resume`. Игнорируемые Git
каталоги artifacts остаются на месте при переключении commit. В отдельный
worktree нужно также передать RUN и требуемые входные данные: Git их не копирует.
Сохраняйте весь RUN, включая execution.json и execution-binaries, checkpoints,
исходные корпуса и архивы; без них checkout
кода недостаточен для продолжения. При несовпадении нативных бинарников восстановите их из RUN/execution-binaries
в build. Повторная сборка не обязана давать побитово одинаковые файлы.

После рефакторинга следующий опыт может использовать существующий checkpoint
или завершённый корпус. Переигрывать предыдущие этапы и переписывать их паспорта
не требуется. Для незавершённого запуска без execution.json используйте исходные
инструменты его commit либо начните отдельный опыт от сохранённого checkpoint.

Для перехода на CUDA Graphs пространственной части PPO остановите опыт на границе
обновления. На той же карте сравните полный `ppo-update --configured-epochs`
с исходным результатом через `--baseline-result`. Для варианта с графами задайте
`CIV5RL_PPO_SPATIAL_GRAPHS=1`. Затем выполните
`remote_rl.py launch --deployment DEPLOYMENT --mode resume --spatial-graph-benchmark BENCHMARK.json`.
Команда использует состояние и tuning на том же хосте. Она сохраняет прежнюю
привязку к Git, границу и SHA-256 чекпойнта в `execution-spatial-graphs.json`,
записывает проверенную ревизию в `execution.json` и восстанавливает Adam и RNG.
Для нового запуска см. [настройку spatial-графов в профиле](#replay-полный-цикл-и-диагностика).

## Пауза и закрытие

```powershell
python tools/ctl_rl.py request-pause --run RUN --after-update UPDATE
python tools/ctl_rl.py request-pause --run RUN --after-epoch EPOCH
python tools/ctl_rl.py wait-and-finalize --run RUN --out OUT --timeout 600
python tools/ctl_rl.py close --run RUN --reason "Research stopped"
```

`request-pause` запрашивает остановку на границе update/эпохи. Дождитесь `paused`;
оценка на этой границе заканчивается до паузы. `wait-and-finalize` ждёт до
`--timeout` секунд и сохраняет промежуточный срез в OUT. `close` закрывает
остановленный запуск с указанной причиной.

Для продолжения используйте `run_ppo.py resume --config CONFIG` либо
`run_cp_imitation.py resume --config CONFIG`, если протокол поддерживает resume.
Для after-target-BC PPO `--max-updates N` ставит паузу после достижения общего
счётчика вызовов PPO, включая вызовы без принятых шагов Adam. В режиме
`diagnostic_training_only` предел относится к числу собранных роллаутов.
Это накопленный предел от начала опыта, а не число дополнительных обновлений
при `resume`. Пауза не прерывает незавершённый rollout.

Продлить активный бюджет:

```powershell
python tools/ctl_rl.py extend-budget --run RUN --additional-seconds 3600 --reason "Extra active hour" --request-id extra-hour-1
python tools/remote_rl.py extend-budget --deployment DEPLOYMENT --additional-seconds 3600 --reason "Extra active hour" --request-id extra-hour-1
```

Поддерживаются after-target-BC PPO и target-scale BC, включая more-data/C2.
`--request-id` позволяет безопасно повторить запрос после обрыва связи.
Status/progress различают записанную и применённую ревизии бюджета.
Прибавка действует на ближайшей безопасной проверке; завершённый запуск
не возобновляется. Лимиты решений и эпох остаются из CONFIG.

## CPU/GPU-инференс оценок

```powershell
python tools/run_ppo.py run --config CONFIG --evaluation-device cuda
python tools/run_cp_imitation.py evaluate --config CONFIG --evaluation-device cpu
```

| Флаг | Значение |
|---|---|
| `--evaluation-device auto` | CUDA при наличии, иначе CPU |
| `--evaluation-device cpu` / `cuda` | Явный выбор; CUDA без устройства выдаёт ошибку |
| `--evaluation-workers` | Число параллельных матчей симулятора/CP |
| `--evaluation-max-batch` | Максимум запросов в inference batch |
| `--evaluation-wait-seconds` | Предельное ожидание готовых запросов |

Эти флаги доступны для target-scale BC/PPO и after-target-BC PPO, а также
передаются через `remote_rl.py launch`. Если CONFIG закрепляет runtime,
используйте указанные в нём значения. Выбор сохраняется в `evaluation-runtime.json`.
Для оценки в смешанном PPO число воркеров по умолчанию определяется доступными CPU
с учётом affinity и квоты Linux. Один логический CPU оставляется координатору,
число воркеров ограничено диапазоном 1–24. Явный `--evaluation-workers`
позволяет выбрать другое число.
Одновременно batch ограничен числом workers. Оценки используют FP32 без AMP/TF32.
На Windows CUDA-командам нужен активированный MSVC environment (`vcvars64.bat`).
После ошибки повторите оценку с тем же runtime: завершённые матчи сохраняются.

## Производительность и GPU

```powershell
python tools/ctl_rl.py performance --run RUN --last 10 --json
python tools/ctl_rl.py overhead --run RUN --out OUT --reference-start START_UPDATE --reference-stop STOP_UPDATE --through-update UPDATE --deployment DEPLOYMENT
```

`performance` читает законченные updates; без `--last` — весь RUN.
Для записи результата перенаправьте вывод `performance --json` в файл.
`overhead` сохраняет разбор затрат
в OUT; reference range задаёт окно сравнения скорости.

| Показатель | Как читать |
|---|---|
| `collection` | Время сбора |
| `ppo_recorded` | Записанное PPO-время, включая подготовку backend/precheck |
| `ppo_operation` | Полное время вызова PPO update |
| `ppo_operation_without_compilation` | То же без записанных Dynamo callbacks |
| `dynamo_callbacks` | Время tracing/backend callbacks |
| GPU Core Load | Активность GPU по NVML; оценивать вместе с мощностью и trace |
| Memory Controller Load | Активность контроллера памяти, не заполнение VRAM |
| Power / % TDP | Мощность GPU; помогает заметить сериализованную работу |
| Coverage | Доля интервала, покрытая замерами; пропуски не равны нулевой загрузке |

Окна GPU Core Load взвешивают выборки по времени. При наличии `phases.jsonl`
учитываются точные границы фаз. Окна прерываются при смене фазы, rollout или
сессии и при пропусках телеметрии.

Сравнивайте одинаковые фазы после прогрева. Среднее за весь запуск смешивает
сбор, обучение и оценки. Вложенные KL/backward/cache timers не складывайте
с полным временем PPO. `overhead` показывает также неатрибутированный остаток.

OOM-тренд смотрите в `telemetry/cuda-memory.jsonl` на одинаковых границах updates:

- Растёт allocated — увеличивается объём живых тензоров.
- Растёт reserved при стабильном allocated — увеличивается удержание памяти,
  это само по себе не доказывает утечку.
- Падает driver-free при стабильном allocated — проверьте private pools и другие
  потребители GPU; стабильный allocated не исключает расход CUDA Graphs.

При OOM сохраняется `telemetry/cuda-oom-SESSION-TIME.json.gz`.
Для планового перезапуска запросите паузу до исчерпания VRAM, выгрузите RUN
и выполните resume. Процесс после resume повторяет прогрев/компиляцию.

## Replay, полный цикл и диагностика

```powershell
python tools/bench_rl.py replay --run RUN --warmup 1 --repeats 3 --out OUT
python tools/bench_rl.py ppo-update --config CONFIG --checkpoint CHECKPOINT --rollout ROLLOUT --minibatch-tokens 128 --out BASE
python tools/bench_rl.py ppo-update --config CONFIG --checkpoint CHECKPOINT --rollout ROLLOUT --minibatch-tokens 128 --baseline-result BASE/benchmark.json --out OUT
python tools/bench_rl.py selfplay-profile --config CONFIG --checkpoint PARENT --rollout ROLLOUT --episode-limit 150 --out OUT
python tools/bench_rl.py full-cycle --config CONFIG --checkpoint CHECKPOINT --rollout ROLLOUT --out OUT --repeats 3 --device cuda
python tools/bench_rl.py bc --config CONFIG --checkpoint CHECKPOINT --run CORPUS_RUN --scratch-dir .tmp/bc-bench --warmup 3 --steps 5 --trace-steps 3 --verify-parity --parity-steps 3 --out OUT
python tools/bench_rl.py evaluation --run RUN --checkpoint CHECKPOINT --out OUT --cases 2 --workers 4 --warmup 3 --steps 5 --trace-steps 3
python tools/diagnose_cp_replay.py --rollout ROLLOUT --episode EPISODE --trace-from COMMAND --out OUT
```

| Режим | Что измеряет |
|---|---|
| `replay` | Время повторного прогона сохранённого rollout с фиксированными весами и сверкой метрик между повторами |
| `ppo-update` | Отбрасываемая эпоха PPO или все эпохи из CONFIG на сохранённом rollout с проверкой паритета и замером времени |
| `ppo-r1-replay --run PILOT --out OUT` | Два повтора первого обновления тёплого пилота M6 на CUDA. После сверки с архивным KL повторяет обновление с половинным LR трёх групп, влияющих на политику. Сохраняет порядок минибатчей, пошаговый KL и число завершённых эпох. |
| `selfplay-profile` | Смешанный сбор фиксированных боёв и отбрасываемый PPO с двумя частотами полного KL, NVML и три короткие трассы Kineto |
| `full-cycle` | Сбор и отбрасываемый PPO update; нужен PPO checkpoint с Adam |
| `bc` | Прогретые учебные шаги; `--verify-parity` добавляет сверку с baseline |
| `evaluation` | Матчи и inference выбранного checkpoint на сохранённых случаях |
| `diagnose_cp_replay.py` | Повтор решений CP; `--trace-from` требует trace-enabled native library |

`--warmup` исключается из замера, `--steps` ограничивает число учебных шагов,
`--trace-steps` сохраняет короткую Kineto-трассу и сводку ядер. Для replay
`--episode-limit N` выбирает первые N эпизодов, а `--repeats` задаёт число
замеров. Результаты записываются в OUT.

`performance.ppo_spatial_training_graphs` включает CUDA Graphs для прямого
и обратного spatial-прохода в batched PPO с BF16 и фиксированными блоками.
На стенде переменная `CIV5RL_PPO_SPATIAL_GRAPHS` переопределяет настройку
значением `0` или `1`. Потребление памяти зависит от числа блоков в микробатче.
Проверяйте пик VRAM и паритет полного обновления на целевой карте.

`ppo-update` запускайте до и после правки на той же машине с checkpoint,
содержащим Adam, и rollout, проходящим behavior precheck. Для короткого
эталона используйте небольшой сохранённый rollout или `--episode-limit N`.
Удерживайте одинаковыми входы, настройки батча и seed. Пример выше
воспроизводит размер minibatch короткого аудита на 1 107 решениях.

Для сравнения режимов контроля KL на полном PPO используйте `--configured-epochs`
и отдельные CONFIG. `--audit-kl-prefixes` после замеров выполняет диагностический
проход с точной проверкой каждого спекулятивного минибатча и сверкой итоговых
весов, Adam, RNG и приёмки. Для сравнения размеров групп используйте один
режим KL и настройте `performance.kl_sequences_per_batch` и
`performance.kl_sort_sequences_by_length` в CONFIG. Для отчётов о скорости
записывайте только прогретые повторы на одной машине.

`benchmark.json` хранит по шагам отпечатки logits, градиентов до clipping
и Adam, численные метрики loss и KL, включая `k3` в режиме epoch-or-spike,
и решения о принятии. При расхождении команда перечисляет поля и возвращает
код 1. `--check-rollback` добавляет принудительное отклонение первого шага
и сверку восстановленного состояния. Включайте флаг в обеих ветвях при
проверке изменений, которые затрагивают rollback.

Для A/B резидентного PPO replay используйте `--no-resident-replay-indices`
на исходном замере, затем тот же CONFIG и rollout с `--baseline-result`.

Время берётся из отдельных прогретых повторов полного update. Прогоны с
новой компиляцией исключаются из медианы. Старый эталон годится для
первичного отбора. Если разница сравнима с разбросом, переснимите обе ветви
в одной сессии. Для решений о throughput полного цикла используйте штатный
объём работы и профиль затронутой фазы.

PPO на CUDA с BF16 по умолчанию переиспользует spatial CUDA Graph для
no-grad блока 32 × 256 в режиме `default`. Для замера обычного compiled
forward в этом профиле задайте `performance.ppo_spatial_cuda_graph=false`
в копии CONFIG.

## Профилирование collection и подбор runtime

```powershell
python tools/profile_rl_runtime.py cpu --rollout ROLLOUT --episodes 8 --repeat 3 --python-profile --out OUT
python tools/profile_rl_runtime.py collection --config CONFIG --checkpoint CHECKPOINT --rollout ROLLOUT --episodes 32 --envs 32 --workers 8 --reply-size 2 --repeat 3 --out OUT
python tools/tune_rl_collection.py --config CONFIG --checkpoint CHECKPOINT --rollout ROLLOUT --budget-seconds 600 --out OUT
```

Вход — CONFIG, CHECKPOINT и сохранённые случаи ROLLOUT. На машине замера
смотрите время по вариантам и выбор в `OUT/summary.json`. Подтверждённый
`OUT/recommended-runtime.json` можно передать в `run_ppo.py run --runtime-config`.
В профилировании смешанного сбора с ненулевой долей архива используются два
архивных идентификатора с весами CHECKPOINT, чтобы измерять смешанные волны.
`--no-record-hidden` измеряет сбор без выгрузки скрытых состояний, как в
обучении after-target-BC PPO. Трасса по умолчанию включает их для диагностики.
Для self-play тюнер фиксирует те же среды, воркеры и размер ответа, что и
автоматический runtime. Он сравнивает 1, 2 и 3 процесса инференса в пределах
числа воркеров. Каждый вариант проходит один прогрев и один измеряемый сбор
на тех же случаях (по умолчанию до 160, минимум 80). Рекомендация требует
совпадения команд и исходов во всех вариантах. В пределах 3% от лучшего
времени выбирается меньшее число процессов. При незавершённом сравнении
процессов `summary.json` содержит `preliminary: true`; рекомендация не выдаётся.
`--tune-workers` включает сравнение `M` и `2M` воркеров с подтверждением
повтором и порогом ускорения 10%. Для него нужны минимум `2M` случаев,
где `M` — целая часть CPU-квоты, минимум один. Произвольные конфигурации
задаются через `--candidates`.
`--budget-seconds` включает подготовку и прогрев. `preliminary` означает,
что подтверждение рекомендации не завершено.

Сравнивайте `collection_seconds` и decisions/s на одинаковой работе.
Сумма ожиданий workers может превышать wall time. Для native timings соберите
`tools/build_combat_ai.py --profile --dll-only` и задайте profiler флаг
`--native-library`; итоговую скорость измеряйте обычной библиотекой.

## Сравнительное обучение по доигрываниям

`run_comparison.py PHASE --config CONFIG` выбирает протокол по `kind` и
режим обучения по `training.mode`. У `precheck` отдельный `--out OUT` обязателен.
Он проверяет небольшой пример корректности. Выход рабочих фаз берётся из CONFIG
или `--out`. Для rollout, whole-turn collection, action-value, контактных
сравнений, температурной диагностики и оценки ценности позиции фаза
`report --config CONFIG [--out OUT]` читает уже записанные результаты и
обновляет только `report.md`. Она не требует опций обучения или сбора.
Условия сравнения описаны в [архитектуре](rl-architecture.md#сравнительные-протоколы).

| Протокол или режим | Допустимые фазы | Входы, ключевые поля и результаты |
|---|---|---|
| `rl01.rollout_comparison`, `epoch_kl` по умолчанию | `precheck`, `prepare`, `collect`, `train`, `evaluate`, `resume` | `training.max_epochs` (2), `pairs_per_step` (32), `initial_lr` (0,00001), `kl_limit` (0,015) на границе эпохи. `training_seconds` ограничивает обучение, `workers` задаёт сбор и оценку |
| `full_corpus_step_kl` | `precheck`, `prepare`, `train`, `evaluate`, `resume`. `collect` только без `collection_input` | Полный KL шага. `attempts.jsonl`, `steps.jsonl`, `training.json`. `paired_development_only` оценивает обе политики на Development. `collection_input` проверяет хеши готового корпуса и исключает повторный сбор |
| `frozen_heads_step_kl` | Те же фазы | Замороженный корпус признаков. `learning.jsonl` хранит метрики `alternative` и `parent_confirmation` в нуле и после каждого принятого шага. `training.max_accepted_steps` и `training.max_retries` входят в прогноз времени |
| `fit_continuation` | Рабочая последовательность `precheck`, `resume` | Отдельный output, сохранённые Adam, RNG и бюджет. Допустимо изменить `training_seconds` и лимит принятых шагов. `fit-lineage.json`, `reused-parent.json`. При несовпадении ключа кэша оценки команда останавливается |
| `rl01.rollout_comparison_collection` | `prepare`, `collect`, `resume` | `collection.json`, `collection-runtime.json`, `dataset.json`, `training.json`, `result.json`, `report.md`. Опции: `--runtime-config`, `--workers`, `--source-share`, `--buffer-limit`, `--pack-mib-per-second`, `--prefix-states` |
| `rl01.action_value` | `precheck`, `prepare`, `train`, `evaluate`, `resume` | Только сохранённые развилки. `protocol.world_counts` покрывает все миры, `seed` задаёт порядок. `split.json`, `training.json`, `selected.json`, `result.json`, `report.md`. `confirmation-predictions.pt` содержит `logits`, `probs`, `delta_prob` и фактический выбор. Resume с сохранённой границы эпохи |
| `rl01.turn_comparison_collection` | `precheck`, `prepare`, `collect`, `resume` | `--workers`, `positions.json`, `selection.json`, `turn-history.json`, `result.json`. Конфиг с `confirmation` добавляет `analysis-plan.json`, `continuations-summary.json`, `position-results.json` для парных результатов на новых seeds |
| `rl01.turn_comparison_fit` | `precheck`, `prepare`, `train`, `resume` только для fit, `evaluate` для Development | Готовые доигрывания и `dataset.json`. `--history-microbatch`, `--compile` / `--no-compile`, `training.positions_per_step`, `training.max_epochs`. `training.json`, `attempts.jsonl`, `steps.jsonl`, `overshoot_seconds`. Additional выключен. При совпадении с родителем `result.json` содержит `skipped_identical_policy` |

```powershell
python tools/run_comparison.py precheck --config CONFIG --out PRECHECK_OUT
python tools/run_comparison.py collect --config CONFIG --runtime-config RECOMMENDED --workers W
python tools/run_comparison.py resume --config CONFIG
```

Вторая команда относится к отдельному сравнительному сбору. Обучение на
`collection_input` выполняйте через `train` и `evaluate` либо `resume`.
Для замера whole-turn fit на штатном размере шага добавьте `--history-microbatch 2`
и `--trace-steps 1` к команде `bench_rl.py comparison`. Этот режим пишет
`benchmark.json` с подготовкой, прогревом, шагом, полным KL и сохранением.

Для диагностики одного хода M4 против CPv2 используйте
`configs/rl-m4-contact-turn-diagnostic.json` с `run_comparison.py`. Фаза
`precheck --out OUT` разыгрывает две тренировочные позиции, `collect` — 256.
`resume` использует уже завершённые позиции. Выбор вариантов по независимым
группам бросков и контрольный ход CPv2 описаны в `analysis-plan.json`.
Сводка по сторонам, размерам армий и раскрытию тумана находится в `report.md`.
Фаза `evaluate` записывает парные результаты и агрегаты по сохранённым исходам и публичным
оценкам критиков из `public-route-values/`. Для сравнения критиков все четыре
первые команды должны иметь вычислимый по публичной информации результат
без открытия клеток. В остальных позициях оба сохраняют штатный ход M4.

Профиль `configs/rl-m4-contact-single-action.json` переигрывает те же
позиции и броски с заменой одной команды. `precheck --out OUT` проверяет
две позиции с разных сторон. `collect` запускает все 256 позиций, `resume`
продолжает с первой незавершённой, `evaluate` записывает результаты по полным
сохранённым парам. Сводка в `report.md` показывает прежнюю связку, замену
одной команды и оба условия допуска. Исходный стенд задаётся полем
`source_diagnostic`.

Профиль `configs/rl-m4-temperature-turn-diagnostic.json` сравнивает один
случайный ход M4 при трёх температурах с argmax на сохранённых контактных
позициях, затем повторяет те же 128 Development-боёв с сэмплированием всей
партии. Используйте `run_comparison.py precheck --out OUT`, `collect` или
`resume`. `evaluate` пересчитывает `result.json` из сохранённых исходов. На Vast
`remote_rl.py launch --mode run` запускает обе серии, счётчики доступны в
`collection.json` и в логе. На отладочном профиле для этой диагностики
используйте `--sort-by single-thread`.

Для нового опыта сравнения команд M4 используйте
`configs/rl-m4-contact-ranker.json` с `run_comparison.py`. Фаза `precheck`
требует отдельный `--out`. Фазы `prepare`, `collect`, `train`, `evaluate`
выполняют отдельные этапы. `resume` проходит их от сохранённой границы до
отчёта. На Vast `remote_rl.py launch --mode run` запускает полный цикл.
Ход сбора записывается в `collection.json`, метрики NVML в `telemetry/`,
отбор и окончательный допуск в `selected.json` и `confirmation.json`.

### Измерение CPU/GPU сравнительного цикла

```powershell
python tools/bench_rl.py comparison --run RUN --config CONFIG --out OUT --warmup 1 --steps 3
python tools/bench_rl.py comparison-collection --run RUN --config CONFIG --out OUT --worker-counts 6,8,12,16 --forks 64 --seconds 300
```

Для предстартового замера полного корпуса используйте его CONFIG и
`--warmup 1 --steps 1`. Сводка содержит время полного шага и полного KL,
подготовку, сохранение и прогноз относительно тренировочного бюджета.
Измеряемые обновления отбрасываются. Этот замер выполняется отдельно от `precheck`.

Вход — сохранённые training-истории (или завершённый сбор для
`comparison-collection`); OUT должен быть пустым и вне RUN. Выход —
`summary.json`, телеметрия CPU/NVML и Kineto-трассы (или `recommended-runtime.json`
и прогноз развилок за бюджет для `comparison-collection`).
Для замера сравнительного цикла `--cases N` ограничивает число исходных
матчей, а `--workers W`, `--max-batch N` и `--wait-seconds S` задают runtime
параллельных матчей и inference.
В сводке `steady_resources` показывает загрузку в рабочем окне,
`drain_resources` — при доигрывании хвоста, `resources` — за обе части.
Сравнивайте cont/s с загрузкой именно рабочего окна.
`--warmup-measured-work` выполняет полный проход измеряемых развилок вне замера,
затем повторяет ту же работу с прогретым пулом и inference.
Для сравнения GPU-сервисов задайте `--inference-services N`:
`0` использует поток в основном процессе, `1` и более — отдельные процессы.
`--worker-counts` задаёт общее число CPU-воркеров, а не число на сервис.
Каждый сервис загружает модели; следите за суммарным расходом VRAM.
Флаг `--prefix-states` у `comparison-collection` проверяет восстановление
памяти ветвей без повторных запросов префикса. Сводка показывает число
`prefix_observations_skipped` и `prefix_source_prefills`; полученный runtime
сохраняет выбранный режим. При сборе его можно задать через runtime-файл или
`run_comparison.py collect --prefix-states` (`--no-prefix-states` отключает).

## Локальная проверка голов M6

Для поклеточного сравнения F0/F2/F4 используйте `precheck` с
`configs/rl-m6-cell-memory-capacity-pilot.json`, затем `train` и `evaluate` с
`configs/rl-m6-cell-memory-capacity.json` в `tools/run_comparison.py`.
`validation-checks.json` содержит сверку живых целей и двух публичных ориентиров.
После выбора 18 наборов весов на validation фаза `evaluate` фиксирует выбор для теста.
При возобновлении завершённые группы тестовых позиций читаются из сохранённых прогнозов.
`report.md` показывает абсолютные метрики, парные интервалы и значения по каждому seed.

Для проверки переноса публичной истории запускайте
`python tools/run_comparison.py precheck --config configs/rl-m6-memory-capacity-pilot.json`.
Пилот измеряет шесть плеч на префиксах исходных боёв и сохраняет прогноз
времени в `pilot.json`. Для полного опыта используйте `train` и затем
`evaluate` с `configs/rl-m6-memory-capacity.json`. Обе команды используют
исходный архив M6 и зафиксированные ориентиры предыдущей проверки. Выбор
весов и разброс трёх seed находятся в `selected.json`, парные контрасты
по мирам — в `report.md`. При превышении допуска по разбросу на повторной
сетке отчёт содержит результаты валидации, а тестовые миры остаются закрытыми.
Удалённый режим `run` выбирает фазы по конфигу.

Для проверки знания скрытых позиций на сохранённых границах M6 используйте
`python tools/run_comparison.py resume --config configs/rl-m6-hidden-enemy-probe.json`.
Локальная GPU извлекает публичные представления. Линейные зонды подбираются в FP64
на train и validation. До открытия тестовых миров фиксируются параметры в
`weights.npz` и `selected.json`. Прогноз времени полной сетки находится в
`pilot.json`, парные оценки по мирам и выводы для первого контакта и стёртых следов —
в `result.json` и `report.md`.

Для оценки ценности позиции по независимым доигрываниям используйте
`tools/run_comparison.py` с `--config configs/rl-m6-position-value.json`.
Фаза `prepare` фиксирует миры и квоты. `precheck --out OUT` проверяет воспроизведение
обеих армий с исходными и повторными seed. `resume` выполняет пилот на всех срезах,
проверяет прогноз времени и при допуске выполняет серию. Для раздельного исполнения
используйте `collect` (train и validation), `train` (фиксация моделей), `evaluate`
(test и условный резерв). Штатный удалённый запуск использует режим `run`.
В `positions.sqlite` сохраняются границы, публичные признаки, причины пропусков,
seed и исходы завершённых ветвей. `pilot.json` содержит прогноз на серию,
`selected.json` фиксирует выбор по validation, `report.md` и `result.json` содержат итог.

Для проверки критика на новых боях используйте `configs/rl-m6-critic-probe.json`
и `tools/run_comparison.py`. Фаза `precheck --out OUT --config CONFIG` проверяет
четыре боя на тренировочных мирах, численный паритет и время шагов Adam.
Фаза `train --config CONFIG` собирает train и validation, кеширует публичные признаки
и фиксирует выбор головы, LR и эпохи в `selected.json`. Отдельная команда
`evaluate --config CONFIG` открывает тестовые миры и сохраняет парные сравнения.
Повторная команда использует опубликованный результат. На отладочном профиле Vast
штатный `remote_rl.py launch --mode run` выполняет обе фазы последовательно.
В каталоге запуска доступны корпус, кривые шести обучений, замеры GPU и отчёт.

Из корня репозитория выполните `python -m civ5rl.experiments.architecture_probes.action_heads collect`
(по умолчанию шесть CPU-воркеров), затем фазы `actor` и `critic` той же команды.
Первая фаза сохраняет публичные решения CPv2.06 по завершённым боям.
Для критика нужен первый роллаут продолжения M6 и его начальный чекпойнт.
`python -m civ5rl.experiments.benchmarks.unit_heads` измеряет полный обратный
проход PPO на фиксированных последовательностях и записывает трассы Kineto.
Повторите с `--collection-only` для замера сбора восьми боёв с вычислением
критика и с `--interleaved` для чередующегося замера шага PPO. Результаты всех фаз лежат в `artifacts/rl/m6-unit-head-probes/`.

Для `configs/rl-m6-learned-scouting.json` обычный `remote_rl.py launch --mode run` проверяет корпус и подстановку полей, измеряет бюджет, обучает обе модели и играет парные серии Development. Кривые каждой копии сохраняются после каждой эпохи. В `budget.json` указаны отдельные прогнозы для обучения, боёв и чтения реплеев. Если прогноз превышает настроенный лимит, запуск сохраняет статус `paused` до начала научных обучений. Итоговые файлы `paired.json` и `reconstruction-*.json` содержат боевые контрасты и результаты на общих и собственных траекториях.
