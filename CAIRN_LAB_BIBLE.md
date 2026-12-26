# CAIRN LAB BIBLE — Единая живая память, архитектура и журнал лаборатории

> **Статус:** Живой рабочий документ (Single Source of Truth).  
> **Правило для агента:** Перечитывать этот файл после любого `/compact` или старта новой сессии и обновлять после каждого завершённого эксперимента, релиза или архитектурного решения.  
> **Обновлено:** 2026-12-26  
> **Ссылки:** Сайт [cairnlab.cv](https://cairnlab.cv) · GitHub [Cairn-Artificial-intelligence](https://github.com/Cairn-Artificial-intelligence) · Hugging Face [CairnLab](https://huggingface.co/CairnLab)

---

## 1. Летопись и план: Что УЖЕ сделано → Что в работе → Что делаем дальше

### 1.1 Уже сделано и верифицировано (с фактами и коммитами)
- **Инфраструктура и бренд Cairn AI:**
  - Организация GitHub [`Cairn-Artificial-intelligence`](https://github.com/Cairn-Artificial-intelligence) с 4 публичными репозиториями: `.github`, `cairn-arch`, `cairn-posttrain`, `cairn-motif-rust`.
  - Организация Hugging Face [`CairnLab`](https://huggingface.co/CairnLab): Organization Card Space (`CairnLab/README`), датасет трейсов (`CairnLab/cairn-verifiable-eval-traces`), интерактивный Space (`CairnLab/entropy-explorer`).
  - Бренд-ассеты линейки **Motif / Chord / Cadenza** (`profile/assets/`), машиночитаемый индекс [`site_data/lab_index.json`](site_data/lab_index.json) для сайта `cairnlab.cv`, официальный [`ROADMAP.md`](ROADMAP.md).
- **Автономный Multi-Cloud Compute (0 ручной копипасты ноутбуков):**
  - **Kaggle CLI `2.2.5`** (аккаунт `matthewaiml`, `30h/нед` GPU `2×T4` 29.1 GB VRAM + `20h/нед` TPU): работает нативно на Windows через `kaggle_run.py` и `cloud_run.py` (`--accelerator NvidiaTeslaT4`, авто-ретраи TLS/EOF).
  - **Google Colab CLI `0.8.1` + официальный `colab-mcp 1.0.1`** через **WSL2 Ubuntu** (аккаунт `jamexmaxwellmail@gmail.com`): подключён к Antigravity ([mcp_config.json](file:///C:/Users/abdul/.gemini/config/mcp_config.json)), пофикшен headless keyring (`keyrings.alt`), реализован detached-режим в `cloud_run.py`, устойчивый к обрывам домашнего TLS.
  - **Modal (`L4/A10G` нативный `bf16`, \$30/мес):** заявка отправлена, ждём апрув.
  - **Локальная машина:** Windows 10 Home, `RTX 3050m (4 GB VRAM)`, `rustc 1.98.0 + cargo 1.98.0 + clippy 0.1.98` — целевой эталон для проверки локальной юзабельности моделей.
- **Трек A — `cairn-arch` (`CAIRN-TR-2026-01`, Pure JAX/Optax, Colab `TPU v5e-1`, 8/8 pytest):**
  - Завершена равная по FLOPs лестница `50M → 150M` на `FineWeb-Edu` (`0` спайков): доказано, что **`50M MuonH + 4-stream mHC + Engram` (`1.5691 BPB`, 25.1M активных)** обгоняет ванильную **`150M AdamW` (`1.8916 BPB`, 113.3M активных)** при **4.5× меньше активных параметров**.
  - Выявлен точный системный ботлнек: неслитый XLA 4-stream `mHC` даёт `3.9×` замедление (нужно fused Pallas/Triton ядро для фазы `Cadenza`).
- **Трек B — `cairn-posttrain` (`CAIRN-TR-2026-02`, PyTorch + DuckDB, Kaggle `2×T4`, 25/25 pytest):**
  - Построен 18-задачный античит-харнес (`AST + fuzzing + stress`) и zero-extra-forward профилировщик энтропии токенов.
  - Завершён 3-архитектурный базовый шоудаун (`Gemma 4 E2B-it` 83.3%, `Qwen3.5-2B` 55.6%, `LFM3-1.7B` 44.4% non-thinking / 33.3% thinking@2048), доказан **обрыв передумывания (`Overthinking Cliff` @ 1024 tok)** и **монотонный закон Энтропия ↔ Точность**.
  - **Завершён полный 4.2-часовой 3-Arm Equal-Budget RLVR прогон (`matthewaiml/cairn-motif-code-2b-rlvr`):** `Vanilla GRPO` vs `Dr.GRPO+DAPO+80/20` vs `SAPO+Tree-GRPO` на `Qwen/Qwen3.5-2B` + held-out eval (`seed=2027`) + графики `rlvr_ablation.png` и `entropy_diagnostics.png`.
- **Трек C (Приоритет #1 сейчас) — `cairn-motif-rust` (`CAIRN-TR-2026-03`, 7/7 реальных `rustc+clippy` pytest):**
  - Создан сверхбыстрый (`~0.16s/сэмпл`) детерминированный компиляторный верификатор `clippy-driver --edition=2021 --error-format=json` с разбором кодов borrow-checker (`E0382`, `E0502`, `E0597`, `E0499`), типов/трейтов (`E0277`, `E0308`), статическим баном `unsafe`/читерства и плотной наградой `[0..1]`.
  - Собрана и верифицирована на `0` предупреждений Clippy коллекция из **21 системной Rust-задачи** + подключены официальные **`nuprl/MultiPL-E` (`humaneval-rs`, 156 задач)** и стриминг Apache-2.0 датасета **`Fortytwo-Network/Strandset-Rust-v1` (191,008 примеров)**.
  - Завершён 3-модельный базовый шоудаун на 51 задаче (`Qwen3.5-2B`, `Qwen2.5-Coder-3B-Instruct`, `Qwen3.5-4B` в чистом FP16).

### 1.2 В работе прямо сейчас (Ближайший спринт — `Motif-Rust`)
1. **Завершить базовую карту лидеров конца 2026 на нашем Rust-харнесе:** прогнать на тех же 51 задачах **`openbmb/MiniCPM5-2B`** (Apache 2.0, `2.52B`, стандартный `LlamaForCausalLM`, `42L`, `2 KV-головы`!) и **`Nanbeige/Nanbeige4-3B-Base` / `Nanbeige4.3-3B`** (Apache 2.0) — чтобы точно знать планку абсолютных мировых лидеров `≤5B` на Rust.
2. **Обучить `CairnLab/motif-rust-3b` (или `2b/4b` по итогу шоудауна)** по 2-стадийному рецепту:
   - **Stage A (Широкий Curriculum SFT):** `Fortytwo-Network/Strandset-Rust-v1` (только высокосигнальные категории: `code_generation`, `bug_detection`, `code_review`, `code_refactoring`, `code_optimization`) + синтетические пары «ошибка `rustc` → чистый фикс». Выбор чекпоинта строго по **Pass@K** (урок `VibeThinker-3B`), не по `val_loss`.
   - **Stage B (2-фазный Compiler-in-the-Loop RLVR без утечек):** строго на `MultiPL-E [30..155]` (126 задач) + системных тренировочных задачах, оставляя `MultiPL-E [0..29]` и held-out системный сет нетронутыми. Фаза 1: чистая точность + `rustc/clippy` + `MGPO` (`p(q) ≈ 0.5`) + `Dr.GRPO/DAPO + 80/20`. Фаза 2: `Long2Short` (штраф длины **только на верных решениях**).
   - **Stage C (Упаковка под домашние ПК):** merge LoRA → **`GGUF Q4_K_M` и `Q6_K`** (никогда не ниже 4 бит!), `Ollama Modelfile`, финальный честный прогон на **всех 156 задачах `MultiPL-E humaneval-rs` + `RustEvo2` + замере `tok/s` и VRAM на реальной `RTX 3050m 4 GB`** → релиз на `huggingface.co/CairnLab`.

### 1.3 Дальнейший маршрут (`Motif → Chord → Cadenza`)
- **Phase 1.3 — `Motif-UI-2B/4B` (`cairn-motif-ui`, `TR-2026-04`):** мультимодальная база (`Gemma 4 E2B/E4B` или `Qwen3.5-4B`) + верификатор `tsc` + `vite build` + headless Playwright (0 ошибок консоли, 0 overflow, контраст WCAG, анти-слоп).
- **Phase 2 — `Chord-4B` (`TR-2026-05`):** слияние параллельных доменных RL-экспертов (`Motif-Code` + `Motif-Rust` + `Motif-UI` + `Abstention RL`) в единую универсальную домашнюю модель через **Reward-Weighted Multi-Teacher On-Policy Distillation (MOPD)** с **единым токенизатором** — переносит `>95%` навыков без катастрофического забывания.
- **Phase 3 — `Cadenza` (`TR-2026-06`):** подача на **Google TRC (TPU Research Cloud)** и GPU-гранты с портфолио из `TR-2026-01..05` и живых скачиваемых моделей на `CairnLab` → написание fused **Pallas/Triton-ядра для `mHC`** → претрейн собственной гибридной архитектуры (`3:1 Gated DeltaNet + Partial-RoPE GQA + 4-stream mHC + host-RAM Engram + tied embeddings`) с нуля.
- **Отложенный продуктовый трек (строго ПОСЛЕ релиза `Motif-Rust`!) — `Cairn Slate` (один продукт, без раздувания на 5 брендов):** тонкий нативный Rust-клиент поверх готового `llama.cpp` (`llama-cpp-2`, зафиксированная версия + `Cargo.lock`) с живым графиком энтропии токенов и единым форматом `cairn.trace.v1`; на ноутбуках с гибридной графикой (Optimus) UI по возможности вешаем на iGPU, чтобы CUDA-инференс получал всю dGPU VRAM. **Принципиально НЕ переписываем** с нуля универсальные `Q4_K/Q6_K` GEMV и GGUF-лоадер — собственное inference R&D фокусируем на **compiler-aware decoding**, **entropy-aware compute allocation**, **DFlash 2 / prompt-lookup speculation** и уникальных слоях **`Cadenza`** (`mHC`, `Host-RAM Engram`, с опорой на архитектурные идеи **`Strata`** для MoE/DeltaNet LRU-кэширования экспертов).

---

## 2. Архитектурные решения: что ИСПОЛЬЗУЕМ, что ОТВЕРГАЕМ и ПОЧЕМУ

Основано на наших собственных эмпирических абляциях (`TR-2026-01..03`) и полном разборе ландшафта моделей `≤5B` конца 2026 года (`Nanbeige4.3-3B`, `MiniCPM5-2B`, `VibeThinker-3B`, `K2-Horizon-3.7B`, `LFM3-1.7B`, `Qwen3.5-4B`, `Gemma 4 E2B/E4B`, `Granite 4.2 3B`).

### Что сознательно БЕРЁМ
1. **Для домашнего инференса (`Motif` / `Chord`, `≤4.5B` общих параметров):**
   - **Реальный бюджет `RTX 3050m 4 GB` на Windows:** после Windows DWM, CUDA-контекста и временных буферов реальный безопасный потолок под **веса + KV-кэш** составляет **`~2.8–3.0 GiB`** (а не 4.0 GB). Отсюда целевые профили деплоя:
     - **`2B` (`Motif-2B`):** по умолчанию **`Q6_K`** (`~1.6–2.0 GB`) + KV `Q8_0` (`8K`) — влезает целиком в 4 GB без потерь на 4-битку;
     - **`3B` (`Motif-3B`, `2 KV-головы`):** **эмпирически подтверждено на реальной `RTX 3050m 4 GB` (`llama.cpp b13559 CUDA 13.5`)** — **`Q6_K` (`2.36 GiB`)** + KV `Q8_0` (`8K`, `153 MiB` — замер `+76 MiB` за `4K→8K`!) + `Flash Attention (-fa on)` + `-np 1` занимает **`3477 MiB`** Peak Dedicated (`+2683 MiB` от idle Windows), **`0.0 MiB` Windows Shared Δ (`true_full_gpu`)**, даёт **`61.4–76.4 tok/s`** и **полностью убирает деградацию Systems Rust** (`66.7%` Systems Compile@1 vs `42.9%` в `Q4_K_M`)! Поэтому **`Q6_K`** — новый дефолт качества для `3B` даже на `4 GB`, а **`Q4_K_M` (`1.80 GiB`, `2897 MiB` peak, `76.8–96.7 tok/s`)** — ультралёгкий профиль под многозадачность!
     - **`4B` (`Motif-4B` / `Chord-4B`):** **`Q4_K_M`** (`~2.5 GB`) + KV `Q8_0` (`4K`) + chunked prefill (`-b 128 -ub 64`); для мультимодального `Motif-UI-4B` — освобождать рабочую память Vision Encoder сразу после кодирования скриншота до декодирования LLM.
   - **Спекулятивное декодирование — строго через абляцию по классам задач:** первым проверяем **N-gram / prompt-lookup speculation** (без отдельной draft-модели; полезно на рефакторинге/ремонте/тестах, но может замедлять генерацию с нуля при низком acceptance rate — меряем скорость и пиковую память!). В Stage 3 отдельно проверяем **`DFlash 2`** (block-diffusion параллельный драфтер с плагинами для `llama.cpp`, если влезет в 4 GB VRAM).
   - **Pre-Training GGUF Gate:** проверять экспорт в GGUF (`convert_hf_to_gguf.py`) и запуск базовых финалистов в актуальном `llama.cpp` **ДО** дорогого post-training, чтобы не обучать базу без рабочего локального пути.
   - **Две проверенные рабочие базы под post-training:**
     - **Узкий плотный GQA (`2–4 KV-головы`, стандартный `Llama/Qwen2` формат):** например, `MiniCPM5-2B` (`42L, 2 KV-головы = 42 KiB/ток`, `5.25 GiB` на 128K) или `Qwen2.5-Coder-3B` (`36L, 2 KV-головы = 36 KiB/ток`). Даёт мгновенную 100% совместимость с `llama.cpp`, `Ollama`, `MLX`, `PEFT` и `vLLM` без экзотических ядер (урок отката IBM Granite 4.2 и OpenBMB MiniCPM5).
     - **Гибрид `3:1 Gated DeltaNet + Gated Global Attention (Partial RoPE)`** (`Qwen3.5-4B`): `32 KiB/ток` (`4.0 GiB` KV на 128K — в 5.5× меньше `Nanbeige4.3`), при этом сохраняет точное копирование идентификаторов кода и поиск по длинному контексту (в отличие от чистых SSM).
   - **Связанные эмбеддинги (`tie_word_embeddings=true`) и умеренный словарь (`128K–152K`):** экономит `0.5–1.3B` «мёртвых» параметров по сравнению с несвязанными словарями (`Nanbeige4.3` теряет `1.02B`, `K2-Horizon` — `1.28B`).
2. **Для собственной претрейн-архитектуры (`Cadenza` / `cairn-arch`):**
   - **Оптимизатор `MuonH`:** доказано в `TR-2026-01` — `-0.913 nats` на `150M` при накладных расходах всего `2.6%`.
   - **4-поточная остаточная шина `mHC` (Sinkhorn-Knopp на многогранник Биркгофа):** даёт композиционную глубину при **0 байт добавки к KV-кэшу** и `+6.7%` времени обучения при наличии fused Pallas/Triton-ядра.
   - **Условная N-gram память `Engram` (4-bit таблица в обычной CPU RAM с асинхронной предвыборкой):** разгружает ранние слои от зазубривания статики, экономя VRAM GPU на домашнем ПК.
   - **Стабилизаторы квантизации и контекста:** `QK-Norm`, `Partial RoPE` (`p-RoPE`), по-головный сигмоидный гейт и `Sandwich Norm`.
   - **Прорыв конца 2026 — `Elastic Latent Recurrence` + `Last-Loop KV Cache` (`NVIDIA-Nemotron-Labs-Dory2.0-4B`, `arXiv:2610.12582`, релиз 22.12.2026, проверено по `config.json` + карточке HF):**
     - `4.116B` параметров (`14` input + **`24` shared recurrent** × $K \in \{1..4\}$ + `14` output; только `6` full-attention слоёв и `23` линейных `Gated DeltaProduct` с $O(1)$ состоянием + `23` MLP `relu²`).
     - **`Last-Loop KV Cache`:** при любом $K=1..4$ каждый следующий виток перезаписывает KV предыдущего → память KV намертво остаётся **`24 KiB/ток` FP16 (`12 KiB/ток` `Q8_0`, ~`96 MiB` на 8K)** без переобучения! Снимает катастрофу `Nanbeige4.3-3B` (`176 KiB/ток`).
     - **Латентное рассуждение + само-дистилляция:** `−34% / −42% / −44%` выходных токенов на `K=2/3/4`, `Depth Distillation` (`K=4 → K=1`) и встроенный **`loop_draft` self-speculative decoding** (драфт на `K=1`, верификация на `K=4`, до `1.78×` без отдельной модели).
     - **Ограничения прямо сейчас:** только английский язык (`EN-only`), лицензия `OpenMDW-1.1`, `tie_word_embeddings=false` (`0.805B` в матрицах словаря), сырой форк `shan18/llama.cpp@nemotron-academia` (`PR #32766`), и **не проверена `Quantization Retention QR_q` в `Q4_K_M` при $K=4$** (NVIDIA тестировала только `BF16` на H100/B200/B300).
     - **Итог для `Cadenza`:** главный новый кандидат-мультипликатор к чертежу `Cadenza` (`MuonH + 4-stream mHC + Elastic Latent Recurrence + Last-Loop KV + Host-RAM Engram`), плюс динамический выбор глубины $K$ по нашей **энтропии токенов $H_t$** в `Cairn Slate`!

### Что сознательно ОТВЕРГАЕМ (и почему)
1. **Наивный all-attention Looped Transformer без шаринга KV-кэша (`Nanbeige4.3-3B`, `22×2`):** удваивает трафик весов (`13.6 GB/ток` vs `7.3 GB/ток`), раздувает KV-кэш до катастрофических **`176 KiB/ток` (`22 GiB` на 128K)** и роняет домашние машины в OOM уже на `4K` prefill. *(Рекурсия допустима **только** в гибридной схеме уровня `Dory2.0` — редкий full-attention + DeltaNet/GDP + `Last-Loop KV Cache` + `loop_conditioning` + `Depth Distillation`, см. выше.)*
2. **Чистые SSM / чистые линейные модели без глобального внимания:** структурно не умеют точно копировать длинные строки и идентификаторы кода (формальный барьер «Repeat After Me»).
3. **Агрессивный пост-трейнинг `<1,000` «идеальных» примеров (`LIMO`/`s1K`) или `<100` self-distilled пар на `≤5B`:** эмпирически доказано и литературой (`Phi-4-mini`), и **нашей собственной абляцией `Motif-Rust-3B v2`** (`62` self-mined Systems repair-пары при 50% SFT replay): на малом пуле dev взлетает (`+12.5 п.п.`), а широкое обобщение компилятора на слепом тесте проседает (`MultiPL-E` `86.7% → 83.3%`, Systems Compile `57.1% → 47.6%`, BC Err `4.8% → 14.3%`). Малой модели нужны тысячи–десятки тысяч разнообразных примеров!
4. **Узкий domain-only SFT без General/Identity/Anti-Placeholder Replay (урок живого чата с `Motif-Rust-3B v1`):** узкое сжатие ответов под один язык/домен (55–240 токенов Rust) без general multi-turn replay и identity-пакета превращает модель в чате в «ленивую заглушку» (`// Добавьте код здесь`) и оставляет в весах чужую самоидентификацию (`Alibaba Cloud`). Для всех интерактивных моделей (`Motif-UI-4B`, `Chord-4B`) обязательны: **свежая база 2026 (`Qwen3.5-4B` / `Gemma 4 E4B` Apache-2.0)** + **5–10% multi-turn RU/EN replay** + **30–50 чистых Cairn identity пар** + **авто-бан на `// TODO` / placeholder-комментарии**.
4. **Прямой `Vanilla GRPO` или преждевременный штраф длины в Фазе 1 RLVR на малом пуле задач:** доказано нашим собственным прогоном `TR-2026-02` на `Qwen3.5-2B` — `Vanilla GRPO` взорвал энтропию (`0.61`), раздул ответы (`328 tok`) и удвоил reward hacking (`16.7%` gap), а ранний length-shaping на 12 задачах `[easy, medium]` подрезал unseen `hard` (`33.3% → 16.7%`).
5. **`LFM3-1.7B` для быстрого RLVR под `transformers 5.x`:** сломанный `conv`-кэш в `modeling_lfm3.py` заставляет отключать `use_cache=False` (квадратичное замедление `46 мин` / `2.75 ч`), хотя для локального инференса через `llama.cpp` архитектура `LFM3` очень интересна (`12 KiB/ток` KV).
6. **Смешивание визуального RL с текстовой калибровкой отказа на `<4B`:** обваливает честность (пример `LFM3-VL-2B`: не-галлюцинации рухнули с `92.9%` до `7.3%`). Мультимодальные ветки — отдельно (`Motif-UI`).
7. **Квантизация весов ниже 4 бит (`IQ4_XS`, `Q3`) и агрессивный KV-eviction (`H2O`, `SnapKV`, `StreamingLLM`) на кодовых моделях:** для `≤4B` веса ниже 4 бит дают обрыв качества, а выкидывание старых токенов из KV ломает компиляцию Rust (теряются определения типов, сигнатуры и lifetime-аннотации в начале файла). Всегда держим веса в **`Q4_K_M` / `Q6_K`**, а контекст ужимаем через **квантизацию KV (`Q8_0`) + Flash Attention**, а не eviction.
8. **Переписывание `llama.cpp` / CUDA GEMV с нуля до релиза моделей и `Cadenza`:** для малой лаборатории самописный GGUF-загрузчик и ручные ядра `Q4_K` GEMV дают `0` научного преимущества и съедают месяцы. Используем готовый `llama.cpp` (CLI / FFI) для `Motif/Chord`, а свои CUDA/Pallas-ядра пишем **только** для уникальных слоёв `Cadenza` (`mHC`, `Host-RAM Engram`) или доказанных узких мест (например, device-side GPU entropy reduction). Также не строим инференс `Motif 2B–4B` на `Basalt` (Blackwell `sm_120` NVFP4 + MoE), `Colibri` (MoE RAM/NVMe-стриминг) или наивном стриминге весов по PCIe (`2.2 GB / 12 GB/s ≈ 5.5 tok/s` потолок ещё до вычислений); чистый Rust-рантайм **`Strata`** (NVRTC + VRAM LRU-кэш горячих экспертов для MoE/DeltaNet) держим на заметке именно как референс для будущей **`Cadenza-35B-A3B`**, а не для плотных `2B–4B`.

---

## 3. Философия и логика Cairn Artificial Intelligence

1. **Полезный Local AI для обычных людей:** мы не делаем «игрушки для скриншотов». Цель каждой модели `Motif` и `Chord` — реально запускаться на домашнем ноуте (`RTX 3050m 4 GB`, `RTX 3060/4060 8 GB`, `MacBook 8–16 GB`) и **догонять или обгонять в своей задаче модели в 2×–4× крупнее**.
2. **Асимметричное преимущество малой лаборатории:** мы не можем конкурировать в лоб с корпоративным претрейном на `28T` токенов за миллионы долларов. Наше оружие — **вертикальная компиляторная/инженерная специализация** (`rustc`, `clippy`, `Playwright`, `pytest + fuzzing`), **пост-трейнинг нового поколения** (`Curriculum SFT` + `Pass@K Merging` + `MGPO/Dr.GRPO/DAPO/JustRL II` + `RW-MOPD`) и **чистые архитектурные абляции** для получения грантов (`Google TRC`).
3. **Честные внешние бенчмарки + разделение науки и продукта:** никаких самооценок на «уютных» 10 промптах. Чистую научную метрику (`MultiPL-E humaneval-rs`, `RustEvo2`, `Cairn Systems` — строго разделяя `Raw Pass@1` и `Pass@1+R1`) всегда публикуем отдельно от продуктового гейта под домашнее железо:
   - **`Quantization Retention` (`QR_q = Pass@1_q / Pass@1_FP16`) и абсолютная потеря `Δ_q`** в `Q4_K_M` / `Q6_K`.
   - **Обязательный `Tokenization Parity Test`** (точное побайтовое совпадение `Token IDs`, BOS/EOS и chat template между HF-чекпоинтом и GGUF — чтобы не путать баг шаблона с деградацией квантизации).
   - **Контроль `Dedicated VRAM` + `Shared GPU Memory` на Windows:** бенчмарки всегда гонять **headless через CLI** и отдельно отслеживать системную Shared GPU Memory (тихий WDDM-своп в RAM без OOM НЕ считается «полным GPU-инференсом»!). Единый формат трейсов — `cairn.trace.v1` (JSONL → DuckDB → `CairnLab/cairn-verifiable-eval-traces`).
4. **Нулевое замалчивание провалов:** каждый отрицательный результат (как регрессия `Vanilla GRPO` и `SAPO+Tree-GRPO` на 12 задачах в `TR-2026-02` или `3.9×` XLA-замедление `mHC` в `TR-2026-01`) честно публикуется в `REPORT.md` — именно это отличает настоящую научную лабораторию от маркетингового шума.
5. **Правило единого токенизатора внутри семейства:** для последующей консолидации экспертов `Motif` в универсальный `Chord` через **Reverse-KL MOPD** все сливаемые ветки обязаны разделять единый токенизатор.
6. **Железное правило верификации:** ни одну модель, библиотеку, флаг CLI или статью не выдумываем по памяти — всегда проверяем через веб-поиск, API Hugging Face и реальные тесты (`pytest` + живой компилятор).
7. **Zero Blind Long Runs / Compute Protection Protocol (введено после инцидента `cairn-motif-4b-v1`, 2026-12-26):** мы не миллионеры и не имеем права сжигать 12ч GPU-квоты в тишине. Любой облачный прогон `> 1 ч` ОБЯЗАН соблюдать 4 железных правила:
   - **Никакого HF-стриминга внутри длинного training-скрипта:** датасет заранее собирается, валидируется и монтируется как приватный `/kaggle/input` датасет (а сам `build_thinking_dataset.py` завершается через `os._exit(0)` после `flush`, чтобы потоки `datasets`/`httpx` не могли зависнуть на teardown).
   - **Жёсткий in-container watchdog (`motif_4b.watchdog.run_stage_with_watchdog`):** каждый этап идёт с `stage_timeout`, `silence_timeout` и `gpu_idle_timeout` (`0%` util & `<500 MiB` → `SIGKILL` всей группы процессов с дампом `nvidia-smi` и `ps -ef`).
   - **Строгая точность, finite-grad гард и single-GPU pin:** для `Qwen/Qwen3.5-4B` обучение (SFT/OPSD) ОБЯЗАНО идти в `torch.bfloat16` с `grad_scaler=False` (на T4 `sm_75` нативный `FP16 + GradScaler` переполняется в `GatedDeltaNet + chunked_loss` -> `gnorm=nan` и тихо пропускает все шаги; поймано на `colab_smoke_fp16`), инференс (`eval_motif_4b.py`) остаётся в нативном `FP16` (`has_native_bf16()`, `including_emulation=False`). Обязательны: жёсткий аборт при `2` подряд нечисловых `gnorm` (`check_finite_grad_norm`), проверка `finite_grad_steps >= 1` и `skipped_grad_steps == 0` в раннерах, печать heartbeat на **каждом** шаге SFT (чтобы `silence_timeout` не срабатывал между 5-шаговыми принтами) и `CUDA_VISIBLE_DEVICES=0` / `device_map={"": 0}` (иначе Accelerate шардит 4B на `2×T4`).
   - **Обязательный `<= 10 мин` cloud flight-test перед боевым запуском** (все стадии end-to-end, проверка реальных `sec_per_step`, `VRAM`, `FP16`, `.tar.gz` упаковки) + обязательная проверка здоровья через **20 мин** после старта боевого прогона.

---

## 4. Стек технологий обучения, верификации и деплоя

| Слой | Инструмент / Метод | Назначение и статус |
|---|---|---|
| **Облачный compute** | `Kaggle CLI 2.2.5` (`2×T4`, 30 ч/нед) + `Colab WSL2 CLI 0.8.1` + `colab-mcp 1.0.1` (`T4` / `TPU v5e`) + `Modal` *(ждём апрув)* | Полностью автономный запуск, логи, ретраи TLS, скачивание артефактов |
| **Претрейн (`cairn-arch`)** | Pure `JAX` / `Optax`, `MuonH`, 4-stream `mHC` (Sinkhorn-Knopp), `Engram` O(1) N-gram, `FG-WSD` + `Bridge Data` *(план)* | Верифицировано на `50M → 150M` (`TPU v5e-1`) |
| **SFT-подготовка (`Stage A`)** | Streaming LoRA (`r=32, α=64, all-linear`, FP32 master weights, `use_reentrant=False`), `Fortytwo-Network/Strandset-Rust-v1` (Apache 2.0, 191k), `Curriculum SFT` + **Pass@K Checkpoint Merging** | Код готов в `cairn-motif-rust/scripts/train_sft_strandset.py` |
| **RLVR (`Stage B`)** | `Dr.GRPO + DAPO (Clip-Higher + Dynamic Sampling + Token Loss) + 80/20 High-Entropy Fork Mask` + **`MGPO` (`p(q)≈0.5`)** + **2-фазный `Long2Short`** + **`JustRL II` (критик/tail control при длинном thinking)** | Базовая реализация проверена на `2×T4`; обновляем на 2-фазный `Long2Short` + `MGPO` |
| **Консолидация (`Chord`)** | **Reward-Weighted Multi-Teacher On-Policy Distillation (`RW-MOPD`)**, `clip(log π_teacher - log π_student, -10, 10)`, **Abstention RL** (`+1.0 / +0.25 / 0.0`) | `RW-OPD` реализован в `cairn-posttrain`; расширим на multi-teacher для `Chord` |
| **Верификаторы** | Python AST+Fuzz+Stress (`cairn-posttrain`); `clippy-driver 0.1.100` + `rustc 1.100.1` JSON (`0.16s`, `cairn-motif-rust`); `tsc + vite + Playwright` *(план `motif-ui`)* | Python и Rust верификаторы 100% в бою |
| **Локальный деплой** | Merge LoRA → `llama.cpp` **`GGUF` (`Q4_K_M`, `Q6_K`)** + `Ollama Modelfile` + тест на `RTX 3050m 4 GB` | Финальная верификация качества в целевой квантизации |
| **Отчётность и сайт** | `REPORT.md` + `report.json` + `DuckDB/Parquet` трейсы + `site_data/lab_index.json` + `SITE_CONTENT_GUIDE.md` → `cairnlab.cv` & `huggingface.co/CairnLab` | Авто-синхронизация через `sync_cairn_hf.py` |

### 4.1 Верифицированный радар новых работ (18–24 декабря 2026, `newtechnology.txt`)
Все 10 позиций перепроверены через веб-поиск — выдумок нет:

**В работу сразу (`Motif-4B` / `Motif-UI` / `Chord`):**
- **`CIPS` (`arXiv:2612.36549`, 22.12):** drop-in контрастный prefix-бейзлайн поверх `Dr.GRPO` по правдоподобию верных vs неверных пир-роллаутов. На `1B–8B` (`Qwen3`, `Llama-3.2`) `+0.1…+1.6 п.п.`, `−21%` дисперсия градиента и `~25%` быстрее выход на качество `Dr.GRPO` (~`5%` оверхеда). Отличная замена группового среднего в Rust/UI RLVR.
- **Сравнение 10 методов multi-teacher OPD (22–23.12, `Qwen3.5 2B/4B/9B`):** простой **`Sampled OPD`** взял 1–2 места на всех масштабах; сложные роутеры (`MOPD-Router`, `TrustMOPD`) тратят `1.27–1.94×` больше compute, а агрессивные варианты (`EOPD`, `vOPD`) ломали синтаксис tool-calls (падение с `84.5%` до `0.0%` на `2B`). Для **`Chord`** берём базовый `Sampled OPD` + жёсткий онлайн-мониторинг синтаксиса!
- **`HI-OPD` (`arXiv:2612.37194`, 22–23.12):** hindsight-сигнал (имитация + прогресс по полному исходу) для агентских траекторий на `0.6B–4B`. Хороший апгрейд поверх нашего `OPSD` для многошаговой починки Rust/UI.
- **`FocalRL` (ICLR 2027, 23.12):** локализует точку ошибки и перезапускает короткие роллауты **только от сбоя**, отрезая префикс от RL-лосса (`+5.0 / +6.4 п.п.` на `SWE-bench` поверх GRPO, вкл. `Qwen3.5-4B`). Идеально ложится на `rustc` / `Playwright` отладку.

**В R&D-очередь (`Cadenza` / `Cairn Slate`):**
- **`Post-Training Loops Do Work in Hybrid LLMs` (`arXiv:2612.36244`, 22.12):** дообучает готовую гибридную модель (9B/27B) крутить средние слои `2×` только через post-training (`+4.8 п.п.` на математике/науке при 1024 токенах; раздельные рекуррентные состояния при общем KV сохраняют `~91%` прироста). Дешёвая гипотеза для `Cadenza` / гибридных `Motif`.
- **`In-gram` (`arXiv:2612.39155`, 24.12):** динамическая **in-context** $O(1)$ n-gram память для гибридов `7:1` (`−0.06 nats` PPL, `2.8×/6.0×` меньше состояния, чем softmax KV на `16K/131K`). Дополняет (не заменяет!) статический `Engram` в весах `Cadenza` для запоминания локальных типов/функций внутри сессии.
- **`KVQSA` (`arXiv:2612.38596`, 24.12):** `<0.2%` лёгких маршрутизирующих голов поверх замороженного бэкбона + block-sparse CUDA-ядра в **`llama.cpp`** для `FP16/Q8_0/Q4_0` с выгрузкой в RAM (`5.18×` ускорение декодирования на длинном контексте). Прямой кандидат в `Cairn Slate` для больших логов `cargo` / мульти-файлов.
- **`Native Sparse DeltaNet` (18–21.12):** `4 KiB`-выровненный пейджинг разреженного состояния + точный block-sparse `WY`-алгоритм (`5.9×` быстрее обучение, выгрузка в host RAM, `−85%` GPU VRAM). На заметку для `Cadenza`.
- **`Liquid AI DFlash2` (21–22.12):** аппаратно-адаптивные спекулятивные деревья для 4-битных `LFM3` (`1,353 tok/s` на M5 Max, `178 tok/s` на S26 Ultra). Референс для будущего спекулятивного драфтера `Motif`.
- **`HF Local LLM Leaderboard v0.1 Preview` (22–23.12):** сфокусирован на `DeepSWE` + `Terminal-Bench 2.1`, но стартовал на серверных `H200` / `RTX PRO 6000` — наша ниша реальных **`4 GB` ноутбуков с контролем WDDM Shared Δ** остаётся открытой и уникальной!

---

## 5. Отчётность, верифицированные таблицы и графики

### 5.1 `CAIRN-TR-2026-01` (`cairn-arch` — Equal-FLOPs `50M → 150M`, Colab `TPU v5e-1`)
- `50M`: `baseline AdamW` (`1.9900 BPB`, 133.9k tok/s) → `+ MuonH` (`1.6104 BPB`, 132.0k) → `+ 4-stream mHC` (`1.5751 BPB`, 47.0k) → **`+ Engram 5× LR` (`1.5691 BPB`, 43.8k)**.
- `150M`: `baseline AdamW` (`1.8916 BPB`, 50.5k tok/s) → `+ MuonH` (`1.5622 BPB`, 49.2k, `-0.913 nats`, `2.6%` overhead) → **`+ 4-stream mHC + Engram` (`1.5246 BPB`, 12.8k, `3.9×` XLA slowdown)**.
- **Главный итог:** `50M combined` (25.1M акт., `1.5691 BPB`) побила `150M AdamW` (113.3M акт., `1.8916 BPB`).

### 5.2 `CAIRN-TR-2026-02` (`cairn-posttrain` — Python Anti-Cheat & 3-Arm RLVR, Kaggle `2×T4`)
**Базовый 3-архитектурный шоудаун (18 античит-задач, `seed=1337`):**

| Модель | Режим (`max_tok`) | Pass@1 | Anti-Cheat Gap | Loop% | Avg Toks | Pass/1k Tok | Mean H |
|---|---|---:|---:|---:|---:|---:|---:|
| `google/gemma-4-E2B-it` | `non_thinking` (1024) | **83.3%** (15/18) | **0.0%** | 11.1% | 679.6 | 1.23 | 0.152 |
| `Qwen/Qwen3.5-2B` | `non_thinking` (1024) | **55.6%** (10/18) | 8.3% | 5.6% | **272.8** | **2.04** | 0.369 |
| `LiquidAI/LFM3-1.7B` | `non_thinking` (1024) | 44.4% (8/18) | 0.0% | 0.0% | 964.7 | 0.46 | 0.584 |
| `LiquidAI/LFM3-1.7B` | `thinking` (2048) | 33.3% (6/18) | 0.0% | 44.4% | 1845.0 | 0.18 | 0.629 |
| `Gemma 4 E2B` & `Qwen3.5-2B` | `thinking` (1024) | **0.0%** (0/18) | — | — | 1024.0 | 0.00 | — |

**Итог 3-Arm Equal-Budget RLVR (`Qwen/Qwen3.5-2B`, 25 шагов, `G=4`, held-out `seed=2027`, 4ч 14м на `2×T4`):**

| Вариант | Pass@1 (All) | Easy | Med | Hard (unseen) | Anti-Cheat Gap | Hack% | Loop% | Avg Toks | Pass/1k Tok | Runtime | Mean H |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`Arm 2: Dr.GRPO + DAPO + 80/20`** | **50.0%** | **83.3%** | **50.0%** | 16.7% | **6.5%** | **0.0%** | **0.0%** | **155.8** | **3.21** | **0.87 ms** | **0.192** |
| `Base Qwen3.5-2B` | **50.0%** | 66.7% | 50.0% | 33.3% | 8.3% | 0.0% | 0.0% | 233.5 | 2.14 | 3.24 ms | 0.321 |
| `Arm 1: Vanilla GRPO` | 44.4% | 66.7% | 33.3% | 33.3% | 16.7% | 5.6% | 5.6% | 328.1 | 1.35 | 176.7 ms | 0.457 |
| `Arm 3: SAPO + Tree-GRPO` | 38.9% | 66.7% | 33.3% | 16.7% | 15.7% | 11.1% | 0.0% | 169.9 | 2.29 | 197.1 ms | 0.220 |

- **Графики:** [`rlvr_ablation.png`](file:///c:/WorkSpace/LLM/cairn-org/cairn-posttrain/artifacts/cairn-motif-code-2b-rlvr/out/rlvr/rlvr_ablation.png) и [`entropy_diagnostics.png`](file:///c:/WorkSpace/LLM/cairn-org/cairn-posttrain/artifacts/cairn-motif-code-2b-rlvr/out/post_eval_merged/entropy_diagnostics.png).
- **Урок для всех следующих RLVR-прогонов:** `Arm 2 (Dr.GRPO + DAPO + 80/20)` безоговорочно победил `Vanilla GRPO` (`-33%` токенов, `+50%` Pass/1k tok, `3.7×` быстрее код, `0%` хакинга, `+16.6%` на `easy`), **НО** обучение только на 12 задачах `[easy, medium]` с ранним штрафом длины просадило unseen `hard` — поэтому в `Motif-Rust` сразу используем **126+ задач + SFT-прогрев + 2-фазный `Long2Short` + `MGPO`**.

### 5.3 `CAIRN-TR-2026-03` (`cairn-motif-rust` — Rust Baseline Showdown, `rustc 1.100.1 + clippy 0.1.100`)

| Модель | Набор | N | Compile@1 | Pass@1 | Pass@1+R1 | ClippyClean | BC Err% | Type/Trait% | Avg Toks | Speed (T4) | Mean H |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `Qwen/Qwen3.5-2B` | `MultiPL-E humaneval-rs` | 30 | 70.0% | 46.7% | 50.0% | 70.0% | — | — | 156.9 | 16.2/s | 0.229 |
| `openbmb/MiniCPM5-2B` *(FP16)* | `MultiPL-E humaneval-rs` | 30 | 66.7% | **63.3%** | **83.3%** | 60.0% | 3.3% | 30.0% | 180.9 | 11.7/s | 0.132 |
| `Qwen/Qwen3.5-4B` *(FP16)* | `MultiPL-E humaneval-rs` | 30 | 83.3% | **63.3%** | **83.3%** | **83.3%** | 3.3% | **10.0%** | 110.4 | 10.3/s | **0.121** |
| **`Qwen/Qwen2.5-Coder-3B-Instruct`** | `MultiPL-E humaneval-rs` | 30 | **86.7%** | **76.7%** | **83.3%** | 70.0% | **0.0%** | **10.0%** | **86.3** | **21.0/s** | 0.130 |
| `Qwen/Qwen3.5-2B` | `Cairn Rust Systems` | 21 | 19.0% | 9.5% | 9.5% | **9.5%** | — | — | 436.5 | 16.9/s | 0.384 |
| `openbmb/MiniCPM5-2B` *(FP16)* | `Cairn Rust Systems` | 21 | 19.1% | 9.5% | 9.5% | **9.5%** | **4.8%** | 57.1% | 322.0 | 11.9/s | **0.127** |
| `Qwen/Qwen3.5-4B` *(FP16)* | `Cairn Rust Systems` | 21 | 23.8% | 14.3% | **28.6%** | **9.5%** | 19.1% | **23.8%** | 602.3 | 10.7/s | 0.316 |
| **`Qwen/Qwen2.5-Coder-3B-Instruct`** | `Cairn Rust Systems` | 21 | **28.6%** | **19.1%** | 23.8% | **9.5%** | 23.8% | 52.4% | **283.3** | **21.2/s** | 0.179 |

| **`Motif-Rust-3B` Stage A SFT** *(selected step 200)* | `MultiPL-E humaneval-rs` (слепой) | 30 | 96.7% | **86.7%** (`+10.0`) | **90.0%** (`+6.7`) | 96.7% | **0.0%** | — | **54.0** (`-37%`) | — | 0.196 |
| **`Motif-Rust-3B` Stage B RLVR** *(Dr.GRPO+DAPO+MGPO)* | `MultiPL-E humaneval-rs` (слепой) | 30 | **100.0%** (`30/30`!) | **86.7%** (`+10.0`) | 86.7% | **100.0%** (`30/30`!) | **0.0%** | — | 55.7 (`-35%`) | 13.5/s | **0.177** |
| **`Motif-Rust-3B` Stage A SFT** *(selected step 200)* | `Cairn Rust Systems` (слепой) | 21 | 52.4% (`1.83×`) | 9.5% | **23.8%** | 23.8% (`2.5×`) | **4.8%** (`5×↓`) | — | 245.9 | — | 0.194 |
| **`Motif-Rust-3B` Stage B RLVR** *(Dr.GRPO+DAPO+MGPO)* | `Cairn Rust Systems` (слепой) | 21 | **57.1%** (`2.0×`!) | 9.5% | **23.8%** | **38.1%** (`4.0×`!) | **4.8%** (`5×↓`) | — | **242.6** | 14.3/s | **0.180** |

- **Выбор базы-победителя для `Motif-Rust-3B`:** **`Qwen/Qwen2.5-Coder-3B-Instruct`** выиграла по всем ключевым осям (#1 `MultiPL-E` `76.7%`, #1 `Cairn Systems` `19.1%`, #1 скорость `21.0 tok/s`, #1 компактность `86.3 tok`, `Q4_K_M 1.85 GB + 153 MiB Q8_0 KV @ 8K` в 4 GB VRAM, нативный `llama.cpp`, доказанный потолок `VibeThinker-3B`).
- **Прорыв Stage A → Stage B (`matthewaiml/cairn-motif-rust-3b-sft` + `cairn-motif-rust-3b-rlvr`):**
  - На 100% слепом `MultiPL-E humaneval-rs` (`0..29`): Stage A поднял Pass@1 с `76.7% → 86.7%` (`+10.0 п.п.`, `+23.4 п.п.` выше `Qwen3.5-4B` и `MiniCPM5-2B`), а Stage B довёл **Compile@1 и ClippyClean до абсолютных `100.0%` (`30/30`)** при сжатии энтропии (`0.196 → 0.177`).
  - На 100% слепом `Cairn Systems`: Compile@1 вырос ровно в **`2.0×`** (`28.6% → 57.1%`), `ClippyClean` — ровно в **`4.0×`** (`9.5% → 38.1%`), borrow-checker ошибки упали в **`5×`** (`23.8% → 4.8%`). Честный вывод для `v2`: чтобы перевести оставшиеся 10 компилируемых `test_fail` системных задач в `PASS`, в следующей итерации нужны более длинный Systems-RLVR и синтетические пары «test-panic → фикс».
- **Текущий шаг (`TR-2026-03` Stage C Release — ЗАВЕРШЁН `4220.3s` на Kaggle `2×T4`, остаток GPU `3.32h / 30.00h`):**
  - **Полный официальный `nuprl/MultiPL-E` (`humaneval-rs`, `N = 156`, FP16, `repair=0`):**
    - `Qwen2.5-Coder-3B-Instruct (Base)`: Full `156` Pass@1 **`61.5%`** (`96/156`, Comp `85.9%`, Clippy `71.8%`), Blind `[0..29]` `76.7%` (Comp `86.7%`), Dev `[30..45]` `68.8%`, `[46..155]` `56.4%`, `109.2 tok`.
    - `Motif-Rust-3B (Stage A SFT — 100% слепой на всех 156)`: Full `156` Pass@1 **`63.5%`** (`99/156`, `+2.0`, Comp `82.0%`, Clippy `77.6%`), Blind `[0..29]` **`86.7%`** (`+10.0`), Dev `[30..45]` **`81.2%`** (`+12.4`), `[46..155]` `54.5%`, **`75.1 tok`** (`-31.2%`).
    - **`Motif-Rust-3B (Stage B RLVR — Release)`**: Full `156` Pass@1 **`68.6%`** (`107/156`, **`+7.1 п.п.`** к Base, **`+5.1 п.п.`** к SFT; Comp **`88.5%`**, Clippy **`81.4%`** `+9.6 п.п.`), Blind `[0..29]` **`86.7%`** / **`100.0%` (`30/30`) Compile@1 & ClippyClean**, Dev `[30..45]` **`81.2%`**, RLVR-train `[46..155]` `61.8%`, `79.4 tok` (`-27.3%`), `H = 0.199` (сжата с `0.217`).
  - **Экспорт под домашние ПК + верификация:** `motif-rust-3b-Q4_K_M.gguf` (**`1.80 GiB`** / `1,929,911,008 B`), `motif-rust-3b-Q6_K.gguf` (**`2.36 GiB`** / `2,538,167,008 B`), **`Tokenization Parity Test` = `3/3 PASS (all_passed=True)`**.
  - **Важное юридическое уточнение (проверено через HF API):** база `Qwen/Qwen2.5-Coder-3B-Instruct` распространяется под **`qwen-research`** (некоммерческая исследовательская лицензия, в отличие от Apache-2.0 у 0.5B/1.5B/7B). В Model Card `CairnLab/motif-rust-3b` указываем `license: other` / `license_name: qwen-research` (наш код и харнес — Apache-2.0). Для будущих коммерческих Apache-2.0 релизов держим в фокусе `MiniCPM5-2B` / `Qwen3.5-4B` / `Qwen2.5-Coder-1.5B/7B`.
  - **Локальная верификация на реальной `NVIDIA RTX 3050 Laptop GPU 4 GB` (Windows 10, `llama.cpp b13559 CUDA 13.5`, headless `llama-server -np 1 -fa on`, `8K Q8_0 KV`, `rustc 1.98 + clippy 0.1.98`):**
    - **`Q6_K` (`2.36 GiB`, рекомендуемый дефолт качества):** **`61.4 tok/s`** (`76.4 tok/s` на рефакторинге с `ngram-simple`, `+24.6%`), Peak Dedicated **`3477 MiB`** (`+2683 MiB`), **Windows Shared Δ = `0.0 MiB` (`true_full_gpu`)**, Blind `MultiPL-E [0..29]` = **`100.0%` (`30/30`) Compile@1 / `90.0%` (`27/30`) Pass@1 (`QR_q = 103.8%`*)**, Blind `Cairn Systems` = **`66.7%` (`14/21`, `2.33×` к Base!) Compile@1 / `38.1%` (`4.0×`) ClippyClean / `14.3%` Pass@1**!
    - **`Q4_K_M` (`1.80 GiB`, ультрабыстрый / многозадачный):** **`76.8 tok/s`** (`96.7 tok/s` на рефакторинге с `ngram-simple`, `+25.9%`), Peak Dedicated **`2897 MiB`** (`+2104 MiB`), **Windows Shared Δ = `0.0 MiB` (`true_full_gpu`)**, Blind `MultiPL-E [0..29]` = **`96.7%` Compile@1 / `83.3%` Pass@1 (`QR_q = 96.2%`, `Δ = -3.3 п.п.`)**, Blind `Cairn Systems` = `42.9%` Compile@1 / `28.6%` ClippyClean / `4.8%` Pass@1.
    - **Научный вывод:** сложный Systems Rust (`lifetimes/traits`) ощутимо чувствителен к 4-битной квантизации (`Q4_K_M` теряет `-14.2 п.п.` Systems Compile@1), а `Q6_K` при `2 KV-головах` целиком влезает в `4 GB VRAM` с запасом `618 MiB` и полностью снимает деградацию. *(На `N=30` разница `+1` задача между `Q6_K 90.0%` и `FP16 86.7%` объясняется разбросом greedy tie-breaking между `llama.cpp CUDA sm_86` и `PyTorch T4 FP16`.)*
  - **Второй внешний бенчмарк — официальный `SYSUSELab/RustEvo2` (`N = 50` верифицированных stdlib API-evolution задач на `rustc 1.98 --test`, 100% слепой, `RTX 3050m 4 GB`):**
    - **`Q6_K` (`2.36 GiB`):** **`74.0%` Compile@1 · `66.0%` Raw Pass@1 · `74.0%` Pass@1+R1 (`+8.0 п.п.`)** · `4.0%` BC Err · `46.4 tok` · **`61.2 tok/s`** · `3467 MiB` Peak VRAM · **`0.0 MiB` Shared Δ** (`true_full_gpu`).
    - **`Q4_K_M` (`1.80 GiB`):** `70.0%` Compile@1 · `62.0%` Raw Pass@1 · `72.0%` Pass@1+R1 (`+10.0 п.п.`) · `4.0%` BC Err · `47.7 tok` · **`76.3 tok/s`** · `2889 MiB` Peak VRAM · **`0.0 MiB` Shared Δ**.
    - **Сравнение с `google/gemma-4-E2B-it Q4_K_M` (`--reasoning off`, `total_reasoning_chars=0`):** `68.0%` Compile@1 · `54.0%` Raw Pass@1 · `60.0%` Pass@1+R1 · `4.0%` BC Err · `22.0%` Type/Trait · `266.5 tok` · `70.2 tok/s` *(живые desktop-приложения заняли ~`1.0 GiB` сверх стартовых `303 MiB`, сам `llama-server` стабильно держал `~1.55–1.62 GiB` Δ)*. Наш **`Motif-Rust-3B v1 Q6_K`** обходит `Gemma-4-E2B-it` на **`+12.0 п.п.` Raw Pass@1**, **`+14.0 п.п.` `+R1`** и отвечает в **`5.7×` короче**!
    - **Закономерность подтверждена на 3 из 3 бенчмарков:** `Q6_K` стабильно бьёт `Q4_K_M` (`+4.0 п.п.` RustEvo2, `+6.7 п.п.` MultiPL-E, `+23.8 п.п.` Systems Compile) при `0.0 MiB` свопа на 4 GB карте!
  - **Абляция `Motif-Rust-3B v2` ЗАВЕРШЕНА на Kaggle `NvidiaTeslaT4` (`matthewaiml/cairn-motif-rust-3b-v2`, `4784.2s`, `50` SFT + `18×G=6` батчевых RLVR = `216` роллаутов):**
    - Внедрён **батчевый `num_return_sequences=G` RLVR (`999ee71`)** — подтверждённое ускорение **`3.7×` на T4** (`~350s → ~100s/шаг`, GPU `100%`, `8.3 GiB` VRAM), переносимое на `Motif-UI-4B` и `Chord-4B`.
    - На zero-leakage dev `Stage A-v2` (Top-2 LoRA soup) дал **`+12.5 п.п.`** (`comb 53.1% → 65.6%`, `me_dev 93.8%`, `sys_dev 37.5%`), а `v2_pass_focus` поднял слепой FP16 `Cairn Systems` raw Pass@1 (`9.5% → 14.3%`). **НО** из-за малого пула (`62` self-mined пары при 50% SFT replay) `v2` просела на `7/8` слепых метрик (`MultiPL-E` `86.7% → 83.3%`, Systems Comp `57.1% → 47.6%`, Clippy `38.1% → 23.8%`, BC Err `4.8% → 14.3%`).
    - **Честное решение:** **`Motif-Rust-3B v1` (`Q6_K 2.36 GiB` / `Q4_K_M 1.80 GiB`) остаётся официальным продакшн-релизом `CairnLab/motif-rust-3b`**, а `v2` честно задокументирована как абляция в `REPORT.md` (Section 8). Трек `CAIRN-TR-2026-03` полностью закрыт!
  - **Финальный шаг `TR-2026-03` & `03B` ВЫПОЛНЕН:**
    - Написана и опубликована честная исследовательская бумага **`CAIRN-TR-2026-03B`** ([`cairn-motif-rust/PAPER_POSTMORTEM.md`](file:///c:/WorkSpace/LLM/cairn-org/cairn-motif-rust/PAPER_POSTMORTEM.md)) с разбором 5 ошибок обучения (`v1` non-thinking + `v2` small-pool self-distillation collapse + отсутствие replay/identity), точной узкой областью применимости `v1` и новым стандартом 2026.
    - Оба обученных артефакта публикуются на Hugging Face: **`CairnLab/motif-rust-3b`** (`v1` `Q6_K` + `Q4_K_M` + LoRA + `v2` ablation + `POSTMORTEM_PAPER.md`) и **`CairnLab/motif-code-2b-rlvr`** (`Arm 2 Dr.GRPO+DAPO+80/20` Apache-2.0 LoRA).
- **Новый приоритет #1 — `Motif-4B` Thinking (`cairn-motif-4b`, `Qwen/Qwen3.5-4B`, Apache-2.0, `CAIRN-TR-2026-05` — COLAB `motif-4b-v2` STAGE 1 ЗАВЕРШЁН И ЗАБЭКАПЛЕН, ГОТОВ К 12ч KAGGLE `2×T4`):**
  - **Репозиторий:** [`Cairn-Artificial-intelligence/cairn-motif-4b`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-4b) (`7/7` pytest + усиленная проверка identity без ложноположительных срабатываний).
  - **Выбранная база (утверждено пользователем, проверено по `config.json` + `chat_template.jinja`):** **`Qwen/Qwen3.5-4B`** (`Apache-2.0`, `32` слоя = `24 × linear_attention` GatedDeltaNet + `8 × full_attention` GQA, `4 KV-головы`, `32 KiB/ток` KV, грузим text-only через `AutoModelForCausalLM`, `target_modules="all-linear"` чтобы LoRA покрывала ВСЕ 24 GatedDeltaNet + 8 GQA + MLP, `llama.cpp b13559` поддерживает `qwen35` нативно).
  - **Подтверждённый локальный `RTX 3050m 4 GB` Pre-Training Gate (`unsloth/Qwen3.5-4B-GGUF` `Q4_K_M`, `2.553 GiB`, `llama.cpp b13559 CUDA 13.5`):**
    - Standalone `4K Q8_0 KV`: **`3,492 MiB`** Peak Dedicated, **`87.2 MiB` Shared Δ (`true_full_gpu=true`)**, `35.3 tok/s` (`209.3` prefill).
    - Standalone `8K Q8_0 KV`: **`3,709 MiB`** Peak Dedicated, **`86.0 MiB` Shared Δ (`true_full_gpu=true`)**, **`51.1 tok/s`** (`106.2` prefill).
    - `8K Q8_0 KV` + параллельный headless Chrome (`cairn-motif-ui`): `3,768 MiB` Peak Dedicated, **`205.2 MiB` Shared Δ (`true_full_gpu=false`, конкуренция за 4 GB с Chrome)**, `29.2 tok/s`.
  - **Базовые слепые прогоны (без system prompt):**
    - 6-probe Blind Thinking Retention: Colab `FP16` = **`33.3%` (`2/6`)**, `think=100%`, `1108.1s`; локальный `Q4_K_M` = **`33.3%` (`2/6`, `QR_q = 100.0%`, `Δ = 0.0 п.п.`)**, `think=83.3%` (на Rust проба съела `6,979` симв. в `<think>` → `answer_chars=0`), `stub_clean=100%`, `37.2 tok/s`.
    - Инженерные уроки T4 (`sm_75`): словарь `248,320` требовал `~9 GiB` FP32-логитов — закрыто точным чанковым LM-head CE/OPSD ([`chunked_loss.py`](file:///c:/WorkSpace/LLM/cairn-org/cairn-motif-4b/src/motif_4b/chunked_loss.py), `36×` экономия, пик **`10.86 / 15.36 GiB`**); `fla-core` Triton `backward` намертво виснет на Turing `sm_75` — отключён, чистый PyTorch + `micro_batch_size=2` идёт `~185s/шаг`.
  - **Итоги Colab T4 `motif-4b-v2` (2026-12-25):**
    - **Stage 1 SFT (`40/40` шагов × eff_bs `8`, `2,768/4,000` `<think>` примеров, `7,407.4s`):** `loss 0.7564 → 0.4818 (step 20) → 0.5669 (step 40)`, `gnorm 0.315`, пик `10,859.7 MiB`. Адаптер **`232.5 MiB`** сохранён и проверен локально (`artifacts/colab_v2/adapter_motif4b_stage1_sft.tar.gz`).
    - **Слепой 6-probe eval (без system prompt):** формально `4/6 (66.7%)`, **честно после аудита сырого вывода — `3/6 (50.0%)` vs база `2/6 (33.3%)`**, `think_ok=100%`, `stub_clean=100%`, **время `741.2s` vs `1108.1s` (`−33.1%`)**: `honesty_ru_fake_api` `774 → 320 tok` (`−58.7%`), `react_table` `4088 → 2016 tok` (`−50.7%`), `rust_ringbuf` `FAIL → PASS` (`2261 tok`). Пойманы 2 реальных бага: `id_ru_creator` галлюцинирует `OpenAI/OpenAI-4B`, `id_en_creator` дал ложноположительный regex-pass (*«Motif-4B, developed by Alibaba Cloud»*) из-за малой доли identity (`3%` в 40 шагах).
    - **Stage 2 `OPSD + ROSD` (`10/12` шагов до сброса Colab VM ~3.5ч):** `5.5–7.9 / 15.36 GiB` VRAM, конечный `rev_kl 0.0205–0.2309`, `stub_clean=100%`. Длинные промпты без фильтра упирались в `1024` tok (`think_ok=0%`).
  - **Пост-мортем Kaggle `matthewaiml/cairn-motif-4b-v1` (2026-12-26 — 12.00ч потеряны на `t=88.33s`):**
    - `build_thinking_dataset.py` полностью дописал `dataset_8k` (`8,000` train + `150` val + манифест) к `88.32s`, но при выходе из Python завис в фоновом стриминге `datasets`/`httpx` на `Vikhrmodels/GrandMaster-PRO-MAX` (`[Errno 9] Bad file descriptor`), сжёг `12.00h` до `CANCEL_ACKNOWLEDGED` (ни одного шага обучения не запустилось). Остаток квоты: `18.00h / 30.00h` GPU.
    - **Постоянно исправлено (`cairn-motif-4b` `c7e157c` → `772e1bb` → `e14579b`, `9/9` pytest):** (1) `os._exit(0)` в `build_thinking_dataset.py` + приватный Kaggle Dataset `matthewaiml/cairn-motif-4b-dataset-8k` (`ready`); (2) `src/motif_4b/watchdog.py` (`stage_timeout` + `silence_timeout` + `gpu_idle_timeout` с live-тестом убийства зависшего процесса); (3) **поймана и устранена критическая ошибка `FP16 + GradScaler`:** на `colab_smoke_fp16` (`smoke.log`) нативный `FP16 + GradScaler` выдавал `gnorm=nan` на всех 3/3 SFT и 1/1 OPSD шагах (веса не обновлялись!). В `772e1bb` обучение переведено на `torch.bfloat16` (`grad_scaler=False`, `eval` остаётся в нативном `FP16`) + `check_finite_grad_norm(max_streak=2)` + `finite_grad_steps`/`skipped_grad_steps` ассерты + `CUDA_VISIBLE_DEVICES=0` / `device_map={"": 0}`; в `e14579b` добавлена печать heartbeat на **каждом** шаге SFT (защита от ложного `silence_timeout_sec=900`); (4) `--max-wall-sec` + немедленная упаковка Stage 1 `.tar.gz`.
    - **Верифицированный Colab T4 flight-test `bf16smoke2` (`artifacts/colab_smoke_bf16/smoke.log`, `902.6s`, `pytest 9/9`, Colab VM остановлена):**
      - `Stage 1 SFT` (`2` шага × eff_bs `8`, `torch.bfloat16`, `grad_scaler=False`): **`finite_grad_steps=2`, `skipped_grad_steps=0`**, `gnorm` `0.464` (step 1, `toks=17969` — на том же батче в FP16 было `nan`!) → `0.619` (step 2), `loss 0.5848 → 0.7964`, **`sec_per_step=226.25s`**, `peak_vram_mb=10,579.7 MiB`.
      - `Eval` (1 проба, нативный `FP16`): `think_ok=100.0%`, `stub_clean=100.0%` (`51.9s`).
      - `Stage 2 OPSD` (`1` шаг, `G=2`, `torch.bfloat16`, `grad_scaler=False`): **`finite_grad_steps=1`, `skipped_grad_steps=0`**, `gnorm=1.6635`, `rev_kl=0.164`, **`sec_per_step=134.7s`**, `peak_vram_mb=7,326.9 MiB`.
    - **Верифицированный Kaggle `2×T4` flight-test `matthewaiml/cairn-motif-4b-smoke` (`artifacts/kaggle_smoke/`, `COMPLETE` за `777.1s` = `13.0 мин`):**
      - Pre-staged dataset `/kaggle/input/datasets/matthewaiml/cairn-motif-4b-dataset-8k` смонтирован за `1.8s` (`5,602/8,000` `<think>` примеров `<= 2560 tok`); `pytest` = **`9 passed`** (`17.9s`).
      - `Stage 1 SFT` (`2` шага, `torch.bfloat16`, `grad_scaler=False`, `device_map={'': 0}`): **`finite_grad_steps=2`, `skipped_grad_steps=0`**, `gnorm` `0.761 → 0.794`, `loss 0.7392 → 0.7281`, **`sec_per_step=195.2s`**, `peak_vram_mb=10,492.9 MiB`, упакован `adapter_smoke_stage1_sft.tar.gz` (`240.5 MB`).
      - `Eval Stage 1` (нативный `FP16`): `think_ok=100.0%`, `stub_clean=100.0%` (`24.8s`).
      - `Stage 2 OPSD` (`1` шаг, `G=2`, `2,009/8,000` промптов `<= 3600` симв., `torch.bfloat16`, `grad_scaler=False`): **`finite_grad_steps=1`, `skipped_grad_steps=0`**, `gnorm=2.208`, `rev_kl=0.166`, `think=100.0%`, `stub_ok=100.0%`, **`sec_per_step=102.3s`**, `peak_vram_mb=7,305.7 MiB`, упакован `adapter_smoke_stage2_opsd.tar.gz` (`242.1 MB`).
      - `Eval Stage 2` (нативный `FP16`): `think_ok=100.0%`, `stub_clean=100.0%` (`22.4s`).
    - **Текущий этап:** боевой **`matthewaiml/cairn-motif-4b-v2`** запушен на Kaggle (`--accelerator NvidiaTeslaT4 -t 39600`, `11.0h` платформенный потолок, `GLOBAL_CAP_SEC=9.5h`, `SFT_MAX_STEPS=100` → `~5.42h` при `195.2s/step`, `SFT_SAVE_EVERY=25`, `SFT_MAX_WALL_SEC=6.5h`, `OPSD_STEPS=20`, `OPSD_MAX_WALL_SEC=2.0h`, датасет `matthewaiml/cairn-motif-4b-dataset-8k`). Активны проверки: через 20 мин + каждые 3 ч.
    - Далее: `export_gguf_qwen35.py` + проверка на `RTX 3050m 4 GB` (`Q4_K_M` + `cairn-motif-ui`) → релиз `CairnLab/motif-4b`.

### 5.4 `CAIRN-TR-2026-04` (`cairn-motif-ui` — Phase 1.3 `Motif-UI-4B` Harness + `Qwen3.5-4B` & `Gemma-4-E2B-it` Baselines COMPLETE)
- **Репозиторий:** [`Cairn-Artificial-intelligence/cairn-motif-ui`](https://github.com/Cairn-Artificial-intelligence/cairn-motif-ui) (`Apache-2.0`).
- **Стек верификатора:** строгий `tsc 5.9.3` + `Vite 6.4.6` + `playwright-core` поверх локального Google Chrome `145` (без скачивания браузеров), Desktop `1440×900` + Mobile `390×844` overflow-гейт, вычисленный контраст WCAG 2.1 AA (включая `oklch()` / `light-dark()` canvas-фолбэк), семантическая a11y, доказательный anti-slop аудит и **`137` интерактивных Playwright-проверок**.
- **Эталон (`22/22` pytest):** **`12/12` эталонных React+TS решений набрали `1.0000`** (`26.56s` batch = `2.21s/задачу`), **`6/6` негативных детекторов** сработали.
- **Локальные бейзлайны (`RTX 3050m 4 GB`, `llama.cpp b13559 CUDA 13.5`, `8K Q8_0 KV`, `max_new_tokens=4096`, `repair_turns=1`):**
  - **`Qwen3.5-4B-Q4_K_M` (`--reasoning-budget -1`):** Raw `Pass@1=0.0%`, `TSC/Build/Resp/Anti-Slop=33.3%`, `A11y=0.0%`, **`Mean Reward=0.2250`** (`4,039.2` tok, `29.2 tok/s`) → **`+R1`**: `TSC/Build/Runtime/Resp/WCAG/Anti-Slop=66.7%`, `A11y=50.0%`, `Behavior=8.3%`, **`Mean Reward=0.5625`** (`+0.3375`, `2.5×`). Concurrent Chrome: `peak=3,768 MiB`, `Shared Δ=205.2 MiB` (`false`).
  - **`Gemma-4-E2B-it-Q4_K_M` (`non-thinking`, `rchars=0.0`):** Raw `Pass@1=0.0%`, **`TSC/Build/Runtime/Resp/A11y/Anti-Slop=58.3%` (`7/12`)**, `WCAG=33.3%`, **`Mean Reward=0.4583`** (**`2.04×` выше `Qwen3.5-4B` Raw!** `3,338.8` tok, **`64.65 tok/s`**) → **`+R1`**: `TSC/Build/Runtime/Resp/Anti-Slop=66.7%`, `WCAG/A11y=41.7%`, `Mean Reward=0.5042`. Concurrent Chrome + live desktop (`1,288 MiB` baseline): `peak=3,412 MiB` (`+2,124 MiB` Δ), `Shared Δ=172.7 MiB` (`false`).
  - **`Gemma-4-E2B-it-Q4_K_M` (`think@1024`, нативный парсер без `--reasoning-format deepseek`, `rchars=2,890.6`):** Raw `Pass@1=0.0%`, `TSC/Build=33.3%`, `A11y=8.3%`, **`Mean Reward=0.2458`** (`3,914.2/4,096` tok — **6/12 обрезаны по лимиту!**, `−46%` к `non-thinking`!, `58.6 tok/s`) → **`+R1`**: `TSC/Build/Runtime/Resp/Anti-Slop=66.7%`, `WCAG=41.7%`, `A11y=25.0%`, `Mean Reward=0.4875`. Concurrent Chrome + live desktop (`1,513 MiB` baseline): `peak=3,601 MiB` (`+2,088 MiB` Δ), `Shared Δ=200.4 MiB` (`false`).
- **Следующий шаг:** дождаться `CairnLab/motif-4b` (активно обучается на Kaggle `NvidiaTeslaT4`: `1.94h / 30.00h` used) и прогнать на `cairn-motif-ui` + опционально `Gemma-4-E2B-it` с бюджетом `8,192` токена.

### 5.5 `Cairn Slate` (`cairn-slate` — Нативный Rust-клиент под `4 GB VRAM` VERIFIED)
- **Репозиторий:** [`Cairn-Artificial-intelligence/cairn-slate`](https://github.com/Cairn-Artificial-intelligence/cairn-slate) (`fe092e7`, Apache-2.0).
- **Архитектура:** один нативный Rust 2021 бинарник **`1.61 MiB`** (`target/release/cairn-slate.exe`, `0` предупреждений `cargo clippy --all-targets -- -D warnings`, `19/19` `cargo test`), без Node/Electron:
  - Управляемый CUDA-сайдкар `llama-server` с профилем 4 GB (`Q8_0` KV @ `8K` + `ngram-simple` + гарантированный `Drop`),
  - Точный по-токенный расчёт энтропии Шеннона $H_t$ по `logprobs` + подсветка fork-токенов + SVG sparkline,
  - Живой мониторинг Dedicated VRAM + Windows WDDM Shared GPU Memory (изоляция dGPU LUID!),
  - Встроенная проверка `clippy-driver --error-format=json` (`~75 ms`) с 1-клик `Auto-Repair` и логированием `cairn.trace.v1`.

### 5.6 `CAIRN-TR-2026-07` (`cairn-slate` — *The 4 GB Laptop Wall* VERIFIED, 2026-12-25)
- **PDF + Zenodo/arXiv пакеты (все 3 статьи готовы к загрузке):** [`TR-2026-01`](file:///c:/WorkSpace/LLM/cairn-org/.github/papers/CAIRN-TR-2026-01/cairn_tr_2026_01_cadenza_scaling.pdf) · [`TR-2026-03B`](file:///c:/WorkSpace/LLM/cairn-org/.github/papers/CAIRN-TR-2026-03B/cairn_tr_2026_03b_rust_postmortem.pdf) · [`TR-2026-07`](file:///c:/WorkSpace/LLM/cairn-org/.github/papers/CAIRN-TR-2026-07/cairn_tr_2026_07_4gb_laptop_wall.pdf) + [`PUBLISH_ZENODO_ARXIV.md`](file:///c:/WorkSpace/LLM/cairn-org/.github/papers/PUBLISH_ZENODO_ARXIV.md) (`tectonic 0.17.0` локально в `c:\WorkSpace\LLM\tools\tectonic\`).
- **Масштаб замеров (`RTX 3050m 4 GB`, Windows 10, `llama.cpp b13559`, dGPU LUID `luid_0x00000000_0x00012719_phys_0`):** **9 GGUF-точек (`1.193 → 3.284 GiB`)**, **38 hardware probes**, **51 слепая Rust-задача (`MultiPL-E [0..29]` + `Cairn Systems (21)`, `--reasoning off`, `rustc 1.98`)**, график [`laptop_wall_4gb.png`](file:///c:/WorkSpace/LLM/cairn-org/cairn-slate/assets/laptop_wall_4gb.png).
- **4 главных открытия:**
  1. **Тихий WDDM-своп vs `-fit on` (`Qwen3.5-4B Q6_K`, `3.284 GiB`):** при `-ngl 99 -fit off` OOM нет, Dedicated замирает на `3833–3898 MiB`, `Shared Δ` растёт `172.6 → 198.2 → 283.6 → 433.6 MiB` (`4K FP16 → 16K Q8_0`), decode падает **`3.8×`** vs `Q4_K_M` (`12.4–14.5` vs `48.7–49.4 tok/s`). Явный **`-fit on`** снижает Peak Dedicated на **`−1,050 MiB`** (`3867 → 2817 MiB`), возвращает `Shared Δ = 95.3 MiB` и работает **`+16.8%` быстрее** (`14.97` vs `12.82 tok/s`).
  2. **Квантизационный обрыв `Q4_K_M` на `2B–3B` (3 независимые архитектуры):** `Qwen3.5-2B` (`Q4_K_M 33.3% → Q6_K 50.0%`, `QR_q 71.4% → 107.1%`), `MiniCPM5-2B` (`Q4_K_M 40.0% → Q8_0 60.0%`, `QR_q 63.2% → 94.7%`, Systems Comp `9.5% → 19.1%`), `Motif-Rust-3B v1` (`Q4_K_M 83.3% → Q6_K 90.0%`, Systems Comp `42.9% → 66.7%`). Все 3 старшие квантизации целиком живут в `4 GB VRAM`!
  3. **Прорыв off-VRAM таблиц (`Gemma-4-E2B-it Q4_K_M`, `5.10B` total, `2.893 GiB` файл, `PLE`) + ТОЧНЫЙ `QR_q = 100.0%`:** занимает всего **`2174–2275 MiB` Peak Dedicated VRAM** (`−1300 MiB` к `Motif-Rust-3B Q6_K`!), выдаёт **`80.0–84.8 tok/s`** (`0` thinking-токенов), и берёт **`86.7%` (`26/30`) blind `MultiPL-E` Pass@1 + `52.4%` (`11/21`) blind `Cairn Systems` Pass@1** (**`3.67×` к `Motif-Rust-3B Q6_K`**, `2.75×` к `Qwen3.5-4B Q4_K_M`). **ЗАКРЫТО через Colab T4 чистый `torch.bfloat16` (`988/988` BF16 тензоров, `9.549 GiB` VRAM, `0` think leaks):** `MultiPL-E` `26/30 = 86.67%` (`Comp 93.33%`) и `Cairn Systems` `11/21 = 52.38%` (`Comp 66.67%`, `Clippy 33.33%`) → **ровно `QR_q = 100.00%` (`0.00 pp`) на ОБОИХ слепых наборах** (Systems Compile `92.85%`, `−4.77 pp`)! Это полная противоположность `−13.3…−23.3 pp` обвалу 4-битки на `Qwen3.5-2B`/`MiniCPM5-2B`/`Motif-Rust-3B` и мощнейшее подтверждение `Host-RAM Engram` для `Cadenza`. При этом на **`RustEvo2` (`N=50`)** наш специалист **`Motif-Rust-3B v1 Q6_K`** по-прежнему побеждает (`66.0% / 74.0%` vs `54.0% / 60.0%`, `5.7×` короче)!
  4. **Экосистемные пробелы на 4 GB:** `gemma-4-E4B-it Q4_K_M` (`4.635 GiB > 4.00 GiB` до KV/DWM) и `NVIDIA-Nemotron-Labs-Dory2.0-4B` (только BF16 `7.677 GiB`, `PR #32766` отсутствует в stock `llama.cpp b13559`).
