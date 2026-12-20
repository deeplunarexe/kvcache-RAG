# Precomputed KV-Cache RAG

RAG without a vector database and without pip dependencies: **Python 3.10 stdlib** only + any local
`llama-server` (llama.cpp). Each `facts/<name>.txt` is prefilled through the model once, and its KV-cache
is saved as a slot file `cartridges/<name>.bin` (a **KV cartridge**). At question time the matching
cartridge is restored into slot 0, and llama-server reuses the precomputed prefix via `cache_prompt: true`
instead of re-reading the facts.

Без векторной БД и без pip-зависимостей: только stdlib Python 3.10 и локальный llama-server.
KV-кэш каждого файла из `facts/` считается один раз и сохраняется в `cartridges/<name>.bin`;
при вопросе нужный картридж восстанавливается в слот 0, и модель не пересчитывает префикс.

## How it works

```
facts/ru_words.txt ──┐
facts/llm_kv.txt ────┼─► build ─► prefill system prefix (n_predict=0) ─► slot save ─► cartridges/*.bin
facts/hardware_pc.txt┘                    │
                                          └─► cartridges/index.json  (BM25 + char 3..4-grams)

question ─► cascade router ──► [fast]     BM25 top-1 >= 8.0 and margin >= 2.0   (no embedding call)
               │
               ├─► [semantic] cosine(query, doc) >= 0.35   (only with --embed-url + embeddings.json)
               │
               └─► [none]  below --min-score: nothing is restored or injected

selected cartridge ─► POST /slots/0?action=restore ─► inject facts into system message
                   ─► POST /v1/chat/completions (upstream) ─► stream / JSON back to client
```

- **Lexical stage** — BM25 over words + character 3..4-grams of words with boundary markers (`^слово$`),
  so «видеокарта» matches «видеокарты» and «комп» matches «компе».
- **Cascade router** — stage 1 (`[fast]`) answers when BM25 top-1 score is >= `--fast-threshold` (default 8.0)
  *and* its margin over top-2 is >= `--fast-margin` (default 2.0). Otherwise, if `--embed-url` is set,
  stage 2 (`[semantic]`) asks an OpenAI-compatible `/v1/embeddings` server and ranks documents by cosine
  similarity against `cartridges/embeddings.json`.
- **Hybrid ranking** (`search --embed-url`): `0.5 * (bm25 / max_bm25) + 0.5 * max(cosine, 0)`.
- **Proxy (`serve`)** — OpenAI-compatible `POST /v1/chat/completions` (JSON and SSE `stream: true`),
  `GET /v1/models`, `GET /health`. It takes the text of the last `user` message, picks a cartridge,
  restores it, prepends the facts to the system message (so the restored ChatML prefix matches the prompt),
  forwards the request upstream, and returns diagnostic headers:
  `X-KV-RAG-Cartridge`, `X-KV-RAG-Stage`, `X-KV-RAG-Score`, `X-KV-RAG-Restore-Ms`.
  Use `--no-inject` for a pure passthrough.

## Repository layout

```
kv-rag/
├─ start_flint_kv.ps1      # starts llama-server on 127.0.0.1:8082 with --slot-save-path cartridges/
├─ kv_rag.py               # CLI: build / list / search / ask / serve / erase
├─ facts/                  # your facts, one topic per UTF-8 .txt file
│  ├─ ru_words.txt         # 23 Russian colloquial words (пузо, кринж, база, имба, ...)
│  ├─ hardware_pc.txt      # test bench: i9-11900, B560M-A, 32 GB DDR4-3200, 2x GTX 1060 6GB
│  └─ llm_kv.txt           # notes on KV-cache, RoPE, CacheBlend, Engram/PLE
├─ cartridges/
│  ├─ index.json           # lightweight search index (always committed)
│  ├─ embeddings.json      # optional embeddings (only with --embed-url)
│  └─ *.bin                # KV slot files, machine/model specific (git-ignored)
├─ .gitignore
├─ LICENSE                 # MIT
└─ README.md
```

## Quick start

### 1. Start llama-server

In a separate PowerShell window:

```powershell
.\start_flint_kv.ps1
```

The script launches `llama-server` on `http://127.0.0.1:8082` (single slot `-np 1`,
`--slot-save-path cartridges`, `-fa on -ctk q4_0 -ctv q4_0`). Wait until `http://127.0.0.1:8082/health`
responds. Cartridges must be built with the same model and the same KV flags.

### 2. Build the index and cartridges

Index only (no server needed):

```powershell
python kv_rag.py build --index-only
```

Full build: for every `facts/*.txt` the system prefix is prefilled (`n_predict: 0`, `cache_prompt: true`)
and the slot is saved to `cartridges/<name>.bin`:

```powershell
python kv_rag.py build
```

Optional: build embeddings for hybrid / semantic routing (needs an OpenAI-compatible embeddings server,
for example another llama-server or any local embedding API):

```powershell
python kv_rag.py build --embed-url http://127.0.0.1:8080/v1
python kv_rag.py build --index-only --embed-url http://127.0.0.1:8080/v1   # only embeddings + index
```

`--embed-url` accepts a base URL, `.../v1`, or the full `.../v1/embeddings`; `KV_RAG_EMBED_URL` overrides
the default. Without it, everything works on pure BM25.

Inspect without a server:

```powershell
python kv_rag.py list
python kv_rag.py search "что такое пузо"
python kv_rag.py search "какая видеокарта стоит в компе"
python kv_rag.py search "что такое пузо" --embed-url http://127.0.0.1:8080/v1
```

### 3. Ask a question

```powershell
python kv_rag.py ask "Что такое пузо?"
python kv_rag.py ask "Что такое пузо?" --compare --no-think
python kv_rag.py ask "Что такое CacheBlend?" --cartridge llm_kv
python kv_rag.py ask "Что такое кринж?" --embed-url http://127.0.0.1:8080/v1
```

`ask` uses the same cascade router and prints its decision, e.g. `Маршрут: [fast] BM25=10.247 (отрыв 5.92)`,
`[semantic] cosine=...`, `[manual]` with `--cartridge`, or `[fallback]` with a warning when the router
is not confident (then BM25 top-1 is used for the answer, or the first cartridge if there are no hits).
`--compare` answers once without a cartridge (slot erased, full prefill) and once with the cartridge,
then compares `prompt_n`, `prompt_ms`, `restore_ms`.

### 4. Serve for OpenCode (OpenAI-compatible proxy)

```powershell
python kv_rag.py serve --port 8090 --upstream http://127.0.0.1:8082
# semantic stage enabled:
python kv_rag.py serve --port 8090 --upstream http://127.0.0.1:8082 --embed-url http://127.0.0.1:8080/v1
# tune thresholds / disable fact injection:
python kv_rag.py serve --port 8090 --min-score 6 --fast-threshold 8 --fast-margin 2 --no-inject
```

Point OpenCode at the proxy (any model name is forwarded to upstream):

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "kv-rag": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "kv-rag proxy",
      "options": { "baseURL": "http://127.0.0.1:8090/v1" },
      "models": { "flint-1.1": { "name": "Flint 1.1 (KV-RAG)" } }
    }
  }
}
```

Manual checks:

```powershell
curl http://127.0.0.1:8090/health
curl http://127.0.0.1:8090/v1/models
curl http://127.0.0.1:8090/v1/chat/completions -H "Content-Type: application/json" -d "{\"messages\":[{\"role\":\"user\",\"content\":\"Что такое пузо?\"}]}"
```

Proxy behaviour in short:

- `--min-score` is applied to the scale of the stage that fired: BM25 `4.0`, cosine `0.35`.
  Below the threshold the cartridge is neither restored nor injected; the request is forwarded as-is
  with `X-KV-RAG-Stage: none`.
- A repeated request for the cartridge already restored in slot 0 skips restore (`X-KV-RAG-Restore-Ms: 0.0`,
  log says «уже в слоте»). A request served without a cartridge invalidates the slot state.
- The slot is serialized: restore + forward (including SSE streaming) hold a lock, because reaching a
  single slot (`-np 1`).
- If `index.json` changes on disk it is reloaded automatically; `embeddings.json` is read on each semantic call.
- Missing `.bin` or failed restore → logged, forwarded without a cartridge.
- `/health` probes upstream `/health` (2 s timeout) and returns `status: ok | degraded`.
- Console log lines show stage, cartridge, score, `restore_ms` and HTTP status, e.g.:

```
[22:26:54] [fast] ru_words BM25=10.25 (отрыв 5.92) restore_ms=46.6 | inject=true | stream=false -> HTTP 200
[22:26:54] [fast] ru_words BM25=10.25 (отрыв 5.92) restore_ms=0.0 (уже в слоте) | inject=true | stream=false -> HTTP 200
[22:26:54] [fast] hardware_pc BM25=15.17 (отрыв 10.98) restore_ms=46.0 | inject=true | stream=true -> HTTP 200
[22:26:54] [semantic] ru_words cosine=1.000 (BM25=0.16) restore_ms=45.2 | inject=true | stream=false -> HTTP 200
[22:26:54] [none] картридж не выбран: cosine 0.000 ниже --min-score 0.35 (BM25 был не уверен) | stream=false -> HTTP 200
```

## Measured results

Environment: Flint 1.1 UD-IQ3_XXS, 2x GTX 1060 6GB, Intel i9-11900, context 131072,
single slot (`-np 1`), `-fa on -ctk q4_0 -ctv q4_0`.

Cartridge sizes:

| Cartridge | Facts | KV tokens | `.bin` size |
|---|---|---:|---:|
| `hardware_pc.bin` | 170 words | 390 | 17.9 MB |
| `llm_kv.bin` | 321 words | 750 | 25.5 MB |
| `ru_words.bin` | 435 words | 1114 | 30.0 MB |

`python kv_rag.py ask "Что такое пузо?" --compare --no-think`:

| Metric | Without cartridge | With `ru_words.bin` |
|---|---:|---:|
| `restore_ms` | — | 31.8 |
| `prompt_n` | 1142 | 28 |
| `prompt_ms` | 4556.0 | 374.1 |
| `total_ms` | 8143.5 | 3945.2 |
| generation speed | 19.91 tok/s | 20.20 tok/s |

Prefill is **12.2x faster**; prefill savings (~4.2 s) far outweigh the ~32 ms restore.

Lexical scores for `search "что такое пузо"`: `ru_words` 10.2472, `llm_kv` 4.3320, `hardware_pc` 0.3780
(fast stage: 10.2472 >= 8.0 with margin 5.915 >= 2.0, so no embedding call is made).
`search "какая видеокарта стоит в компе"`: `hardware_pc` 15.1679, `ru_words` 4.1869, `llm_kv` 2.5471.

## Adding your own facts

1. Create `facts/my_topic.txt` in UTF-8. Use plain factual sentences and repeat the key terms, names
   and numbers that are likely to appear in questions.
2. Rebuild (the server must be running):

   ```powershell
   python kv_rag.py build
   ```

   A new cartridge is built in the same process and with the same model as the others. Changed files
   get their `.bin` rebuilt; unchanged files keep their KV metadata in `index.json`.
3. Check routing: `python kv_rag.py search "question about the new topic"` — `my_topic` should be on top.
4. Ask: `python kv_rag.py ask "question about the new topic" --compare`.

Removed `.txt` files disappear from the index on the next `build`; delete the stale `.bin` manually.
`list` flags stale cartridges (`.bin устарел` / `facts изменены — пересоберите build`).

## CLI reference

| Command | Purpose | Key flags |
|---|---|---|
| `build` | Build `index.json`, `.bin` cartridges, optional `embeddings.json` | `--index-only`, `--embed-url URL`, `--url URL` |
| `list` | Show cartridges, `.bin` size, KV tokens, embeddings status | — |
| `search QUERY` | Top-3 by BM25, or hybrid with embeddings (no server) | `--embed-url URL` |
| `ask QUESTION` | Route → restore → ask via `/completion` | `--cartridge NAME`, `--compare`, `--max-tokens N`, `--no-think`, `--embed-url URL`, `--fast-threshold N`, `--fast-margin N`, `--min-score N`, `--url URL` |
| `serve` | OpenAI-compatible proxy | `--port 8090`, `--host 127.0.0.1`, `--upstream URL`, `--embed-url URL`, `--fast-threshold N`, `--fast-margin N`, `--min-score N`, `--no-inject` |
| `erase` | Erase slot 0 (`POST /slots/0?action=erase`) | `--url URL` |

Every command has `--help` with examples. `KV_RAG_URL` sets the default llama-server URL,
`KV_RAG_EMBED_URL` sets the default embeddings URL.

## Limitations

- **Position-dependent KV (RoPE).** A cartridge is a KV-cache of the exact system prefix starting at
  token 0. It is valid only for the same model, the same tokenizer/chat template, and the same
  llama-server KV flags (`-c`, `-fa`, `-ctk`, `-ctv`). Change any of them — rebuild the cartridges.
- **One cartridge per slot.** With `-np 1` there is a single slot 0, so requests are serialized and
  switching cartridges requires a restore (tens of milliseconds per tens of MB). This is neither
  concurrent multi-cartridge batching nor CacheBlend-style blending of several prefixes.
- **Injection must match the built prefix.** The proxy prepends exactly `facts.strip() + "\n"` to the
  system message; if facts change, rebuild the cartridge. Without facts in the prompt the restored KV
  cannot be reused (`--no-inject` is a plain passthrough and resets slot state).
- **Cartridges are not portable.** `.bin` files depend on the model file and llama-server build; they
  are listed in `.gitignore`. `index.json` is portable.
- **Embeddings are optional.** Semantic routing and hybrid search only work with an external
  OpenAI-compatible embeddings server and a prebuilt `embeddings.json` (same model as the index).
- A `build` overwrite re-prefills the slot; `ask`/`serve` rely on llama-server prefix caching
  (`cache_prompt: true`).

---

## Кратко по-русски

**Идея.** Каждый файл фактов из `facts/` один раз прогоняется через llama-server, и его KV-кэш
сохраняется в `cartridges/<name>.bin` («картридж»). При вопросе прокси или CLI выбирает нужный
картридж, восстанавливает его в слот 0 (`/slots/0?action=restore`) и шлёт запрос с готовым
префиксом — модель не пересчитывает факты (в замерах префил быстрее в 12.2 раза: 4556 → 374 мс
при restore 31.8 мс).

**Быстрый старт.** `.\start_flint_kv.ps1` → `python kv_rag.py build` → `python kv_rag.py list` /
`search "…"` → `python kv_rag.py ask "Что такое пузо?" --compare --no-think` →
`python kv_rag.py serve --port 8090 --upstream http://127.0.0.1:8082`; в OpenCode прописать
`baseURL: http://127.0.0.1:8090/v1`. Опционально: `--embed-url http://127.0.0.1:8080/v1` в `build`,
`search`, `ask`, `serve` — тогда работают гибридный поиск (0.5 BM25 + 0.5 cosine), семантический
этап роутера (`cartridges/embeddings.json`) и этап `[semantic]` при неуверенном BM25.

**Роутер.** Этап 1 `[fast]`: BM25 топ-1 >= 8.0 и отрыв от топ-2 >= 2.0 — эмбеддинги не вызываются.
Иначе при `--embed-url` — этап 2 `[semantic]`: cosine >= 0.35. Ниже `--min-score` (BM25 4.0 /
cosine 0.35) картридж не подставляется (`[none]`). Заголовки ответа: `X-KV-RAG-Cartridge`,
`X-KV-RAG-Stage`, `X-KV-RAG-Score`, `X-KV-RAG-Restore-Ms`; лог показывает этап, картридж, скор,
`restore_ms` и статус.

**Ограничения.** RoPE: картридж валиден только для той же модели, чат-шаблона и флагов KV-кэша;
слот один (`-np 1`) — запросы сериализуются, один картридж на слот; для переиспользования KV прокси
дописывает факты в начало system-сообщения (точное совпадение с собранным префиксом);
`.bin` не переносятся между машинами и моделями и исключены через `.gitignore`; индекс `index.json`
переносим, эмбеддинги опциональны.

**Лицензия:** MIT (см. `LICENSE`).
