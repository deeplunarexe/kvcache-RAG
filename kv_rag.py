#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Precomputed KV-Cache RAG для локального llama-server.exe (только stdlib Python 3.10+).

Картридж — заранее посчитанный KV-кэш системного блока с фактами.
  python kv_rag.py build [--index-only] [--embed-url URL]
  python kv_rag.py list
  python kv_rag.py search "вопрос" [--embed-url URL]
  python kv_rag.py ask "вопрос" [--cartridge NAME] [--compare] [--max-tokens 256] [--no-think]
  python kv_rag.py serve [--port 8090] [--upstream http://127.0.0.1:8082]
  python kv_rag.py erase
"""

from __future__ import annotations

import argparse
import datetime as _dt
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

BASE_DIR = Path(__file__).resolve().parent
FACTS_DIR = BASE_DIR / "facts"
CART_DIR = BASE_DIR / "cartridges"
INDEX_PATH = CART_DIR / "index.json"
EMB_PATH = CART_DIR / "embeddings.json"
DEFAULT_URL = "http://127.0.0.1:8082"
INDEX_VERSION = 1
SLOT_ID = 0
BM25_K1 = 1.5
BM25_B = 0.75
NGRAM_WEIGHT = 0.3
NGRAM_MIN = 3
NGRAM_MAX = 4
HTTP_TIMEOUT = 900
EMBED_MODEL = "kv-rag"
EMBED_TIMEOUT = 180
DEFAULT_FAST_THRESHOLD = 8.0
DEFAULT_FAST_MARGIN = 2.0
DEFAULT_MIN_SCORE_BM25 = 4.0
DEFAULT_MIN_SCORE_SEMANTIC = 0.35
HYBRID_BM25_WEIGHT = 0.5
PROXY_TIMEOUT = 600
PROXY_MAX_BODY = 32 * 1024 * 1024

IM_START = "<|im_start|>"
IM_END = "<|im_end|>"
THINK_OPEN = "<" + "think>"
THINK_CLOSE = "</" + "think>"


class RagError(RuntimeError):
    """Ошибка, которую нужно показать пользователю без traceback."""


class ServerUnreachable(RagError):
    """llama-server недоступен (нет соединения)."""


def eprint(*args, **kwargs):
    print(*args, file=sys.stderr, **kwargs)


def ensure_console_encoding() -> None:
    """Не падать на Windows при печати кириллицы в перенаправленный stdout."""
    for stream in (sys.stdout, sys.stderr):
        enc = (getattr(stream, "encoding", "") or "").lower().replace("-", "")
        try:
            if enc in ("ascii", "cp1252", "latin1", "cp437"):
                stream.reconfigure(encoding="utf-8", errors="replace")
            else:
                stream.reconfigure(errors="replace")
        except (AttributeError, ValueError, OSError):
            pass


def now_iso() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def rel(path: Path) -> str:
    try:
        return str(path.relative_to(BASE_DIR))
    except ValueError:
        return str(path)


def human_size(n: int | None) -> str:
    if n is None:
        return "нет"
    if n < 1024:
        return f"{n} Б"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} КБ"
    if n < 1024 ** 3:
        return f"{n / 1024 ** 2:.1f} МБ"
    return f"{n / 1024 ** 3:.2f} ГБ"


# ---------------------------------------------------------------------------
# Текст и поисковый индекс (слова + символьные n-граммы 3..4, BM25)
# ---------------------------------------------------------------------------

WORD_RE = re.compile(r"[0-9a-zа-я]+", re.IGNORECASE)


def normalize_text(text: str) -> str:
    return text.lower().replace("ё", "е")


def extract_features(text: str) -> dict[str, float]:
    """Слова (w:) с весом 1.0 и символьные n-граммы 3..4 (c:) с весом NGRAM_WEIGHT.

    Символьные n-граммы по слову с границами ^...$ дают устойчивость к падежам
    и опечаткам: «видеокарта» ~ «видеокарты», «пузо» ~ «пузом», «комп» ~ «компе».
    """
    feats: dict[str, float] = {}
    for word in WORD_RE.findall(normalize_text(text)):
        key = "w:" + word
        feats[key] = round(feats.get(key, 0.0) + 1.0, 4)
        padded = "^" + word + "$"
        for n in range(NGRAM_MIN, NGRAM_MAX + 1):
            if len(padded) < n:
                continue
            for i in range(len(padded) - n + 1):
                g = "c:" + padded[i:i + n]
                feats[g] = round(feats.get(g, 0.0) + NGRAM_WEIGHT, 4)
    return feats


def doc_length(features: dict[str, float]) -> float:
    return round(sum(features.values()), 4)


def preview_lines(text: str, max_lines: int = 2, width: int = 76) -> str:
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    parts = []
    for ln in lines[:max_lines]:
        if len(ln) > width:
            ln = ln[: width - 1].rstrip() + "…"
        parts.append(ln)
    return " / ".join(parts) if parts else "(пусто)"


def facts_files() -> list[Path]:
    if not FACTS_DIR.is_dir():
        return []
    return sorted(p for p in FACTS_DIR.glob("*.txt") if p.is_file())


def read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8-sig")
    except UnicodeDecodeError as exc:
        raise RagError(f"Файл {path} не в UTF-8: {exc}") from exc
    except OSError as exc:
        raise RagError(f"Не удалось прочитать {path}: {exc}") from exc


def bin_path_for(name: str) -> Path:
    return CART_DIR / f"{name}.bin"


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _previous_docs() -> dict[str, dict]:
    """Документы из уже существующего индекса (для сохранения KV-метаданных)."""
    try:
        prev = load_index(required=False)
    except RagError:
        return {}
    if not prev:
        return {}
    return {
        str(d.get("name")): d
        for d in prev.get("docs", [])
        if isinstance(d, dict) and d.get("name") is not None
    }


def build_index_entries() -> list[dict]:
    files = facts_files()
    if not files:
        raise RagError(f"В папке {FACTS_DIR} нет ни одного *.txt файла с фактами.")
    prev_by_name = _previous_docs()
    docs: list[dict] = []
    for path in files:
        text = read_text(path)
        text_sha = sha256_text(text)
        feats = extract_features(text)
        bin_path = bin_path_for(path.stem)
        bin_size = bin_path.stat().st_size if bin_path.is_file() else None
        prev = prev_by_name.get(path.stem) or {}
        # .bin актуален, если он есть и facts не менялись с момента сборки KV.
        # legacy-индекс (без kv_text_sha256) считаем валидным, если built_kv=True.
        has_kv_marker = "kv_text_sha256" in prev
        kv_valid = (
            bool(prev.get("built_kv"))
            and bin_size is not None
            and (not has_kv_marker or prev.get("kv_text_sha256") == text_sha)
        )
        first_line = next((ln.strip() for ln in text.splitlines() if ln.strip()), "")
        docs.append({
            "name": path.stem,
            "file": f"facts/{path.name}",
            "title": first_line[:120],
            "chars": len(text),
            "words": len(WORD_RE.findall(text)),
            "text_sha256": text_sha,
            "dl": doc_length(feats),
            "preview": preview_lines(text),
            "bin": f"{path.stem}.bin",
            "bin_size": bin_size,
            "built_kv": kv_valid,
            "kv_built_at": prev.get("kv_built_at") if kv_valid else None,
            "kv_prompt_tokens": prev.get("kv_prompt_tokens") if kv_valid else None,
            "kv_text_sha256": (prev.get("kv_text_sha256") or text_sha) if kv_valid else None,
            "features": feats,
        })
    return docs


def save_index(docs: list[dict]) -> None:
    CART_DIR.mkdir(parents=True, exist_ok=True)
    index = {
        "version": INDEX_VERSION,
        "built_at": now_iso(),
        "facts_dir": "facts",
        "params": {
            "bm25_k1": BM25_K1,
            "bm25_b": BM25_B,
            "ngram_weight": NGRAM_WEIGHT,
            "ngram_min": NGRAM_MIN,
            "ngram_max": NGRAM_MAX,
        },
        "docs": docs,
    }
    payload = json.dumps(index, ensure_ascii=False, separators=(",", ":"))
    INDEX_PATH.write_text(payload, encoding="utf-8")


def load_index(required: bool = True) -> dict | None:
    if not INDEX_PATH.is_file():
        if required:
            raise RagError(
                f"Индекс не найден: {rel(INDEX_PATH)}. "
                "Сначала выполните: python kv_rag.py build --index-only"
            )
        return None
    try:
        index = json.loads(INDEX_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError) as exc:
        raise RagError(f"Не удалось прочитать индекс {rel(INDEX_PATH)}: {exc}") from exc
    if not isinstance(index, dict) or not isinstance(index.get("docs"), list):
        raise RagError(f"Повреждённый формат индекса: {rel(INDEX_PATH)}")
    return index


def search_index(index: dict, query: str, top_k: int = 3) -> list[dict]:
    """BM25 по словам и символьным n-граммам. Чистая функция, без сети."""
    docs = index.get("docs") or []
    if not docs:
        return []
    q_feats = extract_features(query)
    if not q_feats:
        return []
    params = index.get("params") or {}
    k1 = float(params.get("bm25_k1", BM25_K1))
    b = float(params.get("bm25_b", BM25_B))
    n_docs = len(docs)
    avgdl = sum(float(d.get("dl", 0.0)) for d in docs) / n_docs
    if avgdl <= 0:
        avgdl = 1.0
    # IDF (BM25+ вариант, всегда положительный) для признаков запроса
    idf: dict[str, float] = {}
    for feat in q_feats:
        df = sum(1 for d in docs if feat in (d.get("features") or {}))
        if df > 0:
            idf[feat] = math.log(1.0 + (n_docs - df + 0.5) / (df + 0.5))
    results: list[dict] = []
    for doc in docs:
        feats = doc.get("features") or {}
        dl = float(doc.get("dl", 0.0)) or 1.0
        score = 0.0
        hits: list[tuple[float, str]] = []
        for feat, feat_idf in idf.items():
            tf = float(feats.get(feat, 0.0))
            if tf <= 0:
                continue
            denom = tf + k1 * (1.0 - b + b * dl / avgdl)
            contrib = feat_idf * (tf * (k1 + 1.0) / denom)
            score += contrib
            hits.append((contrib, feat))
        hits.sort(key=lambda x: (-x[0], x[1]))
        results.append({
            "name": str(doc.get("name", "?")),
            "score": score,
            "doc": doc,
            "hits": hits[:6],
        })
    results.sort(key=lambda r: (-r["score"], r["name"]))
    return results[: max(1, top_k)]


# ---------------------------------------------------------------------------
# Эмбеддинги (опционально) и каскадный роутер картриджей
# ---------------------------------------------------------------------------

def resolve_embed_url(url: str | None) -> str | None:
    """Привести --embed-url к полному URL /v1/embeddings.

    Принимает базу (http://host:port), .../v1 или полный .../embeddings.
    """
    if not url or not str(url).strip():
        return None
    u = str(url).strip().rstrip("/")
    parts = urlsplit(u)
    if not parts.scheme or not parts.netloc:
        raise RagError(
            f"Некорректный --embed-url: {url!r} (пример: http://127.0.0.1:8080/v1)"
        )
    path = parts.path.rstrip("/")
    if path.endswith("/embeddings"):
        return u
    if path.endswith("/v1"):
        return u + "/embeddings"
    return u + "/v1/embeddings"


def embed_texts(embed_url: str, texts: list[str], timeout: float = EMBED_TIMEOUT) -> list[list[float]]:
    """POST /v1/embeddings (OpenAI-совместимый) -> список векторов в порядке texts."""
    url = resolve_embed_url(embed_url)
    payload = {"model": EMBED_MODEL, "input": list(texts)}
    req = urllib.request.Request(
        url,
        data=json.dumps(payload, ensure_ascii=False).encode("utf-8"),
        method="POST",
        headers={
            "Content-Type": "application/json; charset=utf-8",
            "Accept": "application/json",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raw_err = exc.read().decode("utf-8", errors="replace")
        detail = raw_err.strip()
        try:
            detail = _api_error_text(json.loads(raw_err), detail)
        except (ValueError, TypeError):
            pass
        detail = (detail[:500] if detail else str(exc.reason or "")).strip()
        raise RagError(
            f"Сервер эмбеддингов вернул HTTP {exc.code} на POST {url}: {detail}"
        ) from exc
    except urllib.error.URLError as exc:
        raise RagError(
            f"Нет соединения с сервером эмбеддингов ({url}): {exc.reason}"
        ) from exc
    except (TimeoutError, OSError) as exc:
        raise RagError(f"Сетевая ошибка или таймаут при запросе эмбеддингов {url}: {exc}") from exc
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RagError(f"Сервер эмбеддингов вернул не-JSON на POST {url}: {raw[:200]!r}") from exc
    data = obj.get("data") if isinstance(obj, dict) else None
    if not isinstance(data, list) or not data:
        raise RagError(f"Сервер эмбеддингов вернул неожиданный ответ (нет data): {raw[:200]!r}")
    try:
        ordered = sorted(data, key=lambda item: int(item.get("index", 0)))
        vectors = [[float(x) for x in item["embedding"]] for item in ordered]
    except (KeyError, TypeError, ValueError) as exc:
        raise RagError(f"Не удалось разобрать векторы в ответе сервера эмбеддингов: {exc}") from exc
    if len(vectors) != len(texts):
        raise RagError(
            f"Сервер эмбеддингов вернул {len(vectors)} векторов на {len(texts)} текстов."
        )
    return vectors


def save_embeddings(docs: dict[str, dict]) -> dict:
    CART_DIR.mkdir(parents=True, exist_ok=True)
    dim = len(next(iter(docs.values()))["vector"]) if docs else 0
    obj = {
        "version": 1,
        "model": EMBED_MODEL,
        "dim": dim,
        "built_at": now_iso(),
        "docs": docs,
    }
    EMB_PATH.write_text(
        json.dumps(obj, ensure_ascii=False, separators=(",", ":")), encoding="utf-8"
    )
    return obj


def load_embeddings() -> dict | None:
    if not EMB_PATH.is_file():
        return None
    try:
        obj = json.loads(EMB_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError, UnicodeDecodeError):
        return None
    if not isinstance(obj, dict) or not isinstance(obj.get("docs"), dict):
        return None
    return obj


def build_embeddings(docs: list[dict], embed_url: str) -> dict:
    """Построить cartridges/embeddings.json по facts/*.txt. Нужен сервер эмбеддингов."""
    url = resolve_embed_url(embed_url)
    if not docs:
        raise RagError("Индекс пуст: нечего векторизовать.")
    names: list[str] = []
    texts: list[str] = []
    for doc in docs:
        name = str(doc.get("name"))
        path = BASE_DIR / str(doc.get("file") or f"facts/{name}.txt")
        if not path.is_file():
            raise RagError(f"Файл фактов не найден: {rel(path)}")
        names.append(name)
        texts.append(read_text(path))
    vectors: list[list[float]] = []
    batch = 32
    for i in range(0, len(texts), batch):
        vectors.extend(embed_texts(url, texts[i:i + batch]))
    emb_docs: dict[str, dict] = {}
    dims: set[int] = set()
    for name, text, vec in zip(names, texts, vectors):
        if not vec:
            raise RagError(f"Пустой вектор эмбеддинга для {name}.")
        dims.add(len(vec))
        emb_docs[name] = {
            "sha256": sha256_text(text),
            "vector": [round(float(x), 6) for x in vec],
        }
    if len(dims) != 1:
        raise RagError(f"Векторы разной размерности: {sorted(dims)}")
    return save_embeddings(emb_docs)


def cosine_similarity(a: list[float], b: list[float]) -> float:
    if not a or not b or len(a) != len(b):
        return 0.0
    dot = 0.0
    na = 0.0
    nb = 0.0
    for x, y in zip(a, b):
        dot += x * y
        na += x * x
        nb += y * y
    if na <= 0.0 or nb <= 0.0:
        return 0.0
    return dot / math.sqrt(na * nb)


def semantic_scores(
    index: dict, embeddings: dict, embed_url: str, query: str, top_k: int = 3
) -> list[dict]:
    """Cosine similarity между эмбеддингом запроса и векторами картриджей."""
    url = resolve_embed_url(embed_url)
    qvec = embed_texts(url, [query])[0]
    emb_docs = embeddings.get("docs") or {}
    dim = len(qvec)
    results: list[dict] = []
    for doc in index.get("docs") or []:
        name = str(doc.get("name", "?"))
        entry = emb_docs.get(name)
        if not isinstance(entry, dict):
            continue
        vec = entry.get("vector")
        if not isinstance(vec, list) or len(vec) != dim:
            continue
        results.append({
            "name": name,
            "score": cosine_similarity(qvec, vec),
            "doc": doc,
        })
    results.sort(key=lambda r: (-r["score"], r["name"]))
    return results[: max(1, top_k)]


def hybrid_scores(
    index: dict, embeddings: dict, embed_url: str, query: str, top_k: int = 3
) -> list[dict]:
    """Гибридный рейтинг: 0.5 * нормированный BM25 + 0.5 * max(cosine, 0)."""
    n_docs = max(1, len(index.get("docs") or []))
    bm25 = search_index(index, query, top_k=n_docs)
    sem = semantic_scores(index, embeddings, embed_url, query, top_k=n_docs)
    max_bm25 = max((float(r["score"]) for r in bm25), default=0.0)
    bm_by_name = {r["name"]: r for r in bm25}
    sem_by_name = {r["name"]: r for r in sem}
    names = list(dict.fromkeys(list(bm_by_name.keys()) + [r["name"] for r in sem]))
    merged: list[dict] = []
    for name in names:
        b = bm_by_name.get(name)
        s = sem_by_name.get(name)
        bm = float(b["score"]) if b else 0.0
        cos = float(s["score"]) if s else 0.0
        bm_norm = (bm / max_bm25) if max_bm25 > 0.0 else 0.0
        score = HYBRID_BM25_WEIGHT * bm_norm + (1.0 - HYBRID_BM25_WEIGHT) * max(cos, 0.0)
        doc = (b["doc"] if b else None) or (s["doc"] if s else None)
        merged.append({
            "name": name,
            "score": score,
            "bm25": bm,
            "cosine": cos,
            "doc": doc,
            "hits": b["hits"] if b else [],
        })
    merged.sort(key=lambda r: (-r["score"], r["name"]))
    return merged[: max(1, top_k)]


def route_cartridge(
    index: dict,
    query: str,
    embed_url: str | None = None,
    fast_threshold: float = DEFAULT_FAST_THRESHOLD,
    fast_margin: float = DEFAULT_FAST_MARGIN,
    min_score: float | None = None,
    warn=None,
) -> dict:
    """Каскадный выбор картриджа.

    Этап 1 [fast]: BM25 + char n-граммы; если топ-1 >= fast_threshold и
    отрыв от топ-2 >= fast_margin — картридж выбран без вызова эмбеддингов.
    Этап 2 [semantic]: иначе, если задан embed_url, cosine по embeddings.json.
    min_score применяется к шкале сработавшего этапа
    (BM25 по умолчанию 4.0, cosine по умолчанию 0.35).
    """
    docs = index.get("docs") or []
    out: dict = {
        "selected": False,
        "doc": None,
        "name": None,
        "stage": "none",
        "score": 0.0,
        "bm25": 0.0,
        "margin": 0.0,
        "cosine": None,
        "reason": "",
        "results": [],
        "semantic_results": [],
    }
    if not docs:
        out["reason"] = "индекс пуст"
        return out
    bm25 = search_index(index, query, top_k=max(1, len(docs)))
    out["results"] = bm25
    top = bm25[0] if bm25 else None
    bm_score = float(top["score"]) if top else 0.0
    second = float(bm25[1]["score"]) if len(bm25) > 1 else 0.0
    margin = bm_score - second
    out["bm25"] = bm_score
    out["margin"] = margin
    bm_cutoff = DEFAULT_MIN_SCORE_BM25 if min_score is None else float(min_score)

    if top and bm_score >= fast_threshold and margin >= fast_margin:
        if bm_score < bm_cutoff:
            out["reason"] = f"BM25 {bm_score:.2f} ниже --min-score {bm_cutoff:g}"
            return out
        out.update(
            selected=True,
            doc=top["doc"],
            name=top["name"],
            stage="fast",
            score=bm_score,
            reason=f"BM25 {bm_score:.2f}>={fast_threshold:g}, отрыв {margin:.2f}>={fast_margin:g}",
        )
        return out

    if not embed_url:
        out["reason"] = (
            f"BM25 не уверен (score={bm_score:.2f}, отрыв={margin:.2f}); --embed-url не задан"
        )
        return out

    embeddings = load_embeddings()
    if embeddings is None:
        msg = (
            f"{rel(EMB_PATH)} не найден или повреждён — выполните: "
            "python kv_rag.py build --embed-url URL"
        )
        if warn:
            warn(msg)
        out["reason"] = "нет embeddings.json"
        return out
    try:
        sem = semantic_scores(index, embeddings, embed_url, query, top_k=max(1, len(docs)))
    except RagError as exc:
        if warn:
            warn(f"Семантический этап недоступен: {exc}")
        out["reason"] = f"ошибка эмбеддингов: {exc}"
        return out
    out["semantic_results"] = sem
    if not sem:
        out["reason"] = "в embeddings.json нет векторов для документов индекса (пересоберите: build --embed-url URL)"
        return out
    best = sem[0]
    cos = float(best["score"])
    out["cosine"] = cos
    sem_cutoff = DEFAULT_MIN_SCORE_SEMANTIC if min_score is None else float(min_score)
    if cos < sem_cutoff:
        out["reason"] = f"cosine {cos:.3f} ниже --min-score {sem_cutoff:g} (BM25 был не уверен)"
        return out
    bm_by_name = {r["name"]: r for r in bm25}
    bm_for_best = float(bm_by_name[best["name"]]["score"]) if best["name"] in bm_by_name else 0.0
    out.update(
        selected=True,
        doc=best["doc"],
        name=best["name"],
        stage="semantic",
        score=cos,
        bm25=bm_for_best,
        reason=(
            f"BM25 не уверен (score={bm_score:.2f}, отрыв={margin:.2f}) -> "
            f"cosine {cos:.3f}>={sem_cutoff:g}"
        ),
    )
    return out


# ---------------------------------------------------------------------------
# HTTP-клиент llama-server
# ---------------------------------------------------------------------------

def normalize_url(url: str | None) -> str:
    return (url or DEFAULT_URL).strip().rstrip("/")


def resolve_url(args) -> str:
    return normalize_url(getattr(args, "url", None) or os.environ.get("KV_RAG_URL") or DEFAULT_URL)


def _api_error_text(obj, fallback: str) -> str:
    if isinstance(obj, dict):
        err = obj.get("error")
        if isinstance(err, dict):
            msg = err.get("message") or err.get("type")
            if msg:
                return str(msg)
        elif err:
            return str(err)
        msg = obj.get("message") or obj.get("status")
        if msg:
            return str(msg)
    return fallback


def http_json(
    base_url: str,
    method: str,
    path: str,
    payload: dict | None = None,
    timeout: float = HTTP_TIMEOUT,
) -> dict:
    url = base_url + path
    data = None
    headers = {"Accept": "application/json"}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        headers["Content-Type"] = "application/json; charset=utf-8"
    req = urllib.request.Request(url, data=data, method=method, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            raw = resp.read().decode("utf-8", errors="replace")
    except urllib.error.HTTPError as exc:
        raw_err = exc.read().decode("utf-8", errors="replace")
        detail = raw_err.strip()
        try:
            detail = _api_error_text(json.loads(raw_err), detail)
        except (ValueError, TypeError):
            pass
        detail = (detail[:500] if detail else str(exc.reason or "")).strip()
        raise RagError(f"llama-server вернул HTTP {exc.code} на {method} {path}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise ServerUnreachable(
            f"Нет соединения с llama-server ({base_url}): {exc.reason}. "
            "Запустите start_flint_kv.ps1 и дождитесь загрузки модели."
        ) from exc
    except (TimeoutError, OSError) as exc:
        raise RagError(f"Сетевая ошибка или таймаут при запросе {method} {path}: {exc}") from exc
    if not raw.strip():
        return {}
    try:
        obj = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RagError(f"llama-server вернул не-JSON на {method} {path}: {raw[:200]!r}") from exc
    if isinstance(obj, dict) and obj.get("error"):
        raise RagError(
            f"Ошибка llama-server на {method} {path}: {_api_error_text(obj, str(obj.get('error')))}"
        )
    return obj if isinstance(obj, dict) else {"data": obj}


def slot_erase(base_url: str) -> float:
    t0 = time.perf_counter()
    http_json(base_url, "POST", f"/slots/{SLOT_ID}?action=erase", {})
    return (time.perf_counter() - t0) * 1000.0


def slot_save(base_url: str, filename: str) -> dict:
    return http_json(
        base_url, "POST", f"/slots/{SLOT_ID}?action=save", {"filename": filename}, timeout=300
    )


def slot_restore(base_url: str, filename: str) -> tuple[dict, float]:
    t0 = time.perf_counter()
    resp = http_json(
        base_url, "POST", f"/slots/{SLOT_ID}?action=restore", {"filename": filename}, timeout=300
    )
    return resp, (time.perf_counter() - t0) * 1000.0


# ---------------------------------------------------------------------------
# ChatML, /completion, статистика
# ---------------------------------------------------------------------------

def system_prefix(content: str) -> str:
    return f"{IM_START}system\n{content.strip()}\n{IM_END}\n"


def chat_prompt(content: str, user_text: str) -> str:
    return (
        system_prefix(content)
        + f"{IM_START}user\n{user_text.strip()}\n{IM_END}\n{IM_START}assistant\n"
    )


def strip_thinking(text: str) -> str:
    t = text or ""
    t = re.sub(
        r"\s*" + re.escape(THINK_OPEN) + r".*?" + re.escape(THINK_CLOSE) + r"\s*",
        "\n",
        t,
        flags=re.S,
    )
    # Незакрытый  (модель упёрлась в лимит токенов) — отрезаем до конца.
    t = re.sub(re.escape(THINK_OPEN) + r".*$", "", t, flags=re.S)
    return t.strip()


def clean_answer(text: str) -> str:
    return strip_thinking(text or "").strip()


def run_completion(base_url: str, prompt: str, max_tokens: int, timeout: float = HTTP_TIMEOUT) -> dict:
    payload = {
        "prompt": prompt,
        "n_predict": int(max_tokens),
        "cache_prompt": True,
        "id_slot": SLOT_ID,
        "stop": [IM_END, IM_START],
        "stream": False,
    }
    t0 = time.perf_counter()
    resp = http_json(base_url, "POST", "/completion", payload, timeout=timeout)
    wall_ms = (time.perf_counter() - t0) * 1000.0
    if not isinstance(resp.get("content"), str):
        resp["content"] = ""
    resp["_wall_ms"] = wall_ms
    return resp


def extract_stats(resp: dict) -> dict:
    timings = resp.get("timings") if isinstance(resp.get("timings"), dict) else {}
    prompt_n = timings.get("prompt_n", resp.get("tokens_evaluated", 0))
    prompt_ms = timings.get("prompt_ms", 0.0)
    predicted_n = timings.get("predicted_n", resp.get("tokens_predicted", 0))
    predicted_ms = timings.get("predicted_ms", 0.0)
    pps = timings.get("predicted_per_second")
    if pps is None:
        pps = (float(predicted_n) / (float(predicted_ms) / 1000.0)) if float(predicted_ms or 0) else 0.0
    total_ms = resp.get("_wall_ms")
    if total_ms is None:
        total_ms = float(prompt_ms or 0.0) + float(predicted_ms or 0.0)
    return {
        "prompt_n": int(prompt_n or 0),
        "prompt_ms": float(prompt_ms or 0.0),
        "predicted_n": int(predicted_n or 0),
        "predicted_ms": float(predicted_ms or 0.0),
        "predicted_per_second": float(pps or 0.0),
        "total_ms": float(total_ms or 0.0),
    }


def format_stats(stats: dict, restore_ms: float | None = None) -> str:
    lines: list[str] = []
    if restore_ms is not None:
        lines.append(f"restore_ms: {restore_ms:.1f}")
    lines.append(f"prompt_n: {stats['prompt_n']}")
    lines.append(f"prompt_ms: {stats['prompt_ms']:.1f}")
    lines.append(f"predicted_n: {stats['predicted_n']}")
    lines.append(f"predicted_per_second: {stats['predicted_per_second']:.2f}")
    lines.append(f"total_ms: {stats['total_ms']:.1f}")
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Команды CLI
# ---------------------------------------------------------------------------

def _embeddings_step(docs: list[dict], embed_url: str | None) -> None:
    if not embed_url:
        return
    emb = build_embeddings(docs, embed_url)
    print(
        f"Эмбеддинги сохранены: {rel(EMB_PATH)} "
        f"({len(emb['docs'])} док., dim={emb['dim']}, model={emb['model']})"
    )


def cmd_build(args) -> int:
    base_url = resolve_url(args)
    embed_url = resolve_embed_url(getattr(args, "embed_url", None))
    CART_DIR.mkdir(parents=True, exist_ok=True)
    docs = build_index_entries()
    save_index(docs)
    total_feats = sum(len(d["features"]) for d in docs)
    print(f"Индекс сохранён: {rel(INDEX_PATH)} ({len(docs)} картриджа(ей), {total_feats} признаков)")
    if args.index_only:
        print("Режим --index-only: llama-server не вызывался, .bin-картриджи не собирались.")
        _embeddings_step(docs, embed_url)
        return 0

    print(f"Сервер: {base_url}")
    for doc in docs:
        name = doc["name"]
        text = read_text(BASE_DIR / doc["file"])
        prompt = system_prefix(text)
        # 1) Чистим слот, чтобы картридж содержал KV только этого системного префикса.
        slot_erase(base_url)
        # 2) Прогоняем префикс: n_predict=0 — только prefill, без генерации.
        resp = http_json(base_url, "POST", "/completion", {
            "prompt": prompt,
            "n_predict": 0,
            "cache_prompt": True,
            "id_slot": SLOT_ID,
            "stream": False,
        })
        timings = resp.get("timings") if isinstance(resp.get("timings"), dict) else {}
        n_tok = int(timings.get("prompt_n", resp.get("tokens_evaluated", 0)) or 0)
        p_ms = float(timings.get("prompt_ms", 0.0) or 0.0)
        # 3) Сохраняем готовый слот в cartridges/<name>.bin
        bin_name = doc["bin"]
        slot_save(base_url, bin_name)
        bin_path = bin_path_for(name)
        for _ in range(20):
            if bin_path.is_file():
                break
            time.sleep(0.1)
        if not bin_path.is_file():
            raise RagError(
                f"Слот сохранён, но файл не найден: {rel(bin_path)}. "
                "Проверьте, что llama-server запущен с --slot-save-path на папку cartridges."
            )
        doc["bin_size"] = bin_path.stat().st_size
        doc["built_kv"] = True
        doc["kv_built_at"] = now_iso()
        doc["kv_prompt_tokens"] = n_tok
        doc["kv_text_sha256"] = doc.get("text_sha256")
        save_index(docs)
        print(
            f"  [ok] {name}: префикс {n_tok} ток. за {p_ms:.0f} мс -> "
            f"{bin_name} ({human_size(doc['bin_size'])})"
        )
    slot_erase(base_url)
    print("Готово. Картриджи собраны и сохранены в cartridges/.")
    _embeddings_step(docs, embed_url)
    return 0


def cmd_list(args) -> int:
    files = facts_files()
    index = load_index(required=False)
    idx_by_name: dict[str, dict] = {}
    if index:
        idx_by_name = {
            str(d.get("name")): d for d in index.get("docs", []) if isinstance(d, dict)
        }
    if not files:
        print(f"Картриджей нет: папка {rel(FACTS_DIR)} пуста.")
        return 0
    print(f"Картриджи ({rel(FACTS_DIR)}/ -> {rel(CART_DIR)}/):")
    for i, path in enumerate(files, 1):
        text = read_text(path)
        text_sha = sha256_text(text)
        bin_path = bin_path_for(path.stem)
        meta = idx_by_name.get(path.stem, {})
        if bin_path.is_file():
            bin_str = f"{bin_path.name}, {human_size(bin_path.stat().st_size)}"
        else:
            bin_str = "нет .bin (не собран; выполните build)"
        notes: list[str] = []
        if meta.get("built_kv"):
            tok = meta.get("kv_prompt_tokens")
            notes.append(f"KV собран, {tok} ток." if tok else "KV собран")
        marker = meta.get("kv_text_sha256")
        if meta.get("built_kv") and marker and marker != text_sha:
            notes.append("facts изменены — пересоберите build")
        elif not meta.get("built_kv") and bin_path.is_file():
            notes.append(".bin устарел — пересоберите build")
        flag = f" [{'; '.join(notes)}]" if notes else ""
        print(f"{i}. {path.stem}")
        print(
            f"   файл: {rel(path)} ({len(text)} символов, "
            f"{len(WORD_RE.findall(text))} слов)"
        )
        print(f"   картридж: {bin_str}{flag}")
        print(f"   превью: {preview_lines(text)}")
    emb = load_embeddings()
    print()
    if emb:
        print(
            f"Эмбеддинги: {rel(EMB_PATH)} ({len(emb.get('docs') or {})} док., "
            f"dim={emb.get('dim')}, model={emb.get('model')}, built_at={emb.get('built_at')})"
        )
    else:
        print(f"Эмбеддинги: нет {rel(EMB_PATH)} (опционально: python kv_rag.py build --embed-url URL)")
    return 0


def cmd_search(args) -> int:
    index = load_index(required=True)
    query = (args.query or "").strip()
    if not query:
        raise RagError("Пустой запрос.")
    embed_url = resolve_embed_url(getattr(args, "embed_url", None))
    print(f"Запрос: {query}")
    if embed_url:
        embeddings = load_embeddings()
        if embeddings is None:
            raise RagError(
                f"Файл {rel(EMB_PATH)} не найден или повреждён. "
                "Соберите эмбеддинги: python kv_rag.py build --embed-url URL"
            )
        results = hybrid_scores(index, embeddings, embed_url, query, top_k=3)
        print("Режим: гибрид (BM25 + cosine)")
    else:
        results = search_index(index, query, top_k=3)
        print("Режим: BM25 + char n-граммы")
    if not results:
        print("Ничего не найдено.")
        return 0
    for rank, r in enumerate(results, 1):
        doc = r["doc"] or {}
        if doc.get("built_kv"):
            state = "KV собран"
        elif doc.get("bin_size"):
            state = ".bin есть"
        else:
            state = ".bin не собран"
        if embed_url:
            print(
                f"{rank}. {r['name']}  hybrid={r['score']:.4f}  "
                f"bm25={r['bm25']:.4f}  cos={r['cosine']:.4f}  [{state}]"
            )
        else:
            print(f"{rank}. {r['name']}  score={r['score']:.4f}  [{state}]")
        top_hits = ", ".join(f"{feat} ({c:.2f})" for c, feat in r["hits"][:5])
        if top_hits:
            print(f"   совпадения: {top_hits}")
    return 0


def resolve_doc(index: dict, name: str) -> dict:
    low = name.strip().lower()
    if low.endswith(".txt") or low.endswith(".bin"):
        low = low[:-4]
    for doc in index.get("docs", []):
        if str(doc.get("name", "")).lower() == low:
            return doc
    available = ", ".join(str(d.get("name")) for d in index.get("docs", []))
    raise RagError(f"Картридж '{name}' не найден. Доступные: {available}")


def cmd_ask(args) -> int:
    base_url = resolve_url(args)
    index = load_index(required=True)
    question = (args.question or "").strip()
    if not question:
        raise RagError("Пустой вопрос.")
    max_tokens = int(args.max_tokens)
    if max_tokens <= 0:
        raise RagError("--max-tokens должен быть больше 0.")
    embed_url = resolve_embed_url(getattr(args, "embed_url", None))

    route: dict | None = None
    if args.cartridge:
        doc = resolve_doc(index, args.cartridge)
    else:
        route = route_cartridge(
            index,
            question,
            embed_url=embed_url,
            fast_threshold=float(args.fast_threshold),
            fast_margin=float(args.fast_margin),
            min_score=args.min_score,
            warn=lambda msg: eprint(f"Предупреждение: {msg}"),
        )
        if route["selected"] and route["doc"] is not None:
            doc = route["doc"]
        elif route["results"]:
            doc = route["results"][0]["doc"]
            eprint(
                f"Предупреждение: роутер не выбрал картридж ({route['reason'] or 'низкий скор'}); "
                f"fallback на BM25 топ-1: {doc.get('name')}"
            )
        else:
            docs = index.get("docs", [])
            if not docs:
                raise RagError("Индекс пуст. Выполните: python kv_rag.py build --index-only")
            doc = docs[0]
            eprint(
                f"Предупреждение: совпадений в индексе нет, беру первый картридж: {doc.get('name')}"
            )

    name = str(doc["name"])
    text = read_text(BASE_DIR / str(doc["file"]))
    user_text = question + (" /no_think" if args.no_think else "")
    prompt = chat_prompt(text, user_text)
    bin_name = str(doc.get("bin") or f"{name}.bin")
    bin_path = CART_DIR / bin_name
    if not bin_path.is_file():
        raise RagError(
            f"Файл картриджа не найден: {rel(bin_path)}. "
            "Сначала соберите картриджи: python kv_rag.py build"
        )

    baseline = None
    if args.compare:
        # Без картриджа: очищаем слот и прогоняем весь промпт с нуля.
        slot_erase(base_url)
        resp0 = run_completion(base_url, prompt, max_tokens)
        baseline = {
            "answer": clean_answer(resp0.get("content", "")),
            "stats": extract_stats(resp0),
        }

    # С картриджем: restore -> тот же промпт, cache_prompt переиспользует префикс.
    try:
        _, restore_ms = slot_restore(base_url, bin_name)
    except ServerUnreachable:
        raise
    except RagError as exc:
        raise RagError(
            f"{exc}\nНе удалось восстановить {rel(bin_path)}. Проверьте, что llama-server "
            "запущен с --slot-save-path на папку cartridges и картридж собран той же моделью."
        ) from exc
    resp = run_completion(base_url, prompt, max_tokens)
    stats = extract_stats(resp)
    answer = clean_answer(resp.get("content", ""))

    print(f"Вопрос: {question}")
    print(f"Картридж: {name} ({bin_name})")
    if args.cartridge:
        print("Маршрут: [manual] картридж задан через --cartridge")
    elif route is not None:
        if route["selected"]:
            if route["stage"] == "fast":
                print(f"Маршрут: [fast] BM25={route['score']:.3f} (отрыв {route['margin']:.2f})")
            else:
                print(f"Маршрут: [semantic] cosine={route['score']:.3f} (BM25={route['bm25']:.3f})")
        else:
            print(f"Маршрут: [fallback] {route['reason'] or 'низкий скор'}")
    if not args.cartridge and route is not None:
        results = route["results"]
        if results:
            print("Поиск BM25: " + ", ".join(f"{r['name']}={r['score']:.3f}" for r in results[:3]))
        if route.get("semantic_results"):
            print(
                "Поиск cosine: "
                + ", ".join(f"{r['name']}={r['score']:.3f}" for r in route["semantic_results"][:3])
            )
    print()

    if baseline is not None:
        print("=== БЕЗ картриджа (слот очищен, полный префил) ===")
        print(baseline["answer"] or "(пустой ответ)")
        print(format_stats(baseline["stats"]))
        print()
        print(f"=== С картриджем '{name}' (restore + cache_prompt) ===")
        print(answer or "(пустой ответ)")
        print(format_stats(stats, restore_ms=restore_ms))
        print()
        print("=== Сравнение ===")
        s0, s1 = baseline["stats"], stats
        diff_n = s0["prompt_n"] - s1["prompt_n"]
        diff_ms = s0["prompt_ms"] - s1["prompt_ms"]
        ratio_txt = ""
        if s1["prompt_ms"] > 0:
            ratio_txt = f", ускорение префила x{s0['prompt_ms'] / s1['prompt_ms']:.1f}"
        print(f"prompt_n: {s0['prompt_n']} -> {s1['prompt_n']} (меньше на {diff_n} ток.)")
        print(f"prompt_ms: {s0['prompt_ms']:.1f} -> {s1['prompt_ms']:.1f} (разница {diff_ms:+.1f} мс{ratio_txt})")
        print(f"restore_ms: {restore_ms:.1f}; чистый выигрыш с учётом restore: {diff_ms - restore_ms:+.1f} мс")
    else:
        print(answer or "(пустой ответ)")
        print()
        print(format_stats(stats, restore_ms=restore_ms))
    return 0


def cmd_erase(args) -> int:
    base_url = resolve_url(args)
    ms = slot_erase(base_url)
    print(f"Слот {SLOT_ID} очищен ({ms:.1f} мс).")
    return 0


# ---------------------------------------------------------------------------
# OpenAI-совместимый прокси (serve): авто-выбор картриджа + restore слота 0
# ---------------------------------------------------------------------------

def _mtime_ns(path: Path) -> int | None:
    try:
        return path.stat().st_mtime_ns
    except OSError:
        return None


def extract_last_user_text(messages) -> str:
    """Текст последнего user-сообщения (строка или список text-частей)."""
    if not isinstance(messages, list):
        return ""
    for msg in reversed(messages):
        if not isinstance(msg, dict):
            continue
        if str(msg.get("role", "")).lower() != "user":
            continue
        content = msg.get("content")
        if isinstance(content, str):
            return content.strip()
        if isinstance(content, list):
            parts: list[str] = []
            for item in content:
                if isinstance(item, dict) and isinstance(item.get("text"), str):
                    if item.get("type") in (None, "text", "input_text"):
                        parts.append(item["text"])
                elif isinstance(item, str):
                    parts.append(item)
            return "\n".join(parts).strip()
    return ""


def facts_content_for_prompt(facts_text: str) -> str:
    """Контент system-сообщения, дающий ChatML-префикс system_prefix(facts_text)."""
    return facts_text.strip() + "\n"


def inject_facts(payload: dict, facts_text: str) -> dict:
    """Копия payload с фактами картриджа в начале system-сообщения."""
    prefix = facts_content_for_prompt(facts_text)
    out = dict(payload)
    messages = payload.get("messages")
    new_messages = (
        [dict(m) for m in messages if isinstance(m, dict)]
        if isinstance(messages, list)
        else []
    )
    if new_messages and str(new_messages[0].get("role", "")).lower() == "system":
        old = new_messages[0].get("content")
        if isinstance(old, list):
            old_text = "".join(
                (item.get("text", "") if isinstance(item, dict) else str(item))
                for item in old
            )
        else:
            old_text = "" if old is None else str(old)
        new_messages[0]["content"] = prefix + old_text
    else:
        new_messages.insert(0, {"role": "system", "content": prefix})
    out["messages"] = new_messages
    return out


def openai_error_obj(message: str, err_type: str = "invalid_request_error") -> dict:
    return {
        "error": {
            "message": message,
            "type": err_type,
            "param": None,
            "code": None,
        }
    }


def _route_log_text(route: dict, restore_ms: float | None) -> str:
    if not route["selected"]:
        return f"[none] картридж не выбран: {route['reason'] or 'низкий скор'}"
    if route["stage"] == "fast":
        detail = f"BM25={route['score']:.2f} (отрыв {route['margin']:.2f})"
    else:
        detail = f"cosine={route['score']:.3f} (BM25={route['bm25']:.2f})"
    if restore_ms is None:
        rdetail = "restore_ms=0.0 (уже в слоте)"
    else:
        rdetail = f"restore_ms={restore_ms:.1f}"
    return f"[{route['stage']}] {route['name']} {detail} {rdetail}"


class ProxyState:
    def __init__(
        self,
        upstream: str,
        embed_url: str | None,
        fast_threshold: float,
        fast_margin: float,
        min_score: float | None,
        inject: bool,
    ) -> None:
        self.upstream = upstream
        self.embed_url = embed_url
        self.fast_threshold = fast_threshold
        self.fast_margin = fast_margin
        self.min_score = min_score
        self.inject = inject
        self.index_lock = threading.Lock()
        self.slot_lock = threading.Lock()
        self.log_lock = threading.Lock()
        self.index: dict | None = None
        self.index_mtime: int | None = None
        self.current_cartridge: str | None = None

    def log(self, msg: str) -> None:
        stamp = _dt.datetime.now().strftime("%H:%M:%S")
        with self.log_lock:
            print(f"[{stamp}] {msg}", flush=True)

    def get_index(self) -> dict | None:
        """Индекс с автоперезагрузкой при изменении mtime index.json."""
        mtime = _mtime_ns(INDEX_PATH)
        with self.index_lock:
            if mtime is None:
                if self.index is not None:
                    self.index = None
                    self.index_mtime = None
                    self.log(f"Индекс пропал: {rel(INDEX_PATH)}")
                return None
            if self.index is None or mtime != self.index_mtime:
                try:
                    loaded = load_index(required=True)
                except RagError as exc:
                    self.log(f"Не удалось загрузить индекс: {exc}")
                    return self.index
                self.index = loaded
                self.index_mtime = mtime
                self.log(
                    f"Индекс загружен: {rel(INDEX_PATH)} "
                    f"({len(loaded.get('docs') or [])} картриджа(ей))"
                )
            return self.index

    def facts_for(self, doc: dict) -> str:
        path = BASE_DIR / str(doc.get("file") or f"facts/{doc.get('name')}.txt")
        return read_text(path)


class ProxyHandler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.0"
    server_version = "kv-rag-proxy/2.0"

    @property
    def state(self) -> ProxyState:
        return self.server.state  # type: ignore[attr-defined]

    def log_message(self, fmt, *args) -> None:
        return

    def _send_json(self, status: int, obj: dict, headers: dict | None = None) -> None:
        data = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self._response_started = True
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        for key, value in (headers or {}).items():
            self.send_header(key, value)
        self.end_headers()
        self.wfile.write(data)

    def do_OPTIONS(self) -> None:
        self.send_response(204)
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Methods", "GET, POST, OPTIONS")
        self.send_header("Access-Control-Allow-Headers", "Content-Type, Authorization")
        self.send_header("Content-Length", "0")
        self.end_headers()

    def do_GET(self) -> None:
        self._response_started = False
        try:
            self._do_get()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            self.state.log(f"Внутренняя ошибка GET {self.path}: {exc!r}")
            if not self._response_started:
                try:
                    self._send_json(
                        500, openai_error_obj(f"Внутренняя ошибка прокси: {exc}", "server_error")
                    )
                except OSError:
                    pass

    def _do_get(self) -> None:
        path = urlsplit(self.path).path.rstrip("/") or "/"
        if path == "/health":
            self._send_json(200, self._health_payload())
            return
        if path == "/v1/models":
            self._forward_get("/v1/models")
            return
        self._send_json(
            404,
            openai_error_obj(
                f"Неизвестный путь: GET {path} (доступны /health, /v1/models)",
                "not_found_error",
            ),
        )

    def _health_payload(self) -> dict:
        state = self.state
        upstream_ok = False
        upstream_code: int | None = None
        try:
            req = urllib.request.Request(
                state.upstream + "/health",
                method="GET",
                headers={"Accept": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=2.0) as resp:
                upstream_code = resp.status
                upstream_ok = 200 <= resp.status < 300
                resp.read()
        except urllib.error.HTTPError as exc:
            upstream_code = exc.code
            upstream_ok = False
        except (urllib.error.URLError, TimeoutError, OSError):
            upstream_ok = False
        index = state.get_index()
        index_ok = index is not None and bool(index.get("docs"))
        return {
            "status": "ok" if (upstream_ok and index_ok) else "degraded",
            "service": "kv-rag-proxy",
            "upstream": state.upstream,
            "upstream_ok": upstream_ok,
            "upstream_status": upstream_code,
            "index_loaded": index is not None,
            "docs": len(index.get("docs") or []) if index else 0,
            "embeddings": {
                "enabled": bool(state.embed_url),
                "present": EMB_PATH.is_file(),
            },
            "current_cartridge": state.current_cartridge,
            "inject_facts": state.inject,
        }

    def _forward_get(self, path: str) -> None:
        url = self.state.upstream + path
        req = urllib.request.Request(
            url,
            method="GET",
            headers={"Accept": self.headers.get("Accept", "application/json")},
        )
        try:
            with urllib.request.urlopen(req, timeout=15.0) as resp:
                data = resp.read()
                status = resp.status
                ctype = resp.headers.get("Content-Type", "application/json")
        except urllib.error.HTTPError as exc:
            try:
                data = exc.read()
            except OSError:
                data = b""
            status = exc.code
            ctype = (
                exc.headers.get("Content-Type", "application/json")
                if exc.headers
                else "application/json"
            )
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            self._send_json(
                502,
                openai_error_obj(
                    f"Upstream ({self.state.upstream}) недоступен: {exc}", "upstream_error"
                ),
            )
            return
        self._response_started = True
        self.send_response(status)
        self.send_header("Content-Type", ctype or "application/json")
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(data)

    def do_POST(self) -> None:
        self._response_started = False
        try:
            self._do_post()
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            pass
        except Exception as exc:
            self.state.log(f"Внутренняя ошибка POST {self.path}: {exc!r}")
            if not self._response_started:
                try:
                    self._send_json(
                        500, openai_error_obj(f"Внутренняя ошибка прокси: {exc}", "server_error")
                    )
                except OSError:
                    pass

    def _do_post(self) -> None:
        path = urlsplit(self.path).path.rstrip("/") or "/"
        if path != "/v1/chat/completions":
            self._send_json(
                404,
                openai_error_obj(
                    f"Неизвестный путь: POST {path} (доступен /v1/chat/completions)",
                    "not_found_error",
                ),
            )
            return
        length_raw = self.headers.get("Content-Length")
        try:
            length = int(length_raw) if length_raw is not None else -1
        except ValueError:
            length = -1
        if length < 0:
            self._send_json(
                411, openai_error_obj("Нужен заголовок Content-Length.")
            )
            return
        if length > PROXY_MAX_BODY:
            self._send_json(
                413,
                openai_error_obj(f"Тело запроса больше {PROXY_MAX_BODY} байт."),
            )
            return
        raw = self.rfile.read(length)
        try:
            payload = json.loads(raw.decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            self._send_json(400, openai_error_obj(f"Некорректный JSON в теле запроса: {exc}"))
            return
        if not isinstance(payload, dict) or not isinstance(payload.get("messages"), list):
            self._send_json(
                400,
                openai_error_obj("Ожидается JSON-объект с полем messages (список сообщений)."),
            )
            return
        self._handle_chat(payload)

    def _handle_chat(self, payload: dict) -> None:
        state = self.state
        user_text = extract_last_user_text(payload.get("messages"))
        stream = bool(payload.get("stream"))
        route: dict | None = None
        pre_reason = ""
        index = state.get_index()
        if not user_text:
            pre_reason = "в запросе нет текста user-сообщения"
        elif index is None:
            pre_reason = f"индекс недоступен ({rel(INDEX_PATH)})"
        else:
            route = route_cartridge(
                index,
                user_text,
                embed_url=state.embed_url,
                fast_threshold=state.fast_threshold,
                fast_margin=state.fast_margin,
                min_score=state.min_score,
                warn=lambda msg: state.log(f"Предупреждение: {msg}"),
            )

        # Слот 0 один (-np 1): restore и форвард сериализуем целиком.
        with state.slot_lock:
            out_payload = payload
            used_cartridge = False
            extra_headers: dict[str, str] = {"X-KV-RAG-Stage": "none"}
            doc = route["doc"] if (route and route["selected"]) else None
            if doc is None:
                if route is not None:
                    log_text = _route_log_text(route, None)
                else:
                    log_text = f"[none] картридж не выбран: {pre_reason}"
                state.current_cartridge = None
            else:
                name = str(doc.get("name"))
                bin_name = str(doc.get("bin") or f"{name}.bin")
                bin_path = CART_DIR / bin_name
                restore_ms: float | None = None
                ready = True
                fail_note = ""
                if not bin_path.is_file():
                    fail_note = f"файл {rel(bin_path)} не найден"
                    ready = False
                elif state.current_cartridge != name:
                    try:
                        _, restore_ms = slot_restore(state.upstream, bin_name)
                        state.current_cartridge = name
                    except RagError as exc:
                        fail_note = f"restore не удался: {exc}"
                        state.current_cartridge = None
                        ready = False
                if ready and state.inject:
                    try:
                        out_payload = inject_facts(payload, state.facts_for(doc))
                    except RagError as exc:
                        fail_note = f"не удалось прочитать факты: {exc}"
                        state.current_cartridge = None
                        ready = False
                if ready:
                    used_cartridge = True
                    extra_headers = {
                        "X-KV-RAG-Cartridge": name,
                        "X-KV-RAG-Stage": str(route["stage"]),
                        "X-KV-RAG-Score": f"{float(route['score']):.4f}",
                        "X-KV-RAG-Restore-Ms": (
                            f"{restore_ms:.1f}" if restore_ms is not None else "0.0"
                        ),
                    }
                    log_text = (
                        _route_log_text(route, restore_ms)
                        + f" | inject={str(state.inject).lower()}"
                    )
                else:
                    state.current_cartridge = None
                    log_text = (
                        f"[{route['stage']}] {name}: {fail_note or 'картридж недоступен'}"
                        " -> форвард без картриджа"
                    )

            status = self._forward_chat(out_payload, extra_headers, stream)
            if not used_cartridge or not state.inject:
                # Слот 0 мог быть перезаписан промптом без префикса картриджа.
                state.current_cartridge = None
            state.log(f"{log_text} | stream={str(stream).lower()} -> HTTP {status}")

    def _forward_chat(
        self, payload: dict, extra_headers: dict[str, str], stream: bool
    ) -> int:
        state = self.state
        url = state.upstream + "/v1/chat/completions"
        data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        req_headers = {
            "Content-Type": "application/json; charset=utf-8",
            "Accept": "text/event-stream" if stream else "application/json",
        }
        auth = self.headers.get("Authorization")
        if auth:
            req_headers["Authorization"] = auth
        req = urllib.request.Request(url, data=data, method="POST", headers=req_headers)
        try:
            resp = urllib.request.urlopen(req, timeout=PROXY_TIMEOUT)
        except urllib.error.HTTPError as exc:
            try:
                err_body = exc.read()
            except OSError:
                err_body = b""
            status = exc.code
            self._response_started = True
            self.send_response(status)
            ctype = (
                exc.headers.get("Content-Type", "application/json; charset=utf-8")
                if exc.headers
                else "application/json; charset=utf-8"
            )
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(err_body)))
            self.send_header("Access-Control-Allow-Origin", "*")
            for key, value in extra_headers.items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(err_body)
            return status
        except urllib.error.URLError as exc:
            status = 502
            self._send_json(
                status,
                openai_error_obj(
                    f"Upstream ({state.upstream}) недоступен: {exc.reason}", "upstream_error"
                ),
                extra_headers,
            )
            return status
        except (TimeoutError, OSError) as exc:
            status = 502
            self._send_json(
                status,
                openai_error_obj(
                    f"Сетевая ошибка при запросе к upstream ({state.upstream}): {exc}",
                    "upstream_error",
                ),
                extra_headers,
            )
            return status
        with resp:
            status = resp.status
            ctype = resp.headers.get("Content-Type") or (
                "text/event-stream" if stream else "application/json"
            )
            is_sse = stream or "text/event-stream" in ctype.lower()
            self._response_started = True
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Access-Control-Allow-Origin", "*")
            for key, value in extra_headers.items():
                self.send_header(key, value)
            if not is_sse:
                body = resp.read()
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return status
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Connection", "close")
            self.end_headers()
            try:
                while True:
                    chunk = resp.read1(4096)
                    if not chunk:
                        break
                    self.wfile.write(chunk)
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
                pass
            return status


class ProxyServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def __init__(self, addr, handler, state: ProxyState) -> None:
        super().__init__(addr, handler)
        self.state = state


def cmd_serve(args) -> int:
    upstream = normalize_url(args.upstream)
    embed_url = resolve_embed_url(args.embed_url)
    port = int(args.port)
    host = (args.host or "127.0.0.1").strip()
    if not (0 < port < 65536):
        raise RagError("--port должен быть в диапазоне 1..65535.")
    if not host:
        raise RagError("--host не должен быть пустым.")
    if float(args.fast_threshold) < 0 or float(args.fast_margin) < 0:
        raise RagError("--fast-threshold и --fast-margin должны быть >= 0.")
    if args.min_score is not None and float(args.min_score) < 0:
        raise RagError("--min-score должен быть >= 0.")
    state = ProxyState(
        upstream=upstream,
        embed_url=embed_url,
        fast_threshold=float(args.fast_threshold),
        fast_margin=float(args.fast_margin),
        min_score=None if args.min_score is None else float(args.min_score),
        inject=not args.no_inject,
    )
    state.get_index()
    try:
        httpd = ProxyServer((host, port), ProxyHandler, state)
    except OSError as exc:
        raise RagError(f"Не удалось занять {host}:{port}: {exc}") from exc
    state.log(f"kv-rag proxy слушает http://{host}:{port} -> upstream {upstream}")
    if embed_url:
        state.log(f"Роутер: этап 1 BM25 [fast], этап 2 cosine [semantic] ({embed_url})")
    else:
        state.log("Роутер: только BM25 [fast] (--embed-url не задан)")
    min_score_txt = (
        f"{state.min_score:g}"
        if state.min_score is not None
        else f"BM25 {DEFAULT_MIN_SCORE_BM25:g} / cosine {DEFAULT_MIN_SCORE_SEMANTIC:g}"
    )
    state.log(
        f"Пороги: fast_threshold={state.fast_threshold:g}, "
        f"fast_margin={state.fast_margin:g}, min_score={min_score_txt}"
    )
    state.log(
        "Инъекция фактов в system: "
        + ("вкл" if state.inject else "выкл (--no-inject)")
    )
    state.log("Эндпоинты: POST /v1/chat/completions, GET /v1/models, GET /health. Ctrl+C — остановить.")
    try:
        httpd.serve_forever(poll_interval=0.5)
    except KeyboardInterrupt:
        state.log("Остановка прокси...")
    finally:
        httpd.server_close()
    return 0


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def add_url_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--url",
        default=None,
        help=f"URL llama-server (по умолчанию {DEFAULT_URL} или переменная окружения KV_RAG_URL)",
    )


def add_embed_arg(p: argparse.ArgumentParser) -> None:
    p.add_argument(
        "--embed-url",
        default=os.environ.get("KV_RAG_EMBED_URL") or None,
        metavar="URL",
        help=(
            "OpenAI-совместимый сервер эмбеддингов: база, .../v1 или полный .../v1/embeddings "
            "(например, http://127.0.0.1:8080/v1; переменная KV_RAG_EMBED_URL). "
            "Без него поиск идёт только по BM25"
        ),
    )


def add_router_args(p: argparse.ArgumentParser, with_embed: bool = True) -> None:
    if with_embed:
        add_embed_arg(p)
    p.add_argument(
        "--fast-threshold",
        type=float,
        default=DEFAULT_FAST_THRESHOLD,
        metavar="N",
        help=f"порог BM25 топ-1 для этапа [fast] (по умолчанию {DEFAULT_FAST_THRESHOLD})",
    )
    p.add_argument(
        "--fast-margin",
        type=float,
        default=DEFAULT_FAST_MARGIN,
        metavar="N",
        help=(
            "минимальный отрыв BM25 топ-1 от топ-2 для этапа [fast] "
            f"(по умолчанию {DEFAULT_FAST_MARGIN})"
        ),
    )
    p.add_argument(
        "--min-score",
        type=float,
        default=None,
        metavar="N",
        help=(
            "нижний порог скора выбранного этапа: ниже картридж не выбирается "
            f"(по умолчанию BM25 {DEFAULT_MIN_SCORE_BM25}, cosine {DEFAULT_MIN_SCORE_SEMANTIC})"
        ),
    )


def build_parser() -> argparse.ArgumentParser:
    fmt = argparse.RawDescriptionHelpFormatter
    parser = argparse.ArgumentParser(
        prog="kv_rag.py",
        description=(
            "Precomputed KV-Cache RAG для локального llama-server (только stdlib Python 3.10+).\n"
            "Картридж — заранее посчитанный KV-кэш системного блока с фактами; при вопросе\n"
            "он восстанавливается в слот 0, и модель не пересчитывает префикс."
        ),
        epilog=(
            "Примеры:\n"
            "  python kv_rag.py build --index-only\n"
            "  python kv_rag.py build\n"
            "  python kv_rag.py build --embed-url http://127.0.0.1:8080/v1\n"
            "  python kv_rag.py list\n"
            "  python kv_rag.py search \"что такое пузо\"\n"
            "  python kv_rag.py search \"что такое пузо\" --embed-url http://127.0.0.1:8080/v1\n"
            "  python kv_rag.py ask \"Что такое пузо?\" --compare --no-think\n"
            "  python kv_rag.py serve --port 8090 --upstream http://127.0.0.1:8082\n"
            "  python kv_rag.py erase\n"
        ),
        formatter_class=fmt,
    )
    sub = parser.add_subparsers(dest="command", required=True)

    p_build = sub.add_parser(
        "build",
        help="собрать индекс и KV-картриджи (.bin) из facts/*.txt",
        description=(
            "Собрать поисковый индекс cartridges/index.json и (без --index-only) KV-картриджи\n"
            "cartridges/<name>.bin через llama-server. С --embed-url дополнительно строит\n"
            "cartridges/embeddings.json для гибридного/семантического поиска."
        ),
        epilog=(
            "Примеры:\n"
            "  python kv_rag.py build --index-only\n"
            "  python kv_rag.py build\n"
            "  python kv_rag.py build --url http://127.0.0.1:8082\n"
            "  python kv_rag.py build --embed-url http://127.0.0.1:8080/v1\n"
            "  python kv_rag.py build --index-only --embed-url http://127.0.0.1:8080/v1\n"
        ),
        formatter_class=fmt,
    )
    p_build.add_argument(
        "--index-only",
        action="store_true",
        help="только поисковый индекс (и embeddings при --embed-url), без обращения к llama-server",
    )
    add_url_arg(p_build)
    add_embed_arg(p_build)
    p_build.set_defaults(func=cmd_build)

    p_list = sub.add_parser(
        "list",
        help="список картриджей, размер .bin, токены и превью",
        description="Показать картриджи из facts/, их .bin, KV-метаданные из индекса и статус эмбеддингов.",
        epilog=(
            "Примеры:\n"
            "  python kv_rag.py list\n"
        ),
        formatter_class=fmt,
    )
    p_list.set_defaults(func=cmd_list)

    p_search = sub.add_parser(
        "search",
        help="топ-3 картриджа по индексу (без llama-server)",
        description=(
            "Поиск по индексу без llama-server: по умолчанию BM25 + символьные n-граммы 3..4,\n"
            "с --embed-url — гибридный рейтинг (0.5 * BM25 + 0.5 * cosine)."
        ),
        epilog=(
            "Примеры:\n"
            "  python kv_rag.py search \"что такое пузо\"\n"
            "  python kv_rag.py search \"какая видеокарта стоит в компе\"\n"
            "  python kv_rag.py search \"что такое пузо\" --embed-url http://127.0.0.1:8080/v1\n"
        ),
        formatter_class=fmt,
    )
    p_search.add_argument("query", help="поисковый запрос")
    add_embed_arg(p_search)
    p_search.set_defaults(func=cmd_search)

    p_ask = sub.add_parser(
        "ask",
        help="задать вопрос с использованием KV-картриджа",
        description=(
            "Выбрать картридж каскадным роутером ([fast] BM25 -> [semantic] cosine при --embed-url),\n"
            "восстановить его KV-кэш в слоте 0 и задать вопрос модели через /completion."
        ),
        epilog=(
            "Примеры:\n"
            "  python kv_rag.py ask \"Что такое пузо?\"\n"
            "  python kv_rag.py ask \"Что такое пузо?\" --compare --no-think\n"
            "  python kv_rag.py ask \"Что такое CacheBlend?\" --cartridge llm_kv\n"
            "  python kv_rag.py ask \"Сколько оперативной памяти?\" --max-tokens 128 --no-think\n"
            "  python kv_rag.py ask \"Что такое кринж?\" --embed-url http://127.0.0.1:8080/v1\n"
        ),
        formatter_class=fmt,
    )
    p_ask.add_argument("question", help="вопрос")
    p_ask.add_argument("--cartridge", default=None, help="имя картриджа (например, ru_words)")
    p_ask.add_argument("--compare", action="store_true", help="сравнить с прогоном без картриджа")
    p_ask.add_argument("--max-tokens", type=int, default=256, help="лимит токенов ответа (по умолчанию 256)")
    p_ask.add_argument("--no-think", action="store_true", help="отключить размышления (/no_think)")
    add_router_args(p_ask)
    add_url_arg(p_ask)
    p_ask.set_defaults(func=cmd_ask)

    p_serve = sub.add_parser(
        "serve",
        help="OpenAI-совместимый прокси: авто-выбор картриджа, restore слота 0, форвард на upstream",
        description=(
            "Лёгкий OpenAI-совместимый HTTP-прокси:\n"
            "  POST /v1/chat/completions — выбор картриджа (каскад [fast]/[semantic]), restore слота 0,\n"
            "       инъекция фактов в начало system-сообщения, форвард на upstream (JSON и SSE stream);\n"
            "  GET  /v1/models — проксируется на upstream;\n"
            "  GET  /health — статус прокси (ok|degraded) и доступность upstream.\n"
            "Ответы содержат заголовки X-KV-RAG-Cartridge, X-KV-RAG-Stage, X-KV-RAG-Score,\n"
            "X-KV-RAG-Restore-Ms; картридж, скор, restore_ms и этап пишутся в лог консоли."
        ),
        epilog=(
            "Примеры:\n"
            "  python kv_rag.py serve --port 8090 --upstream http://127.0.0.1:8082\n"
            "  python kv_rag.py serve --port 8090 --embed-url http://127.0.0.1:8080/v1\n"
            "  python kv_rag.py serve --port 8090 --min-score 6 --fast-threshold 8 --fast-margin 2\n"
            "  python kv_rag.py serve --port 8090 --no-inject\n"
            "  curl http://127.0.0.1:8090/health\n"
            "  curl http://127.0.0.1:8090/v1/models\n"
            "  curl http://127.0.0.1:8090/v1/chat/completions -H \"Content-Type: application/json\" "
            "-d \"{\\\"messages\\\":[{\\\"role\\\":\\\"user\\\",\\\"content\\\":\\\"Что такое пузо?\\\"}]}\"\n"
            "  В OpenCode укажите baseURL http://127.0.0.1:8090/v1 и любую модель (проксируется upstream).\n"
        ),
        formatter_class=fmt,
    )
    p_serve.add_argument("--port", type=int, default=8090, help="порт прокси (по умолчанию 8090)")
    p_serve.add_argument("--host", default="127.0.0.1", help="адрес прослушивания (по умолчанию 127.0.0.1)")
    p_serve.add_argument(
        "--upstream",
        default=DEFAULT_URL,
        metavar="URL",
        help=f"адрес llama-server, куда проксировать запросы (по умолчанию {DEFAULT_URL})",
    )
    add_router_args(p_serve)
    p_serve.add_argument(
        "--no-inject",
        action="store_true",
        help=(
            "не добавлять факты картриджа в system-сообщение (чистый passthrough; "
            "по умолчанию факты инъектируются, чтобы восстановленный KV-префикс совпал с промптом)"
        ),
    )
    p_serve.set_defaults(func=cmd_serve)

    p_erase = sub.add_parser(
        "erase",
        help="очистить слот 0 llama-server",
        description="Очистить слот 0 llama-server (POST /slots/0?action=erase).",
        epilog=(
            "Примеры:\n"
            "  python kv_rag.py erase\n"
            "  python kv_rag.py erase --url http://127.0.0.1:8082\n"
        ),
        formatter_class=fmt,
    )
    add_url_arg(p_erase)
    p_erase.set_defaults(func=cmd_erase)
    return parser


def main(argv: list[str] | None = None) -> int:
    ensure_console_encoding()
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        return int(args.func(args) or 0)
    except RagError as exc:
        eprint(f"Ошибка: {exc}")
        return 1
    except KeyboardInterrupt:
        eprint("Прервано пользователем.")
        return 130


if __name__ == "__main__":
    sys.exit(main())

