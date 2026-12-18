"""حَسْم (Hasm) Live — Flask + Gemini Search Grounding Backend (Phones & Tablets, KSA)."""
from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import defaultdict, deque
from typing import Any
from urllib.parse import quote_plus

from flask import Flask, jsonify, request, send_from_directory

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
STATIC_DIR = os.path.join(BASE_DIR, "static")

app = Flask(__name__, static_folder=STATIC_DIR, static_url_path="")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024

ALLOWED_CATEGORIES = {"all", "phone", "tablet"}
ALLOWED_BUDGETS = {"all", "low", "mid", "high"}
ALLOWED_LANGS = {"ar", "en"}
MAX_QUERY_LEN = 200

RATE_LIMIT_MAX = int(os.environ.get("RATE_LIMIT_MAX", "20"))
RATE_LIMIT_WINDOW = int(os.environ.get("RATE_LIMIT_WINDOW", "60"))
_rate_lock = threading.Lock()
_rate_buckets: dict[str, deque[float]] = defaultdict(deque)

CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self' 'unsafe-inline'; "
    "style-src 'self' 'unsafe-inline' https://fonts.googleapis.com; "
    "font-src 'self' https://fonts.gstatic.com; "
    "img-src 'self' data:; "
    "connect-src 'self'; "
    "frame-ancestors 'none'; "
    "base-uri 'self'; "
    "form-action 'self'"
)


def _client_ip() -> str:
    fwd = request.headers.get("X-Forwarded-For", "").split(",")[0].strip()
    return fwd or (request.remote_addr or "unknown")


def _check_rate_limit(key: str) -> tuple[bool, int]:
    now = time.monotonic()
    with _rate_lock:
        b = _rate_buckets[key]
        while b and now - b[0] > RATE_LIMIT_WINDOW:
            b.popleft()
        if len(b) >= RATE_LIMIT_MAX:
            return False, max(1, int(RATE_LIMIT_WINDOW - (now - b[0])))
        b.append(now)
        return True, 0


def _clean(val: Any, max_len: int = 300) -> str:
    if not isinstance(val, str):
        return ""
    return re.sub(r"[\x00-\x1f\x7f]+", " ", val).strip()[:max_len]


def _safe_url(url: Any, fallback: str) -> tuple[str, bool]:
    if isinstance(url, str) and url.startswith("https://") and len(url) <= 500:
        return url, True
    return fallback, False


def _search_fallbacks(name: str) -> list[dict[str, Any]]:
    q = quote_plus(name)
    return [
        {"nameAr": "إكسترا", "nameEn": "eXtra", "price": 0, "direct": False, "url": f"https://www.extra.com/ar-sa/search/?text={q}"},
        {"nameAr": "جرير", "nameEn": "Jarir", "price": 0, "direct": False, "url": f"https://www.jarir.com/sa-ar/catalogsearch/result?search={q}"},
        {"nameAr": "أمازون", "nameEn": "Amazon", "price": 0, "direct": False, "url": f"https://www.amazon.sa/s?k={q}"},
        {"nameAr": "نون", "nameEn": "noon", "price": 0, "direct": False, "url": f"https://www.noon.com/saudi-ar/search/?q={q}"},
    ]


@app.after_request
def security_headers(response):
    response.headers["Content-Security-Policy"] = CSP_POLICY
    response.headers["X-Content-Type-Options"] = "nosniff"
    response.headers["Referrer-Policy"] = "strict-origin-when-cross-origin"
    response.headers["X-Frame-Options"] = "DENY"
    response.headers["Permissions-Policy"] = "geolocation=(), camera=(), microphone=()"
    if request.is_secure:
        response.headers["Strict-Transport-Security"] = "max-age=31536000; includeSubDomains"
    return response


@app.route("/", methods=["GET"])
def index():
    return send_from_directory(STATIC_DIR, "index.html")


@app.route("/privacy", methods=["GET"])
def privacy():
    return send_from_directory(STATIC_DIR, "privacy.html")


@app.route("/privacy.html", methods=["GET"])
def privacy_html():
    return send_from_directory(STATIC_DIR, "privacy.html")


@app.route("/api/health", methods=["GET"])
def health():
    return jsonify({
        "status": "ok",
        "service": "hasm-live",
        "live_search_configured": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
    })


def _sanitize_device(item: dict[str, Any], idx: int) -> dict[str, Any] | None:
    name = _clean(item.get("name"), 80)
    if not name:
        return None
    cat = item.get("cat") if item.get("cat") in {"phone", "tablet"} else "phone"
    try:
        price = max(0, min(50000, int(float(item.get("price", 0)))))
    except (TypeError, ValueError):
        price = 0

    fb_stores = _search_fallbacks(name)
    stores_out: list[dict[str, Any]] = []
    raw_stores = item.get("stores") if isinstance(item.get("stores"), list) else []
    for s_idx, st in enumerate(raw_stores[:4]):
        if not isinstance(st, dict):
            continue
        fb = fb_stores[s_idx % 4]
        try:
            sp = max(0, min(50000, int(float(st.get("price", 0)))))
        except (TypeError, ValueError):
            sp = 0
        url, is_valid = _safe_url(st.get("url"), fb["url"])
        is_direct = bool(st.get("direct", False)) and is_valid and "/search" not in url and "/s?" not in url
        stores_out.append({
            "nameAr": _clean(st.get("nameAr"), 24) or fb["nameAr"],
            "nameEn": _clean(st.get("nameEn"), 24) or fb["nameEn"],
            "price": sp,
            "direct": is_direct,
            "url": url,
        })
    if not stores_out:
        stores_out = fb_stores

    priced = [s["price"] for s in stores_out if s["price"] > 0]
    if price == 0 and priced:
        price = min(priced)

    def _obj(raw: Any, keys: list[str]) -> dict[str, str]:
        d = raw if isinstance(raw, dict) else {}
        return {k: _clean(d.get(k), 320) or "—" for k in keys}

    def _scores(raw: Any) -> dict[str, float]:
        d = raw if isinstance(raw, dict) else {}
        out: dict[str, float] = {}
        for k in ("camera", "battery", "screen", "perf"):
            try:
                out[k] = max(1.0, min(10.0, float(d.get(k, 7))))
            except (TypeError, ValueError):
                out[k] = 7.0
        return out

    slug = re.sub(r"[^a-z0-9-]+", "-", name.lower()).strip("-")[:48] or f"dev-{idx}"
    return {
        "id": slug,
        "cat": cat,
        "name": name,
        "storage": _clean(item.get("storage"), 36),
        "badgeAr": _clean(item.get("badgeAr"), 34) or "نتيجة بحث حي",
        "badgeEn": _clean(item.get("badgeEn"), 34) or "Live pick",
        "best": bool(item.get("best", False)),
        "price": price,
        "budget": "low" if price < 1800 else ("mid" if price <= 3500 else "high"),
        "scores": _scores(item.get("scores")),
        "summaryAr": _clean(item.get("summaryAr"), 240),
        "summaryEn": _clean(item.get("summaryEn"), 240),
        "goodAr": _clean(item.get("goodAr"), 200),
        "goodEn": _clean(item.get("goodEn"), 200),
        "warnAr": _clean(item.get("warnAr"), 200),
        "warnEn": _clean(item.get("warnEn"), 200),
        "chooseIfAr": _clean(item.get("chooseIfAr"), 220),
        "chooseIfEn": _clean(item.get("chooseIfEn"), 220),
        "skipIfAr": _clean(item.get("skipIfAr"), 220),
        "skipIfEn": _clean(item.get("skipIfEn"), 220),
        "humanAr": _obj(item.get("humanAr"), ["camera", "battery", "screen", "perf", "extras"]),
        "humanEn": _obj(item.get("humanEn"), ["camera", "battery", "screen", "perf", "extras"]),
        "specsAr": _obj(item.get("specsAr"), ["chip", "ram", "screen", "cameras", "battery", "build"]),
        "specsEn": _obj(item.get("specsEn"), ["chip", "ram", "screen", "cameras", "battery", "build"]),
        "stores": stores_out,
    }


def _live_gemini_search(query: str, category: str, budget: str) -> list[dict[str, Any]]:
    api_key = os.environ.get("GEMINI_API_KEY", "").strip()
    if not api_key:
        raise RuntimeError("no_api_key")

    from google import genai
    from google.genai import types

    cat_txt = {"all": "phones or tablets", "phone": "smartphones only", "tablet": "tablets only"}[category]
    bud_txt = {
        "all": "any budget",
        "low": "under 1800 SAR",
        "mid": "1800 to 3500 SAR",
        "high": "above 3500 SAR",
    }[budget]

    prompt = (
        f"You are Hasm (حَسْم), an honest Saudi Arabia tech buying advisor. "
        f"Use Google Search to find real current info & Saudi store prices (eXtra, Jarir, Amazon.sa, noon) "
        f"matching: query='{query or 'best value picks'}', category='{cat_txt}', budget='{bud_txt}'. "
        "Return STRICT JSON array only (no markdown, no explanation outside JSON) with 2 to 4 real devices. "
        "If the user named a specific model (e.g. 'Red Magic 11 Pro'), include it first plus 1-2 close rivals! "
        "NEVER invent fake direct product URLs; only set direct=true if Google Search gave you the exact product page URL, "
        "otherwise set direct=false and use the store's search URL. "
        "Write humanAr in warm, plain, detailed Saudi Arabic (how it actually feels in daily use — NOT dry specs), "
        "and put exact numbers separately in specsAr/specsEn. Schema per object:\n"
        '{"name":"Exact Model","cat":"phone|tablet","storage":"256GB","badgeAr":"...","badgeEn":"...","best":true,'
        '"price":2999,"scores":{"camera":8,"battery":9,"screen":9,"perf":9},'
        '"summaryAr":"...","summaryEn":"...","goodAr":"...","goodEn":"...","warnAr":"...","warnEn":"...",'
        '"chooseIfAr":"...","chooseIfEn":"...","skipIfAr":"...","skipIfEn":"...",'
        '"humanAr":{"camera":"...","battery":"...","screen":"...","perf":"...","extras":"..."},'
        '"humanEn":{"camera":"...","battery":"...","screen":"...","perf":"...","extras":"..."},'
        '"specsAr":{"chip":"...","ram":"...","screen":"...","cameras":"...","battery":"...","build":"..."},'
        '"specsEn":{"chip":"...","ram":"...","screen":"...","cameras":"...","battery":"...","build":"..."},'
        '"stores":[{"nameAr":"إكسترا","nameEn":"eXtra","price":2999,"direct":true,"url":"https://..."}]}'
    )

    client = genai.Client(api_key=api_key)
    resp = client.models.generate_content(
        model=os.environ.get("GEMINI_MODEL", "gemini-2.5-flash"),
        contents=prompt,
        config=types.GenerateContentConfig(
            tools=[types.Tool(google_search=types.GoogleSearch())],
            temperature=0.2,
        ),
    )
    raw = (resp.text or "").strip()
    m = re.search(r"\[.*\]", raw, flags=re.DOTALL)
    if not m:
        raise ValueError("No JSON array found")
    parsed = json.loads(m.group(0))
    if not isinstance(parsed, list):
        raise ValueError("Invalid JSON list")

    out = []
    for idx, item in enumerate(parsed[:5]):
        if isinstance(item, dict):
            s = _sanitize_device(item, idx)
            if s:
                out.append(s)
    if not out:
        raise ValueError("Empty devices after sanitize")
    return out


@app.route("/api/search", methods=["POST"])
def api_search():
    allowed, retry = _check_rate_limit(_client_ip())
    if not allowed:
        return jsonify({
            "error": "rate_limited",
            "messageAr": "طلبات كثيرة بسرعة — انتظر لحظة وجرب مرة ثانية.",
            "messageEn": "Too many requests — please wait a moment.",
        }), 429, {"Retry-After": str(retry)}

    if not request.is_json:
        return jsonify({"error": "invalid_content_type"}), 400
    body = request.get_json(silent=True) or {}
    if not isinstance(body, dict):
        return jsonify({"error": "invalid_payload"}), 400

    query = _clean(body.get("query", ""), MAX_QUERY_LEN)
    category = body.get("category") if body.get("category") in ALLOWED_CATEGORIES else "all"
    budget = body.get("budget") if body.get("budget") in ALLOWED_BUDGETS else "all"

    if not os.environ.get("GEMINI_API_KEY", "").strip():
        return jsonify({"source": "fallback", "reason": "no_api_key", "devices": []}), 200

    try:
        devices = _live_gemini_search(query, category, budget)
        return jsonify({"source": "live", "devices": devices}), 200
    except Exception:
        return jsonify({"source": "fallback", "reason": "upstream_error", "devices": []}), 200


@app.errorhandler(413)
def too_large(_e):
    return jsonify({"error": "payload_too_large"}), 413


if __name__ == "__main__":
    app.run(host="127.0.0.1", port=int(os.environ.get("PORT", "5000")), debug=False)
