"""Free-tier AI Dark Graphic-Novel Art & LLM Cinematographer client (stdlib only).

Strict Hardware & Security Constraints:
- ZERO PyTorch / CUDA / local diffusion dependencies (safe for Intel i5-1235U, 8 GB RAM).
- Uses Python stdlib `urllib.request` + Pillow normalization/color-grading.
- All API keys live strictly in gitignored `studio_ai_settings.json` and are NEVER
  echoed raw in GET API responses.
- Every provider falls back cleanly to the upgraded local 2.5D Noir engine if
  offline, rate-limited, or unconfigured.
"""

from __future__ import annotations

import base64
import io
import json
import os
import re
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

from PIL import Image, ImageEnhance, ImageOps

from src.schema import AISettings, StoryboardSubmission

AI_SETTINGS_FILE = "studio_ai_settings.json"
USER_AGENT = "hatinggabi-studio:0.3:local"

MASTER_HORROR_STYLE = (
    "Dark atmospheric 2D horror graphic novel illustration, heavy hand-inked black shadows, "
    "dramatic chiaroscuro rim lighting, deep midnight-navy slate-teal and crimson horror color grade, "
    "volumetric rain and mist, Philippine provincial folklore noir aesthetic, cinematic thriller framing, "
    "vertical 9:16 composition, no text, no watermark, no speech bubbles, no letters"
)

_SECRET_FIELDS = (
    "gemini_api_key",
    "groq_api_key",
    "hf_token",
    "cf_account_id",
    "cf_api_token",
    "aihorde_api_key",
)

_FENCE_RE = re.compile(r"^```(?:json)?\s*|\s*```$", re.IGNORECASE)


def load_ai_settings(project_root: Path | None = None) -> AISettings:
    root = project_root or Path(__file__).resolve().parent.parent
    path = root / AI_SETTINGS_FILE
    if not path.is_file():
        return AISettings()
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
        return AISettings.model_validate(raw)
    except Exception:
        return AISettings()


def save_ai_settings(project_root: Path, incoming: AISettings) -> AISettings:
    existing = load_ai_settings(project_root)
    merged = incoming.model_dump()
    existing_data = existing.model_dump()
    # Keep saved secret keys when UI sends blank or masked placeholder
    for field in _SECRET_FIELDS:
        val = str(merged.get(field, "") or "").strip()
        if val in ("", "***") and existing_data.get(field):
            merged[field] = existing_data[field]
        else:
            merged[field] = val
    if not merged.get("aihorde_api_key"):
        merged["aihorde_api_key"] = "0000000000"
    validated = AISettings.model_validate(merged)
    target = project_root / AI_SETTINGS_FILE
    target.write_text(json.dumps(validated.model_dump(), indent=2), encoding="utf-8")
    return validated


def _resolve_active_llm(s: AISettings) -> str:
    if s.art_mode == "offline_noir" or s.llm_provider == "offline":
        return "offline"
    if s.llm_provider == "gemini" and s.gemini_api_key:
        return "gemini"
    if s.llm_provider == "groq" and s.groq_api_key:
        return "groq"
    if s.llm_provider == "cloudflare" and s.cf_account_id and s.cf_api_token:
        return "cloudflare"
    if s.llm_provider == "auto":
        if s.gemini_api_key:
            return "gemini"
        if s.groq_api_key:
            return "groq"
        if s.cf_account_id and s.cf_api_token:
            return "cloudflare"
    return "offline"


def _image_provider_ready(s: AISettings, prov: str) -> bool:
    if prov == "cloudflare":
        return bool(s.cf_account_id.strip() and s.cf_api_token.strip())
    if prov == "huggingface":
        return bool(s.hf_token.strip())
    if prov == "aihorde":
        return True  # anonymous free queue always available
    return False


def image_provider_order(s: AISettings) -> list[str]:
    """Providers to try, in order. A chosen provider with missing credentials falls back to Auto."""
    if s.art_mode == "offline_noir" or s.image_provider == "offline":
        return []
    auto = [p for p in ("cloudflare", "huggingface", "aihorde") if _image_provider_ready(s, p)]
    if s.image_provider in ("cloudflare", "huggingface", "aihorde") and _image_provider_ready(s, s.image_provider):
        return [s.image_provider] + [p for p in auto if p != s.image_provider]
    return auto


def _resolve_active_image(s: AISettings) -> str:
    order = image_provider_order(s)
    return order[0] if order else "offline"


def masked_ai_status(project_root: Path) -> dict[str, Any]:
    s = load_ai_settings(project_root)
    return {
        "art_mode": s.art_mode,
        "llm_provider": s.llm_provider,
        "image_provider": s.image_provider,
        "aihorde_max_wait_sec": s.aihorde_max_wait_sec,
        "has_gemini": bool(s.gemini_api_key.strip()),
        "has_groq": bool(s.groq_api_key.strip()),
        "has_hf": bool(s.hf_token.strip()),
        "has_cloudflare": bool(s.cf_account_id.strip() and s.cf_api_token.strip()),
        "has_aihorde_custom": bool(s.aihorde_api_key.strip() and s.aihorde_api_key.strip() != "0000000000"),
        "active_llm": _resolve_active_llm(s),
        "active_image": _resolve_active_image(s),
    }


def _http_json(url: str, payload: dict[str, Any] | None = None, headers: dict[str, str] | None = None, timeout: int = 28) -> tuple[int, bytes, str]:
    hdrs = {"User-Agent": USER_AGENT}
    if headers:
        hdrs.update(headers)
    data = None
    if payload is not None:
        data = json.dumps(payload).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method="POST" if data is not None else "GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read(), str(resp.headers.get("Content-Type", ""))
    except urllib.error.HTTPError as exc:
        return int(exc.code), exc.read() or b"", str(exc.headers.get("Content-Type", "") if exc.headers else "")


def _strip_json_fences(raw: str) -> str:
    txt = raw.strip()
    if txt.startswith("```"):
        txt = _FENCE_RE.sub("", txt).strip()
    start = txt.find("{")
    end = txt.rfind("}")
    if start != -1 and end != -1 and end > start:
        return txt[start : end + 1]
    return txt


def _build_director_prompt(sub: StoryboardSubmission) -> str:
    choice_rule = ""
    if sub.continues_from_choice in ("A", "B"):
        choice_rule = f'- Scene 1 opening line MUST include the exact phrase "Since you chose {sub.continues_from_choice}..." (Law 13).'
    return f"""You are a horror Shorts cinematographer directing a vertical 9:16 Philippine folklore thriller ("Hatinggabi Survival").
Convert the storyboard below into STRICT JSON ONLY with this shape:
{{
  "title": "Short dramatic title",
  "scenes": [
    {{
      "scene_id": "shot_01_slug",
      "background": "one of: highway_rusted_jeepney.png, tubuhan_sugarcane_field.png, nipa_hut_tin_roof.png, tin_ceiling_closeup.png, banana_grove_moonlit.png, barred_steel_window.png, barangay_street_lantern.png, sari_sari_midnight.png, cemetery_mausoleum_mist.png, abandoned_ward_corridor.png, provincial_bedroom_kulambo.png, mangrove_river_bridge.png, balete_forest_midnight.png, abandoned_chapel_corridor.png, provincial_highway_fog.png",
      "shot_type": "one of: establishing_wide, medium_action, closeup_emotion, insert_detail, pov_dread, low_angle_reveal, ab_cliffhanger",
      "focus_mode": "one of: deep, rack_focus_in, shallow_closeup, vignette_pulse",
      "camera": {{"effect": "one of: slow_push_in, crash_zoom, pan_left, pan_right, pan_tilt_up, dutch_tilt, handheld_tremor", "intensity": 0.08, "dutch_deg": 0.0}},
      "lighting": {{"fog_density": 0.26, "flashlight_sweep": false, "darkness_level": 0.28, "impact_flash_at_sec": null}},
      "image_prompt": "25-45 vivid visual words describing EXACT camera angle, character appearance/clothing, Philippine folklore setting, rain/lighting, NO text/letters",
      "characters": [{{"char_id": "lowercase_name_or_monster", "position": "left|center|right", "scale": 1.0, "expression": "neutral|dread|wide_panic|whisper_tense", "eye_target": "look_camera|look_up_roof|look_left|look_right", "prop": "none|lantern|flashlight|salt_pouch|warning_hand"}}],
      "sfx_triggers": [{{"sfx_id": "one of: hoof_steps.wav, cane_rustle.wav, engine_stall.wav, distant_bell_toll.wav, eerie_cry_echo.wav, tin_roof_scratch.wav, wood_rafter_creak.wav, roof_breach_boom.wav, heavy_knock.wav, heartbeat.wav", "offset_sec": 0.2, "gain_db": -5.5}}],
      "ending_choice": {{
        "enabled": false,
        "option_a_label": "[A] ...",
        "option_b_label": "[B] ...",
        "cta_text": "COMMENT A OR B",
        "option_a_trigger_word": "word",
        "option_b_trigger_word": "word",
        "sting_tail_sec": 1.2,
        "panel_a_prompt": "vivid 25-word visual of Option A when enabled",
        "panel_b_prompt": "vivid 25-word visual of Option B when enabled"
      }},
      "dialogue": [{{
        "speaker": "narrator or lowercase character name",
        "is_narrator": true,
        "text": "8-16 crisp spoken words preserving the story",
        "delivery": "baritone|urgent|whisper",
        "whisper_silence_cut": false,
        "red_keywords": ["threat words only, NO stopwords"],
        "cyan_keywords": ["option A keyword if final shot"],
        "amber_keywords": ["option B keyword if final shot"],
        "speed": 1.02,
        "pause_after_sec": 0.16
      }}],
      "transition_in": "none|fade_black|glitch_cut"
    }}
  ]
}}

Rules:
- Direct 9 to 13 brisk shots (2.5-4.2s each, total 95-145 words).
- NEVER repeat the same shot_type twice in a row. Keep named characters consistent across ALL shots.
- Keep "is_narrator": true on all 2nd-person narration ("you", "your"); set false only on direct character speech.
- If the story ends with a "decide: A or B" dilemma, make the final shot "shot_type": "ab_cliffhanger" with ending_choice.enabled=true and rich panel_a_prompt + panel_b_prompt.
{choice_rule}

Title hint: {sub.title or "Untitled"}
Night number: {sub.night_number}
Storyboard:
{sub.storyboard_text}
"""


FREE_GEMINI_TEXT_MODELS = ("gemini-flash-latest", "gemini-flash-lite-latest")
FREE_GROQ_TEXT_MODELS = ("openai/gpt-oss-120b", "openai/gpt-oss-20b")
FREE_CF_TEXT_MODEL = "@cf/meta/llama-3.3-70b-instruct-fp8-fast"
FREE_CF_IMAGE_MODEL = "@cf/black-forest-labs/flux-1-schnell"


def _extract_gemini_text(parsed: dict[str, Any]) -> str:
    parts = parsed.get("candidates", [{}])[0].get("content", {}).get("parts", [])
    chunks = [str(p.get("text", "")) for p in parts if p.get("text") and not p.get("thought")]
    if not chunks:
        chunks = [str(p.get("text", "")) for p in parts if p.get("text")]
    return "".join(chunks)


def direct_storyboard_with_llm(sub: StoryboardSubmission, settings: AISettings) -> dict[str, Any] | None:
    active = _resolve_active_llm(settings)
    if active == "offline":
        return None
    prompt = _build_director_prompt(sub)

    if settings.llm_provider in ("gemini", "groq", "cloudflare"):
        providers = [settings.llm_provider]
    else:
        providers = ["gemini", "groq", "cloudflare"]

    for provider in providers:
        try:
            if provider == "gemini" and settings.gemini_api_key.strip():
                for model in FREE_GEMINI_TEXT_MODELS:
                    url = f"https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent?key={settings.gemini_api_key.strip()}"
                    code, body, _ = _http_json(
                        url,
                        {
                            "contents": [{"parts": [{"text": prompt}]}],
                            "generationConfig": {"responseMimeType": "application/json", "temperature": 0.45},
                        },
                        timeout=30,
                    )
                    if code != 200:
                        continue
                    parsed = json.loads(body.decode("utf-8"))
                    txt = _extract_gemini_text(parsed)
                    if txt.strip():
                        return json.loads(_strip_json_fences(txt))

            elif provider == "groq" and settings.groq_api_key.strip():
                for model in FREE_GROQ_TEXT_MODELS:
                    code, body, _ = _http_json(
                        "https://api.groq.com/openai/v1/chat/completions",
                        {
                            "model": model,
                            "messages": [{"role": "user", "content": prompt}],
                            "response_format": {"type": "json_object"},
                            "temperature": 0.45,
                        },
                        headers={"Authorization": f"Bearer {settings.groq_api_key.strip()}"},
                        timeout=30,
                    )
                    if code != 200:
                        continue
                    parsed = json.loads(body.decode("utf-8"))
                    txt = parsed["choices"][0]["message"]["content"]
                    if txt and txt.strip():
                        return json.loads(_strip_json_fences(txt))

            elif provider == "cloudflare" and settings.cf_account_id.strip() and settings.cf_api_token.strip():
                url = f"https://api.cloudflare.com/client/v4/accounts/{settings.cf_account_id.strip()}/ai/run/{FREE_CF_TEXT_MODEL}"
                code, body, _ = _http_json(
                    url,
                    {"messages": [{"role": "user", "content": prompt}], "temperature": 0.45},
                    headers={"Authorization": f"Bearer {settings.cf_api_token.strip()}"},
                    timeout=32,
                )
                if code != 200:
                    continue
                parsed = json.loads(body.decode("utf-8"))
                txt = parsed.get("result", {}).get("response", "")
                if isinstance(txt, dict):
                    return txt
                if str(txt).strip():
                    return json.loads(_strip_json_fences(str(txt)))
        except Exception:
            continue
    return None


def _save_normalized_9x16(raw_bytes: bytes, out_path: Path) -> bool:
    if not raw_bytes or len(raw_bytes) < 512:
        return False
    try:
        with Image.open(io.BytesIO(raw_bytes)) as img:
            rgb = img.convert("RGB")
            fitted = ImageOps.fit(rgb, (1080, 1920), Image.Resampling.LANCZOS)
            fitted = ImageEnhance.Contrast(fitted).enhance(1.08)
            fitted = ImageEnhance.Color(fitted).enhance(0.92)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            tmp = out_path.with_suffix(".tmp.png")
            fitted.save(tmp, "PNG", optimize=True)
            os.replace(tmp, out_path)
            return True
    except Exception:
        return False


def _gen_cloudflare_flux(full_prompt: str, settings: AISettings, seed: int) -> bytes | None:
    if not (settings.cf_account_id.strip() and settings.cf_api_token.strip()):
        return None
    url = f"https://api.cloudflare.com/client/v4/accounts/{settings.cf_account_id.strip()}/ai/run/@cf/black-forest-labs/flux-1-schnell"
    code, body, ctype = _http_json(
        url,
        {"prompt": full_prompt, "steps": 4, "seed": int(seed) % 2147483647},
        headers={"Authorization": f"Bearer {settings.cf_api_token.strip()}"},
        timeout=35,
    )
    if code != 200:
        return None
    if "image/" in ctype.lower():
        return body
    try:
        data = json.loads(body.decode("utf-8"))
        b64 = data.get("result", {}).get("image")
        if b64:
            return base64.b64decode(b64)
    except Exception:
        pass
    return None


def _gen_huggingface_flux(full_prompt: str, settings: AISettings, seed: int) -> bytes | None:
    if not settings.hf_token.strip():
        return None
    url = "https://router.huggingface.co/hf-inference/models/black-forest-labs/FLUX.1-schnell"
    code, body, ctype = _http_json(
        url,
        {
            "inputs": full_prompt,
            "parameters": {"width": 576, "height": 1024, "num_inference_steps": 4, "seed": int(seed) % 2147483647},
        },
        headers={"Authorization": f"Bearer {settings.hf_token.strip()}", "Accept": "image/png"},
        timeout=40,
    )
    if code == 200 and ("image/" in ctype.lower() or body[:8] == b"\x89PNG\r\n\x1a\n" or body[:2] == b"\xff\xd8"):
        return body
    return None


def _gen_aihorde(full_prompt: str, settings: AISettings, seed: int, on_status: Callable[[str], None] | None = None) -> bytes | None:
    api_key = settings.aihorde_api_key.strip() or "0000000000"
    is_anon = api_key == "0000000000"
    max_wait = max(10, int(settings.aihorde_max_wait_sec))
    headers = {"apikey": api_key, "Client-Agent": USER_AGENT}
    payload = {
        "prompt": full_prompt,
        "params": {
            "width": 512,
            "height": 896,
            "steps": 18,
            "cfg_scale": 6.5,
            "sampler_name": "k_euler_a",
            "seed": str(int(seed) % 2147483647),
            "n": 1,
        },
        "nsfw": False,
        "censor_nsfw": True,
        "r2": True,
    }
    code, body, _ = _http_json("https://aihorde.net/api/v2/generate/async", payload, headers=headers, timeout=18)
    if code not in (200, 202):
        return None
    try:
        job_id = json.loads(body.decode("utf-8")).get("id")
    except Exception:
        return None
    if not job_id:
        return None

    deadline = time.monotonic() + max_wait
    first_check = True
    while time.monotonic() < deadline:
        time.sleep(3.5)
        ck_code, ck_body, _ = _http_json(f"https://aihorde.net/api/v2/generate/check/{job_id}", headers={"Client-Agent": USER_AGENT}, timeout=12)
        if ck_code != 200:
            break
        ck = json.loads(ck_body.decode("utf-8"))
        if ck.get("faulted"):
            break
        wait_est = int(ck.get("wait_time", 0) or 0)
        q_pos = int(ck.get("queue_position", 0) or 0)
        if first_check and is_anon and (q_pos > 25 or wait_est > max_wait):
            if on_status:
                on_status(f"AI Horde queue busy (pos={q_pos}, est={wait_est}s) -> instant 2.5D Noir fallback.")
            return None
        first_check = False
        if ck.get("done"):
            st_code, st_body, _ = _http_json(f"https://aihorde.net/api/v2/generate/status/{job_id}", headers={"Client-Agent": USER_AGENT}, timeout=15)
            if st_code != 200:
                return None
            gens = json.loads(st_body.decode("utf-8")).get("generations") or []
            if not gens:
                return None
            img_ref = str(gens[0].get("img", ""))
            if img_ref.startswith("http"):
                g_code, g_bytes, _ = _http_json(img_ref, timeout=20)
                return g_bytes if g_code == 200 else None
            if img_ref:
                return base64.b64decode(img_ref)
            return None
    return None


def generate_dark_horror_art(
    prompt: str,
    out_path: Path,
    settings: AISettings,
    seed: int = 42,
    on_status: Callable[[str], None] | None = None,
) -> bool:
    """Generate (or reuse cached) 1080x1920 dark graphic-novel horror illustration."""
    if not prompt or not prompt.strip():
        return False
    if out_path.is_file() and out_path.stat().st_size > 4000:
        return True
    order = image_provider_order(settings)
    if not order:
        if on_status:
            on_status("AI art OFF (art mode / image provider set to offline).")
        return False
    if settings.image_provider not in ("auto", order[0]) and on_status:
        on_status(f"Image provider '{settings.image_provider}' has no key -> falling back to {order[0]}.")

    full_prompt = f"{MASTER_HORROR_STYLE}. Scene: {prompt.strip()}"
    for prov in order:
        raw: bytes | None = None
        try:
            if prov == "cloudflare":
                raw = _gen_cloudflare_flux(full_prompt, settings, seed)
            elif prov == "huggingface":
                raw = _gen_huggingface_flux(full_prompt, settings, seed)
            elif prov == "aihorde":
                raw = _gen_aihorde(full_prompt, settings, seed, on_status=on_status)
        except Exception as exc:  # network errors must never kill the render
            if on_status:
                on_status(f"{prov} image request failed ({type(exc).__name__}) -> trying next provider.")
            raw = None
        if raw and _save_normalized_9x16(raw, out_path):
            if on_status:
                on_status(f"Painted graphic-novel frame via {prov}: {out_path.name}")
            return True
        if on_status:
            on_status(f"{prov} returned no image -> trying next provider.")
    return False


def test_ai_providers(project_root: Path) -> dict[str, Any]:
    s = load_ai_settings(project_root)
    results: dict[str, str] = {}
    # AI Horde heartbeat (always free)
    code, _, _ = _http_json("https://aihorde.net/api/v2/status/heartbeat", timeout=8)
    results["aihorde"] = "ONLINE (free anonymous/key queue)" if code == 200 else f"HTTP {code}"
    if s.gemini_api_key.strip():
        c, _, _ = _http_json(
            f"https://generativelanguage.googleapis.com/v1beta/models?key={s.gemini_api_key.strip()}",
            timeout=10,
        )
        results["gemini"] = "OK" if c == 200 else f"HTTP {c}"
    if s.groq_api_key.strip():
        c, _, _ = _http_json(
            "https://api.groq.com/openai/v1/models",
            headers={"Authorization": f"Bearer {s.groq_api_key.strip()}"},
            timeout=10,
        )
        results["groq"] = "OK" if c == 200 else f"HTTP {c}"
    if s.hf_token.strip():
        c, _, _ = _http_json(
            "https://huggingface.co/api/whoami-v2",
            headers={"Authorization": f"Bearer {s.hf_token.strip()}"},
            timeout=10,
        )
        results["huggingface"] = "OK" if c == 200 else f"HTTP {c}"
    if s.cf_account_id.strip() and s.cf_api_token.strip():
        c, _, _ = _http_json(
            f"https://api.cloudflare.com/client/v4/accounts/{s.cf_account_id.strip()}/ai/models/search?per_page=1",
            headers={"Authorization": f"Bearer {s.cf_api_token.strip()}"},
            timeout=10,
        )
        results["cloudflare"] = "OK" if c == 200 else f"HTTP {c}"
    return {"status": masked_ai_status(project_root), "checks": results}
