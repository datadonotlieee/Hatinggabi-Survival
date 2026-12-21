"""v3 Universal Storyboard-to-Episode Cinematographer (`LLM` + Offline Multi-Shot Director).

Turns plain-text storyboards into brisk, Gate-1-compliant 1080x1920 @ 30fps
`EpisodeScript`s with:
- Optional Free-Tier LLM Cinematographer (Gemini Flash / Groq / Cloudflare Workers AI)
- Smart Local Multi-Shot Director fallback:
  * Auto-splits beats > 16 words into brisk 2.5-4.2s shots
  * Consistent named episode cast (e.g. Pedro & Clara across every shot)
  * Outdoor biome continuity (never randomly jumps to sari_sari_midnight.png)
  * Choice-clause Panel A inference ("If you took Choice B, stone chapel...")
  * Varied shot grammar (`establishing_wide`, `insert_detail`, `medium_action`,
    `closeup_emotion`, `pov_dread`, `low_angle_reveal`, `ab_cliffhanger`)
  * Rich dark graphic-novel `image_prompt`, `panel_a_prompt`, `panel_b_prompt`
    for `Asset Artist`
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.ai_providers import direct_storyboard_with_llm, load_ai_settings

# Which director wrote the most recent storyboard (shown in the UI so silent fallbacks are visible)
LAST_DIRECTOR_INFO: dict[str, str] = {"used": "", "note": ""}
from src.schema import (
    EpisodeScript,
    StoryboardSubmission,
    _smart_choice_badge,
    format_mmss,
    parse_mmss,
    sanitize_episode_stem,
)

_TAG_RE = re.compile(r"\[([^\]]+)\]")
_BEAT_HEADER_RE = re.compile(r"^\s*(?:beat|panel|scene|shot)\s*\d*\s*[:.\-–—]\s*", re.IGNORECASE)
_NUMBERED_RE = re.compile(r"^\s*\d+\s*[\).:-]\s+")
_SPEAKER_RE = re.compile(r"^([A-Z][a-z]{2,14})\s*:\s*")
_FEMALE_NAMES = {"maria", "clara", "ana", "elena", "rosa", "nina", "lola", "bea", "joy", "grace"}

_DANGER_WORDS: set[str] = {
    "midnight", "knock", "knocks", "scratch", "scratches", "blood", "blind",
    "breath", "breathing", "dead", "die", "lock", "run", "sprint", "salt",
    "dark", "darkness", "crack", "open", "killed", "stopped", "barking",
    "manananggal", "aswang", "kapre", "tikbalang", "tiyanak", "duwende",
    "white", "lady", "veil", "balete", "smoke", "cigar", "ash", "ember",
    "shadow", "eyes", "scream", "whisper", "stop", "door", "roof", "tin",
    "bars", "steel", "alone", "corrugated", "cold", "candle", "chapel",
    "highway", "waiting", "shed", "fog", "voice", "grave", "claw", "wing",
    "wings", "torn", "tore", "bite", "seam", "rusted", "jeepney", "crimson",
    "milepost", "mist", "sugarcane", "swaying", "flickered", "flip", "shirt",
}

_BG_ENV_DESC: dict[str, str] = {
    "abandoned_bus_interior.png": "rusted abandoned Philippine provincial bus interior at 3 AM, torn vinyl seats, wet center puddle aisle, overhead metal luggage racks, warm amber dome lamp, rain streaking cracked windows",
    "highway_rusted_jeepney.png": "foggy Philippine provincial highway at 3 AM with an abandoned rusted jeepney, wet asphalt, dim flickering amber headlamp",
    "tubuhan_sugarcane_field.png": "dense moonlit sugarcane field (tubuhan) with towering swaying stalks, muddy track, concrete milepost, heavy mist",
    "nipa_hut_tin_roof.png": "claustrophobic dark bamboo and sawali hut interior under a corrugated galvanized tin roof and wooden rafters",
    "tin_ceiling_closeup.png": "low-angle close-up of corrugated galvanized tin ceiling ridges with claw gouge scratches and eerie crimson light bleeding through the seam",
    "banana_grove_moonlit.png": "moonlit misty Philippine banana grove with broad wet leaves and the eerie motionless severed lower silhouette standing dead-still",
    "barred_steel_window.png": "dark provincial room looking out through heavy welded steel rehas window bars into stormy moonlit banana trees",
    "barangay_street_lantern.png": "dark rain-soaked Philippine barangay street with wooden utility poles, sagging power lines, distant nipa roofs, moody fog",
    "sari_sari_midnight.png": "shuttered dark sari-sari store in a rain-soaked Philippine barangay at midnight with metal grilles and wet street reflections",
    "cemetery_mausoleum_mist.png": "misty provincial cemetery with weathered stone mausoleum, stone crosses, melting candles, wrought-iron gate",
    "abandoned_ward_corridor.png": "abandoned dark concrete provincial hospital corridor with flickering cold cyan light and peeling walls",
    "provincial_bedroom_kulambo.png": "dark wooden Philippine bedroom with draped mosquito net (kulambo) over bed and capiz shell window ajar to storm",
    "mangrove_river_bridge.png": "dark foggy mangrove river under concrete bridge pilings with moored wooden bangka boat in moonlight",
    "balete_forest_midnight.png": "colossal twisted Balete tree with hanging aerial roots, amber moon mist, and glowing fireflies in a jungle trail",
    "abandoned_chapel_corridor.png": "old dark stone provincial chapel interior with tall arched window moonlight and flickering altar candles",
    "provincial_highway_fog.png": "empty foggy provincial highway under a lone flickering amber sodium streetlight beside a waiting shed",
    "bunker_radio_room.png": "dark wooden provincial safehouse room with shuttered window and extinguished candle on table",
}

STORYBOARD_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "night_02_tikbalang_highway",
        "label": "Night 2: Tikbalang Highway",
        "title": "The Looping Highway",
        "night_number": 2,
        "continues_from_choice": "A",
        "dawn_countdown_start": "02:15",
        "storyboard_text": (
            "Beat 1: Since you chose A, at 3 A.M., you walked past the same rusted jeepney on the foggy highway for the third time. Your flashlight flickered over wet asphalt and tall sugarcane stalks swaying with zero wind.\n\n"
            "Beat 2: [Split Screen] If you took Choice B, you stayed inside the stone chapel beside flickering candles. Instead, you stepped blindly into the muddy tubuhan field.\n\n"
            "Beat 3: Pedro: Wait... look at that milepost in the mist! We never left the barangay road—flip your shirt inside out right now!\n\n"
            "Beat 4: [Whisper] Clara: Don't move... something tall is breathing right behind the rain-soaked leaves above my head.\n\n"
            "Beat 5: [Jumpscare] Two burning crimson eyes snapped open in the fog as the towering tikbalang stepped onto the road. Now decide: flip your shirt inside out, or sprint for the rusted jeepney."
        ),
    },
    {
        "id": "night_06_balete_kapre",
        "label": "Night 6: Balete Kapre",
        "title": "Cigar Smoke in the Balete Branches",
        "night_number": 6,
        "continues_from_choice": "A",
        "dawn_countdown_start": "02:30",
        "storyboard_text": (
            "Beat 1: You stayed off the main road and slipped into the balete trail after midnight. The rain suddenly smelled like burning tobacco.\n\n"
            "Beat 2: [Split Screen] If you took Choice B, you ran straight for the chapel candles. Instead, you hid beneath wet aerial roots.\n\n"
            "Beat 3: [Whisper] Maria: Stop breathing... ash just fell onto my shoulder from directly above us.\n\n"
            "Beat 4: [Jumpscare] Two burning amber eyes opened inside the canopy. The kapre stepped down. Now decide: drop the flashlight, or sprint blindly into the fog."
        ),
    },
    {
        "id": "night_07_highway_white_lady",
        "label": "Night 7: Waiting Shed",
        "title": "The Woman at the 3 AM Waiting Shed",
        "night_number": 7,
        "continues_from_choice": "B",
        "dawn_countdown_start": "02:05",
        "storyboard_text": (
            "Beat 1: The provincial highway went dead quiet under the flickering amber streetlight. A figure stood inside the waiting shed.\n\n"
            "Beat 2: [Split Screen] If you kept driving past the bridge, her reflection stayed in the mirror. Instead, the engine stalled right in the fog.\n\n"
            "Beat 3: [Whisper] Maria: Do not make eye contact... her white veil is closer to the windshield now.\n\n"
            "Beat 4: [Jumpscare] The white lady tapped cold fingernails against the glass. Now decide: honk the horn three times, or bolt toward the abandoned chapel."
        ),
    },
    {
        "id": "quick_test_10s",
        "label": "Quick 10s Live Test",
        "title": "Midnight Sari-Sari Knock",
        "night_number": 1,
        "continues_from_choice": None,
        "dawn_countdown_start": "01:15",
        "storyboard_text": (
            "Beat 1: Three sharp knocks hit the sari-sari steel shutter just past midnight.\n\n"
            "Beat 2: [Whisper] Maria: Do not answer the voice waiting in the rain."
        ),
    },
]


def _has_any_word(text: str, terms: tuple[str, ...]) -> bool:
    for term in terms:
        if re.search(rf"\b{re.escape(term)}\b", text):
            return True
    return False


def _pick_background(text_lower: str, tag_lower: str, default_bg: str = "sari_sari_midnight.png") -> str:
    combined = f"{tag_lower} {text_lower}"
    if _has_any_word(combined, ("bus", "aisle", "luggage rack", "rearview mirror", "bus seat", "emergency hammer")):
        return "abandoned_bus_interior.png"
    if _has_any_word(combined, ("tubuhan", "sugarcane", "cane")):
        return "tubuhan_sugarcane_field.png"
    if _has_any_word(combined, ("jeepney", "jeep", "rusted", "milepost")):
        return "highway_rusted_jeepney.png"
    if _has_any_word(combined, ("cemetery", "grave", "tomb", "mausoleum", "sementeryo")):
        return "cemetery_mausoleum_mist.png"
    if _has_any_word(combined, ("hospital", "ward", "clinic", "crib", "cradle")):
        return "abandoned_ward_corridor.png"
    if _has_any_word(combined, ("bedroom", "bed", "mosquito net", "kulambo", "pillow", "sleep")):
        return "provincial_bedroom_kulambo.png"
    if _has_any_word(combined, ("river", "boat", "bangka", "mangrove", "water", "ilog")):
        return "mangrove_river_bridge.png"
    if _has_any_word(combined, ("banana", "lower half", "sagingan")):
        return "banana_grove_moonlit.png"
    if _has_any_word(combined, ("steel bars", "rehas", "barred")):
        return "barred_steel_window.png"
    if _has_any_word(combined, ("seam", "ceiling", "first scratch")):
        return "tin_ceiling_closeup.png"
    if _has_any_word(combined, ("lantern", "barangay")):
        return "barangay_street_lantern.png"
    if _has_any_word(combined, ("balete", "forest", "woods", "branch", "branches", "root", "roots", "jungle", "kapre")):
        return "balete_forest_midnight.png"
    if _has_any_word(combined, ("chapel", "church", "altar", "candle", "candles", "corridor", "hallway", "school")):
        return "abandoned_chapel_corridor.png"
    if _has_any_word(combined, ("highway", "road", "waiting shed", "shed", "streetlight", "street light", "tricycle", "windshield", "engine", "bridge")):
        return "provincial_highway_fog.png"
    if _has_any_word(combined, ("roof", "tin", "rafter", "rafters", "nipa", "hut", "scratch", "scratches", "manananggal")):
        return "nipa_hut_tin_roof.png"
    if _has_any_word(combined, ("radio", "bunker", "frequency", "broadcast", "monitor")):
        return "bunker_radio_room.png"
    if _has_any_word(combined, ("sari-sari", "sari sari", "store", "shutter", "shop")):
        return "sari_sari_midnight.png"
    return default_bg


def _pick_monster(text_lower: str, tag_lower: str, full_story_lower: str = "") -> str | None:
    combined = f"{tag_lower} {text_lower}"
    for hay in (combined, full_story_lower):
        if _has_any_word(hay, ("tikbalang", "hooves", "horse")):
            return "tikbalang_shadow"
        if _has_any_word(hay, ("tiyanak", "baby", "crying infant")):
            return "tiyanak_shadow"
        if _has_any_word(hay, ("aswang",)):
            return "aswang_shadow"
        if _has_any_word(hay, ("duwende", "mound", "punso")):
            return "duwende_shadow"
        if _has_any_word(hay, ("kapre", "cigar", "tobacco")):
            return "kapre_shadow"
        if _has_any_word(hay, ("white lady", "kaperosa", "veil", "woman in white", "ghost")):
            return "white_lady"
        if _has_any_word(hay, ("manananggal", "severed", "wing", "wings")):
            return "manananggal_shadow"
    return None


def _pick_foley_sfx(text_lower: str, bg: str, is_first: bool) -> list[dict[str, Any]]:
    if _has_any_word(text_lower, ("tikbalang", "hooves", "horse", "milepost")):
        return [{"sfx_id": "hoof_steps.wav", "offset_sec": 0.20, "gain_db": -5.0}]
    if _has_any_word(text_lower, ("tubuhan", "sugarcane", "leaves", "stalks", "rustle")):
        return [{"sfx_id": "cane_rustle.wav", "offset_sec": 0.18, "gain_db": -6.0}]
    if _has_any_word(text_lower, ("jeepney", "engine", "stalled", "stalls")):
        return [{"sfx_id": "engine_stall.wav", "offset_sec": 0.25, "gain_db": -5.5}]
    if _has_any_word(text_lower, ("chapel", "cemetery", "bell", "grave", "mausoleum")):
        return [{"sfx_id": "distant_bell_toll.wav", "offset_sec": 0.18, "gain_db": -6.5}]
    if _has_any_word(text_lower, ("tiyanak", "baby", "crying", "scream")):
        return [{"sfx_id": "eerie_cry_echo.wav", "offset_sec": 0.22, "gain_db": -6.5}]
    if "roof" in bg or "tin" in bg:
        return [{"sfx_id": "tin_roof_scratch.wav", "offset_sec": 0.30, "gain_db": -5.5}]
    return [{"sfx_id": "heavy_knock.wav", "offset_sec": 0.30, "gain_db": -5.5}] if is_first else []


def _extract_red_keywords(text: str, exclude: set[str] | None = None) -> list[str]:
    found: list[str] = []
    seen: set[str] = set(exclude or set())
    for raw in text.split():
        clean = raw.lower().strip(".,!?;:\"'()*—…")
        if clean in _DANGER_WORDS and clean not in seen:
            seen.add(clean)
            found.append(clean)
            if len(found) >= 4:
                break
    return found


def _split_into_beats(raw_text: str) -> list[str]:
    text = raw_text.replace("\r\n", "\n").strip()
    if not text:
        return []
    blocks = [b.strip() for b in re.split(r"\n\s*---+\s*\n|\n\s*\n+", text) if b.strip()]
    if len(blocks) == 1:
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        if len(lines) >= 2:
            blocks = lines
    return blocks[:12]


def _split_long_beat_to_shots(beat_text: str) -> list[tuple[list[str], str, bool, str]]:
    """Expand a long beat (>16 words) into brisk single-sentence shots while preserving tags/speaker."""
    tags = [t.strip().lower() for t in _TAG_RE.findall(beat_text)]
    body = _TAG_RE.sub("", beat_text).strip()
    body = _BEAT_HEADER_RE.sub("", body).strip()
    body = _NUMBERED_RE.sub("", body).strip()

    explicit_speaker = ""
    sp_match = _SPEAKER_RE.match(body)
    if sp_match:
        raw_sp = sp_match.group(1).lower()
        explicit_speaker = "" if raw_sp == "narrator" else sanitize_episode_stem(raw_sp)
        body = body[sp_match.end() :].strip()

    body = re.sub(r"\s+", " ", body).strip()
    if not body:
        return []

    is_decide_whole = bool(re.search(r"(?i)\bnow(?:\s+you)?\s+decide\b", body))
    if len(body.split()) <= 11:
        return [(tags, explicit_speaker, bool(explicit_speaker), body)]

    # Split at sentence boundaries AND dramatic clause dashes/semicolons for brisk 2.2-3.3s pacing
    safe = re.sub(r"(?i)\b([ap])\.m\.", r"\1_M_", body)
    parts = [p.replace("_M_", ".M.").strip() for p in re.split(r"(?<=[.!?])\s+(?=[A-Z\"'])|(?<=—)\s+|(?<=;)\s+", safe) if p.strip()]
    # Further split any non-decision sentence > 15 words at a natural comma pause
    refined: list[str] = []
    for part in parts:
        words = part.split()
        if len(words) > 15 and not re.search(r"(?i)\bnow(?:\s+you)?\s+decide\b", part) and "," in part:
            mid_parts = [mp.strip() for mp in re.split(r"(?<=,)\s+", part, maxsplit=1) if mp.strip()]
            if len(mid_parts) == 2 and len(mid_parts[0].split()) >= 5 and len(mid_parts[1].split()) >= 5:
                refined.extend(mid_parts)
                continue
        refined.append(part)
    if len(refined) <= 1 and is_decide_whole:
        return [(tags, explicit_speaker, bool(explicit_speaker), body)]
    parts = refined if len(refined) > 1 else [body]

    shots: list[tuple[list[str], str, bool, str]] = []
    for p_idx, part in enumerate(parts):
        # Preserve jumpscare tag on monster reveal; keep "Now decide..." as final shot
        is_decide = bool(re.search(r"(?i)\bnow(?:\s+you)?\s+decide\b", part))
        sub_tags = list(tags)
        if is_decide:
            sub_tags = [t for t in sub_tags if "jumpscare" not in t] + ["ab_choice"]
        shots.append((sub_tags, explicit_speaker, bool(explicit_speaker), part))
    return shots


def _build_art_prompt(bg: str, shot_type: str, text: str, chars: list[dict[str, Any]], monster: str | None) -> str:
    del chars, monster
    env_desc = _BG_ENV_DESC.get(bg, bg.replace(".png", "").replace("_", " "))
    low = text.lower()
    if "bus" in low or "aisle" in low or "seat" in low:
        env_desc = "rusted abandoned Philippine provincial bus interior at 3 AM, torn vinyl seats, wet puddle aisle, flickering warm amber ceiling dome lamp, rain streaking cracked glass windows, open center aisle stage"
    elif "mirror" in low:
        env_desc = "stylized 3D macro close-up of a cracked wet rearview mirror inside a dark rusted Philippine provincial bus, faint dashboard glow and rain-streaked windshield behind"
    elif "luggage" in low or "rack" in low:
        env_desc = "rusted metal overhead luggage rack above torn seats inside a dark Philippine provincial bus, cold moonlight shaft and amber edge glow"
    elif "hammer" in low or "emergency" in low:
        env_desc = "red emergency hammer mounted beside a cracked wet bus window overlooking a dark foggy Philippine barangay road at midnight"

    angle_map = {
        "establishing_wide": "stylized 3D wide symmetrical establishing stage view, strong volumetric light beam cutting through rain mist",
        "medium_action": "stylized 3D 35mm medium environment stage, clear open floor space for animation, warm practical rim light against midnight shadows",
        "closeup_emotion": "stylized 3D soft-focus moody interior bokeh background stage illuminated by warm amber lamp and cool blue rainlight",
        "insert_detail": "stylized 3D macro object close-up with sharp wet specular textures and dramatic spotlighting",
        "pov_dread": "stylized 3D first-person deep corridor/aisle perspective looking forward into claustrophobic darkness illuminated by dim overhead lamp",
        "over_shoulder": "stylized 3D angled depth perspective along wet rusted walls and open aisle leading into deep shadows",
        "low_angle_reveal": "stylized 3D 18mm worm's-eye low-angle view looking up at rafters and dark ceiling with ominous moonlight backlighting",
        "high_angle_stalk": "stylized 3D high-corner downward security-angle stage view of empty wet floor and shadows",
        "ab_cliffhanger": "stylized 3D dramatic action stage background with moody rim lighting and rain haze",
    }
    angle = angle_map.get(shot_type, "stylized 3D horror environment stage")
    return f"{angle}, {env_desc}, EMPTY 3D stage background only, strictly no people, no humans, no faces, no monsters in frame"


_VALID_SHOT_TYPES = {
    "establishing_wide", "medium_action", "closeup_emotion", "insert_detail",
    "pov_dread", "over_shoulder", "low_angle_reveal", "high_angle_stalk", "ab_cliffhanger",
}
_VALID_FOCUS_MODES = {"deep", "rack_focus_in", "shallow_closeup", "vignette_pulse"}
_VALID_ANIM_PROPS = {"none", "swinging_lamp", "twitching_blanket_hand", "mirror_shadow_pass", "dripping_glass"}
_VALID_CAM_EFFECTS = {
    "static", "slow_push_in", "slow_zoom_in", "slow_pull_out", "slow_zoom_out",
    "crash_zoom", "pan_left", "pan_right", "pan_tilt_up", "dutch_tilt",
    "handheld_tremor", "jumpscare_lunge", "dolly_zoom_vertigo", "orbit_drift",
}
_VALID_TRANSITIONS = {"none", "fade_black", "glitch_cut", "whip_pan", "zoom_through"}
_VALID_EXPRS = {"neutral", "dread", "wide_panic", "whisper_tense", "scared", "alert"}
_VALID_EYES = {"look_camera", "look_up_roof", "look_left", "look_right"}
_VALID_PROPS = {"none", "lantern", "lantern_off", "flashlight", "salt_pouch", "warning_hand"}
_VALID_ACTIONS = {
    "idle_breathe", "walk_in_left", "walk_in_right", "walk_forward", "step_back_recoil",
    "crouch_hide", "sweep_flashlight", "turn_look", "point_warn", "sprint",
    "stalk_closer", "drop_lunge",
}
_VALID_FACINGS = {"front", "three_quarter_left", "three_quarter_right", "back_three_quarter"}
_VALID_POS = {"left", "center", "right"}
_VALID_SFX = {
    "hoof_steps.wav", "cane_rustle.wav", "engine_stall.wav", "distant_bell_toll.wav",
    "eerie_cry_echo.wav", "tin_roof_scratch.wav", "wood_rafter_creak.wav",
    "roof_breach_boom.wav", "heavy_knock.wav", "heartbeat.wav",
}


def _coerce_sfx(raw_id: str) -> str:
    s = str(raw_id or "").strip().lower()
    if s in _VALID_SFX:
        return s
    if any(k in s for k in ("hoof", "step", "gallop", "horse")):
        return "hoof_steps.wav"
    if any(k in s for k in ("cane", "leaf", "rustle", "bush")):
        return "cane_rustle.wav"
    if any(k in s for k in ("engine", "stall", "bus", "car")):
        return "engine_stall.wav"
    if any(k in s for k in ("bell", "chime", "chapel")):
        return "distant_bell_toll.wav"
    if any(k in s for k in ("cry", "scream", "baby", "wail", "shriek")):
        return "eerie_cry_echo.wav"
    if any(k in s for k in ("scratch", "scrape", "tin", "metal", "claw")):
        return "tin_roof_scratch.wav"
    if any(k in s for k in ("creak", "wood", "rafter", "door", "floor")):
        return "wood_rafter_creak.wav"
    if any(k in s for k in ("boom", "crash", "slam", "impact", "thud", "scare")):
        return "roof_breach_boom.wav"
    if any(k in s for k in ("heart", "pulse", "beat")):
        return "heartbeat.wav"
    return "heavy_knock.wav"


def _clamp_f(val: Any, lo: float, hi: float, default: float) -> float:
    try:
        return max(lo, min(hi, float(val)))
    except (TypeError, ValueError):
        return default


_VALID_EASINGS = {"smooth", "linear", "ease_in", "ease_out", "overshoot", "pendulum"}
_VALID_HEADWEAR = {"none", "guard_cap", "hood", "bandana", "salakot", "nurse_cap"}
_VALID_ARCHETYPES = {
    "auto", "quadruped_crawler", "headless_humanoid", "floating_spirit_orb",
    "winged_predator", "towering_brute", "crawling_imp",
}
_VALID_SHAPE_KINDS = {"rect", "round_rect", "ellipse", "polygon", "line", "wheel", "glow", "label"}


def _sanitize_keyframes(raw_kfs: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(raw_kfs, list):
        return out
    for kf in raw_kfs[:8]:
        if not isinstance(kf, dict):
            continue
        out.append(
            {
                "t": round(_clamp_f(kf.get("t"), 0.0, 1.0, 0.0), 3),
                "x": round(_clamp_f(kf.get("x"), -0.35, 1.35, 0.5), 3),
                "y": round(_clamp_f(kf.get("y"), -0.25, 1.25, 0.78), 3),
                "scale": round(_clamp_f(kf.get("scale"), 0.18, 2.8, 1.0), 3),
                "rot_deg": round(_clamp_f(kf.get("rot_deg"), -360.0, 360.0, 0.0), 1),
                "opacity": round(_clamp_f(kf.get("opacity"), 0.0, 1.0, 1.0), 2),
                "pose": str(kf.get("pose") or "auto").strip()[:28],
            }
        )
    return out


def _sanitize_dynamic_props(raw_props: Any) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not isinstance(raw_props, list):
        return out
    for pi, pr in enumerate(raw_props[:4]):
        if not isinstance(pr, dict):
            continue
        shapes_out: list[dict[str, Any]] = []
        for sh in (pr.get("shapes") or [])[:12]:
            if not isinstance(sh, dict):
                continue
            sk = str(sh.get("kind") or "round_rect").strip().lower()
            if sk not in _VALID_SHAPE_KINDS:
                sk = "round_rect"
            box_raw = sh.get("box") if isinstance(sh.get("box"), list) else []
            box = [round(_clamp_f(v, -20.0, 120.0, 50.0), 1) for v in box_raw[:4]]
            pts_raw = sh.get("points") if isinstance(sh.get("points"), list) else []
            pts = [
                [round(_clamp_f(pt[0], -20.0, 120.0, 50.0), 1), round(_clamp_f(pt[1], -20.0, 120.0, 50.0), 1)]
                for pt in pts_raw[:12]
                if isinstance(pt, list) and len(pt) >= 2
            ]
            shapes_out.append(
                {
                    "kind": sk,
                    "box": box,
                    "points": pts,
                    "fill": str(sh.get("fill") or "#3A4454").strip()[:14],
                    "outline": str(sh.get("outline") or "#080A10").strip()[:14],
                    "outline_w": int(_clamp_f(sh.get("outline_w"), 0, 14, 6)),
                    "alpha": int(_clamp_f(sh.get("alpha"), 0, 255, 255)),
                    "text": str(sh.get("text") or "").strip()[:30],
                    "spin_rpm": round(_clamp_f(sh.get("spin_rpm"), -360.0, 360.0, 0.0), 1),
                    "swing_deg": round(_clamp_f(sh.get("swing_deg"), -90.0, 90.0, 0.0), 1),
                }
            )
        easing = str(pr.get("easing") or "smooth").strip().lower()
        if easing not in _VALID_EASINGS:
            easing = "smooth"
        layer = str(pr.get("layer") or "behind_actors").strip().lower()
        if layer not in ("behind_actors", "in_front_actors"):
            layer = "behind_actors"
        out.append(
            {
                "prop_id": sanitize_episode_stem(str(pr.get("prop_id") or f"prop_{pi + 1}"))[:40] or f"prop_{pi + 1}",
                "layer": layer,
                "width_px": int(_clamp_f(pr.get("width_px"), 48, 1080, 320)),
                "height_px": int(_clamp_f(pr.get("height_px"), 48, 1400, 320)),
                "sprite_prompt": str(pr.get("sprite_prompt") or "").strip()[:380],
                "shapes": shapes_out,
                "keyframes": _sanitize_keyframes(pr.get("keyframes")),
                "easing": easing,
                "light_cone_deg": round(_clamp_f(pr.get("light_cone_deg"), -180.0, 180.0, 0.0), 1) if pr.get("light_cone_deg") is not None else None,
            }
        )
    return out


def _sanitize_llm_script_dict(raw_scenes: list[dict[str, Any]], night_number: int) -> list[dict[str, Any]]:
    """Coerce minor LLM enum/range mismatches so Gemini/Groq scripts reliably pass Pydantic."""
    del night_number
    cleaned: list[dict[str, Any]] = []
    for idx, sc in enumerate(raw_scenes):
        if not isinstance(sc, dict):
            continue
        raw_sid = str(sc.get("scene_id") or f"shot_{idx + 1:02d}")
        sid = sanitize_episode_stem(raw_sid)[:40] or f"shot_{idx + 1:02d}"

        bg = str(sc.get("background") or "").strip()
        if bg not in _BG_ENV_DESC:
            hint = f"{bg} {sc.get('image_prompt', '')}".lower()
            bg = _pick_background(hint, "", default_bg="barangay_street_lantern.png")

        shot_type = str(sc.get("shot_type") or "medium_action").strip().lower()
        if shot_type not in _VALID_SHOT_TYPES:
            shot_type = "medium_action"

        focus_mode = str(sc.get("focus_mode") or "deep").strip().lower()
        if focus_mode not in _VALID_FOCUS_MODES:
            focus_mode = "deep"

        anim_prop = str(sc.get("animated_prop") or "none").strip().lower()
        if anim_prop not in _VALID_ANIM_PROPS:
            anim_prop = "none"

        cam_raw = sc.get("camera") if isinstance(sc.get("camera"), dict) else {}
        cam_eff = str(cam_raw.get("effect") or "slow_push_in").strip().lower()
        if cam_eff not in _VALID_CAM_EFFECTS:
            cam_eff = "slow_push_in"
        cam = {
            "effect": cam_eff,
            "intensity": round(_clamp_f(cam_raw.get("intensity"), 0.04, 0.28, 0.11), 3),
            "dutch_deg": round(_clamp_f(cam_raw.get("dutch_deg"), -12.0, 12.0, 0.0), 2),
        }

        lit_raw = sc.get("lighting") if isinstance(sc.get("lighting"), dict) else {}
        flash_val = lit_raw.get("impact_flash_at_sec")
        lit = {
            "fog_density": round(_clamp_f(lit_raw.get("fog_density"), 0.0, 0.7, 0.22), 3),
            "flashlight_sweep": bool(lit_raw.get("flashlight_sweep", False)),
            "darkness_level": round(_clamp_f(lit_raw.get("darkness_level"), 0.0, 0.7, 0.16), 3),
            "impact_flash_at_sec": round(_clamp_f(flash_val, 0.05, 5.0, 0.45), 2) if flash_val is not None else None,
        }

        trans = str(sc.get("transition_in") or ("fade_black" if idx == 0 else "whip_pan")).strip().lower()
        if trans not in _VALID_TRANSITIONS:
            trans = "fade_black" if idx == 0 else "whip_pan"

        chars_out: list[dict[str, Any]] = []
        for ch in (sc.get("characters") or []):
            if not isinstance(ch, dict):
                continue
            cid = sanitize_episode_stem(str(ch.get("char_id") or "juan").lower()) or "juan"
            if cid in ("you", "player", "survivor", "protagonist", "man", "guy", "narrator", "hero"):
                cid = "juan"
            elif cid in ("woman", "girl", "female", "friend"):
                cid = "maria"
            pos = str(ch.get("position") or "center").strip().lower()
            if pos not in _VALID_POS:
                pos = "center"
            end_pos_raw = ch.get("end_position")
            end_pos = str(end_pos_raw).strip().lower() if end_pos_raw is not None else None
            if end_pos not in _VALID_POS:
                end_pos = None
            expr = str(ch.get("expression") or "dread").strip().lower()
            if expr not in _VALID_EXPRS:
                expr = "dread"
            eye = str(ch.get("eye_target") or "look_camera").strip().lower()
            if eye not in _VALID_EYES:
                eye = "look_camera"
            prop = str(ch.get("prop") or "none").strip().lower()
            if prop not in _VALID_PROPS:
                prop = "none"
            act = str(ch.get("action") or "idle_breathe").strip().lower()
            if act not in _VALID_ACTIONS:
                act = "idle_breathe"
            fac = str(ch.get("facing") or "three_quarter_right").strip().lower()
            if fac not in _VALID_FACINGS:
                fac = "three_quarter_right"
            end_sc_raw = ch.get("end_scale")
            ch_easing = str(ch.get("easing") or "smooth").strip().lower()
            if ch_easing not in _VALID_EASINGS:
                ch_easing = "smooth"
            outfit_raw = ch.get("outfit")
            outfit_clean = None
            if isinstance(outfit_raw, dict):
                hw = str(outfit_raw.get("headwear") or "none").strip().lower()
                if hw not in _VALID_HEADWEAR:
                    hw = "none"
                outfit_clean = {
                    "top_color": str(outfit_raw.get("top_color") or "").strip()[:14],
                    "accent_color": str(outfit_raw.get("accent_color") or "").strip()[:14],
                    "headwear": hw,
                    "hand_item": str(outfit_raw.get("hand_item") or "").strip()[:28],
                }
            cr_raw = ch.get("creature")
            cr_clean = None
            if isinstance(cr_raw, dict):
                arch = str(cr_raw.get("archetype") or "auto").strip().lower()
                if arch not in _VALID_ARCHETYPES:
                    arch = "auto"
                cr_clean = {
                    "archetype": arch,
                    "body_color": str(cr_raw.get("body_color") or "#8E96A4").strip()[:14],
                    "eye_color": str(cr_raw.get("eye_color") or "#FF3B30").strip()[:14],
                    "has_horns": bool(cr_raw.get("has_horns", False)),
                    "has_fangs": bool(cr_raw.get("has_fangs", True)),
                }
            chars_out.append(
                {
                    "char_id": cid,
                    "position": pos,
                    "end_position": end_pos,
                    "scale": round(_clamp_f(ch.get("scale"), 0.35, 2.4, 0.92), 2),
                    "end_scale": round(_clamp_f(end_sc_raw, 0.35, 2.4, 1.0), 2) if end_sc_raw is not None else None,
                    "expression": expr,
                    "eye_target": eye,
                    "prop": prop,
                    "action": act,
                    "facing": fac,
                    "keyframes": _sanitize_keyframes(ch.get("keyframes")),
                    "easing": ch_easing,
                    "outfit": outfit_clean,
                    "creature": cr_clean,
                    "flip_x": bool(ch.get("flip_x", False)),
                }
            )

        sfx_out: list[dict[str, Any]] = []
        for tr in (sc.get("sfx_triggers") or []):
            if not isinstance(tr, dict):
                continue
            sfx_out.append(
                {
                    "sfx_id": _coerce_sfx(str(tr.get("sfx_id") or "")),
                    "offset_sec": round(_clamp_f(tr.get("offset_sec"), 0.0, 4.0, 0.15), 2),
                    "gain_db": round(_clamp_f(tr.get("gain_db"), -36.0, 3.0, -5.5), 1),
                }
            )

        dlg_out: list[dict[str, Any]] = []
        for ln in (sc.get("dialogue") or []):
            if not isinstance(ln, dict):
                continue
            txt = str(ln.get("text") or "").strip()[:480]
            if not txt:
                continue
            sp = str(ln.get("speaker") or "narrator").strip()[:60]
            deliv = str(ln.get("delivery") or "baritone").strip().lower()
            if deliv not in ("baritone", "urgent", "whisper"):
                deliv = "baritone"
            is_narr = ln.get("is_narrator")
            if is_narr is None:
                is_narr = sp.lower() == "narrator" or bool(re.search(r"(?i)\b(you|your)\b", txt))
            elif sp.lower() == "narrator":
                is_narr = True
            dlg_out.append(
                {
                    "speaker": sp,
                    "text": txt,
                    "delivery": deliv,
                    "is_narrator": bool(is_narr),
                    "whisper_silence_cut": bool(ln.get("whisper_silence_cut", deliv == "whisper")),
                    "red_keywords": [str(k) for k in (ln.get("red_keywords") or []) if str(k).strip()][:4],
                    "cyan_keywords": [str(k) for k in (ln.get("cyan_keywords") or []) if str(k).strip()][:3],
                    "amber_keywords": [str(k) for k in (ln.get("amber_keywords") or []) if str(k).strip()][:3],
                    "voice": "default",
                    "speed": round(_clamp_f(ln.get("speed"), 0.80, 1.35, 1.02), 2),
                    "pause_after_sec": round(_clamp_f(ln.get("pause_after_sec"), 0.0, 1.5, 0.12), 2),
                }
            )
        if not dlg_out:
            continue

        ec_raw = sc.get("ending_choice") if isinstance(sc.get("ending_choice"), dict) else {}
        ec_enabled = bool(ec_raw.get("enabled", False))
        ec = {
            "enabled": ec_enabled,
            "option_a_label": str(ec_raw.get("option_a_label") or "[A] CHOICE A").strip()[:62],
            "option_b_label": str(ec_raw.get("option_b_label") or "[B] CHOICE B").strip()[:62],
            "cta_text": str(ec_raw.get("cta_text") or "COMMENT A OR B").strip()[:34],
            "option_a_trigger_word": str(ec_raw.get("option_a_trigger_word") or "salt").strip()[:30],
            "option_b_trigger_word": str(ec_raw.get("option_b_trigger_word") or "sprint").strip()[:30],
            "sting_tail_sec": round(_clamp_f(ec_raw.get("sting_tail_sec"), 0.90, 2.5, 1.25), 2),
            "panel_a_prompt": str(ec_raw.get("panel_a_prompt") or "")[:580],
            "panel_b_prompt": str(ec_raw.get("panel_b_prompt") or "")[:580],
        }

        cleaned.append(
            {
                "scene_id": sid,
                "background": bg,
                "shot_type": shot_type,
                "focus_mode": focus_mode,
                "animated_prop": anim_prop,
                "image_prompt": str(sc.get("image_prompt") or "")[:780],
                "action_prompt": "",
                "ambient_sfx": "rain_ambience.wav",
                "ambient_gain_db": -20.0,
                "drone_sfx": "horror_drone_low.wav",
                "drone_gain_db": -20.0,
                "riser_swell": bool(sc.get("riser_swell", shot_type == "low_angle_reveal")),
                "camera": cam,
                "lighting": lit,
                "ending_choice": ec,
                "transition_in": trans,
                "sfx_triggers": sfx_out,
                "characters": chars_out,
                "dynamic_props": _sanitize_dynamic_props(sc.get("dynamic_props")),
                "dialogue": dlg_out,
            }
        )
    return cleaned


def _detect_episode_cast(raw_beats: list[str]) -> tuple[str, str]:
    male_lead = "juan"
    female_lead = "maria"
    found_m: list[str] = []
    found_f: list[str] = []
    for beat in raw_beats:
        b = _TAG_RE.sub("", _BEAT_HEADER_RE.sub("", beat)).strip()
        m = _SPEAKER_RE.match(b)
        if not m:
            continue
        sp = sanitize_episode_stem(m.group(1).lower())
        if sp in ("narrator", "choice", "beat", "scene"):
            continue
        is_fem = sp in _FEMALE_NAMES or (sp.endswith(("a", "ia", "na", "ra")) and sp not in ("joshua", "kuya"))
        if is_fem and sp not in found_f:
            found_f.append(sp)
        elif not is_fem and sp not in found_m:
            found_m.append(sp)
    if found_m:
        male_lead = found_m[0]
    if found_f:
        female_lead = found_f[0]
    return male_lead, female_lead


def _compile_storyboard_local(sub: StoryboardSubmission) -> EpisodeScript:
    raw_beats = _split_into_beats(sub.storyboard_text)
    if not raw_beats:
        raise ValueError("Storyboard text is empty. Add at least one beat or sentence.")

    lead_male, lead_female = _detect_episode_cast(raw_beats)
    story_has_flashlight = "flashlight" in sub.storyboard_text.lower()
    full_story_lower = sub.storyboard_text.lower()

    first_clean = _TAG_RE.sub("", _BEAT_HEADER_RE.sub("", raw_beats[0])).strip()
    title = sub.title.strip() or (first_clean[:54].rstrip(".,;:") + ("…" if len(first_clean) > 54 else ""))
    if sub.episode_id and sub.episode_id.strip():
        ep_stem = sanitize_episode_stem(sub.episode_id)
    else:
        slug = sanitize_episode_stem(title.lower().replace(" ", "_"))[:38].strip("_")
        ep_stem = f"night_{sub.night_number:02d}_{slug or 'storyboard'}"

    expanded: list[tuple[list[str], str, bool, str]] = []
    for beat in raw_beats:
        expanded.extend(_split_long_beat_to_shots(beat))
    if not expanded:
        raise ValueError("No spoken beats could be parsed from the storyboard.")

    start_dawn_sec = max(30, parse_mmss(sub.dawn_countdown_start))
    scenes: list[dict[str, Any]] = []
    total_words = 0
    prev_outdoor_bg = "barangay_street_lantern.png"
    prev_shot_type = ""

    for idx, (tags, sp_name, is_named_dialogue, body) in enumerate(expanded):
        tag_str = " ".join(tags)
        if idx == 0 and sub.continues_from_choice in ("A", "B"):
            expected = f"since you chose {sub.continues_from_choice.lower()}"
            if expected not in body.lower():
                lf = body[0].lower() + body[1:] if len(body) > 1 and not body[:2].isupper() else body
                body = f"Since you chose {sub.continues_from_choice}, {lf}"

        body_lower = body.lower()
        is_last = idx == len(expanded) - 1
        has_ab_dilemma = ("ab_choice" in tags) or (is_last and bool(re.search(r"\bdecide\b.*\bor\b", body_lower)))
        is_whisper = any(k in f"{tag_str} {body_lower}" for k in ("whisper", "stop breathing", "hold your breath", "don't move", "quiet", "shh"))
        is_split = (not has_ab_dilemma) and (any(k in f"{tag_str} {body_lower}" for k in ("split", "if you took choice")) and idx > 0)
        is_jumpscare = (not has_ab_dilemma) and (("jumpscare" in tag_str) or ("impact" in tag_str))

        # Choose active background & preserve outdoor continuity!
        panel_a_bg: str | None = None
        if is_split and "instead" in body_lower:
            parts_sp = re.split(r"(?i)\binstead\s*,?\s*", body_lower, maxsplit=1)
            panel_a_bg = _pick_background(parts_sp[0], "", default_bg="abandoned_chapel_corridor.png")
            bg = _pick_background(parts_sp[1], tag_str, default_bg=prev_outdoor_bg)
        else:
            bg = _pick_background(body_lower, tag_str, default_bg=prev_outdoor_bg)
        if any(k in bg for k in ("highway", "tubuhan", "banana", "balete", "cemetery", "street", "river")):
            prev_outdoor_bg = bg

        monster = _pick_monster(body_lower, tag_str, full_story_lower if is_jumpscare else "")

        # Speaker & strict narrator gate (2nd-person narration NEVER flaps character lips!)
        if is_named_dialogue and sp_name:
            speaker = sp_name
            is_narrator = False
        elif is_whisper and not has_ab_dilemma:
            speaker = lead_female
            is_narrator = False
        else:
            speaker = "narrator"
            is_narrator = True

        # Prop continuity
        if "lantern" in body_lower or "gasera" in body_lower:
            lead_prop = "lantern"
        elif story_has_flashlight or "flashlight" in body_lower:
            lead_prop = "flashlight"
        else:
            lead_prop = "none"

        # Delivery mode
        if is_whisper:
            delivery, speed, pause = "whisper", 0.94, 0.22
        elif is_jumpscare or is_split or has_ab_dilemma:
            delivery, speed, pause = "urgent", 1.05, 0.16
        else:
            delivery, speed, pause = "baritone", 1.01, 0.15

        # Animated moving environment prop matching spoken action
        if "blanket" in body_lower:
            animated_prop = "twitching_blanket_hand"
        elif "mirror" in body_lower or "reflection" in body_lower:
            animated_prop = "mirror_shadow_pass"
        elif "lamp" in body_lower or "dome" in body_lower or "bulb" in body_lower or "light" in body_lower:
            animated_prop = "swinging_lamp"
        elif "rain" in body_lower or "glass" in body_lower or "window" in body_lower:
            animated_prop = "dripping_glass"
        else:
            animated_prop = "swinging_lamp" if idx % 4 == 0 else "none"

        # Characters using consistent episode cast with REAL 2D locomotion & facing!
        characters: list[dict[str, Any]]
        if is_jumpscare and monster:
            characters = [
                {
                    "char_id": monster,
                    "position": "center",
                    "end_position": "center",
                    "scale": 0.56,
                    "end_scale": 1.38,
                    "expression": "wide_panic",
                    "eye_target": "look_camera",
                    "prop": "none",
                    "action": "drop_lunge",
                    "facing": "front",
                }
            ]
        elif has_ab_dilemma:
            characters = []
        elif animated_prop in ("twitching_blanket_hand", "mirror_shadow_pass"):
            # Let the moving 2D prop shine unobstructed in macro inserts
            characters = []
        elif is_split:
            characters = [
                {"char_id": lead_female, "position": "left", "end_position": "left", "scale": 0.84, "end_scale": 0.90, "expression": "dread", "eye_target": "look_right", "prop": "warning_hand", "action": "crouch_hide", "facing": "three_quarter_right"},
                {"char_id": lead_male, "position": "right", "end_position": "right", "scale": 0.84, "end_scale": 0.94, "expression": "dread", "eye_target": "look_left", "prop": lead_prop, "action": "sweep_flashlight" if lead_prop == "flashlight" else "turn_look", "facing": "three_quarter_left"},
            ]
        elif is_whisper:
            characters = [
                {
                    "char_id": speaker if speaker != "narrator" else lead_female,
                    "position": "center",
                    "end_position": "left",
                    "scale": 0.95,
                    "end_scale": 1.06,
                    "expression": "whisper_tense",
                    "eye_target": "look_up_roof",
                    "prop": "warning_hand",
                    "action": "crouch_hide",
                    "facing": "three_quarter_right",
                }
            ]
        else:
            active_char = speaker if speaker != "narrator" else lead_male
            if idx == 0:
                ch_act, pos_s, pos_e, sc_s, sc_e, fac = "walk_in_left", "left", "center", 0.78, 0.94, "three_quarter_right"
            elif any(k in body_lower for k in ("step inside", "walk", "approached", "moved")):
                ch_act, pos_s, pos_e, sc_s, sc_e, fac = "walk_forward", "center", "center", 0.74, 1.08, "back_three_quarter"
            elif any(k in body_lower for k in ("stumble", "back", "stopped dead", "freeze", "retreat")):
                ch_act, pos_s, pos_e, sc_s, sc_e, fac = "step_back_recoil", "center", "left", 1.02, 0.90, "three_quarter_right"
            elif any(k in body_lower for k in ("beam", "flashlight", "cuts across", "search")):
                ch_act, pos_s, pos_e, sc_s, sc_e, fac = "sweep_flashlight", "left", "center", 0.92, 0.96, "three_quarter_right"
            elif any(k in body_lower for k in ("run", "sprint", "bolt")):
                ch_act, pos_s, pos_e, sc_s, sc_e, fac = "sprint", "left", "right", 0.88, 0.94, "three_quarter_right"
            else:
                ch_act, pos_s, pos_e, sc_s, sc_e, fac = ("turn_look", "center", "center", 0.90, 0.98, "three_quarter_left") if idx % 2 else ("walk_forward", "left", "center", 0.82, 0.96, "three_quarter_right")
            characters = [
                {
                    "char_id": active_char,
                    "position": pos_s,
                    "end_position": pos_e,
                    "scale": sc_s,
                    "end_scale": sc_e,
                    "expression": "wide_panic" if is_named_dialogue else "dread",
                    "eye_target": "look_left" if idx % 2 else "look_right",
                    "prop": "warning_hand" if is_named_dialogue else lead_prop,
                    "action": ch_act,
                    "facing": fac,
                }
            ]

        # Varied 8-angle cinema shot grammar & focus modes (never repeat shot_type twice!)
        if has_ab_dilemma:
            shot_type, focus_mode = "ab_cliffhanger", "deep"
        elif is_jumpscare:
            shot_type, focus_mode = "low_angle_reveal", "rack_focus_in"
        elif is_whisper:
            shot_type, focus_mode = "closeup_emotion", "vignette_pulse"
        elif any(k in body_lower for k in ("mirror", "blanket", "scratch", "clock", "blood", "footprint", "door", "window", "phone")):
            shot_type = "insert_detail" if prev_shot_type != "insert_detail" else "over_shoulder"
            focus_mode = "shallow_closeup"
        elif idx == 0:
            shot_type, focus_mode = "establishing_wide", "rack_focus_in"
        elif "flashlight" in body_lower or "beam" in body_lower or "milepost" in body_lower:
            shot_type, focus_mode = ("pov_dread" if prev_shot_type != "pov_dread" else "over_shoulder"), "shallow_closeup"
        else:
            cycle_shots = ("over_shoulder", "medium_action", "high_angle_stalk", "closeup_emotion", "low_angle_reveal")
            shot_type = cycle_shots[idx % len(cycle_shots)]
            if shot_type == prev_shot_type:
                shot_type = cycle_shots[(idx + 1) % len(cycle_shots)]
            focus_mode = "deep" if shot_type in ("medium_action", "high_angle_stalk") else "shallow_closeup"
        prev_shot_type = shot_type

        # Dynamic Camera & Seamless Transitions (Whip-Pan / Zoom-Through / Dolly-Zoom)
        if is_jumpscare:
            camera = {"effect": "jumpscare_lunge", "intensity": 0.22, "dutch_deg": -4.0}
            lighting = {"fog_density": 0.24, "darkness_level": 0.16, "flashlight_sweep": False, "impact_flash_at_sec": 0.48}
            transition = "glitch_cut"
            sfx = _pick_foley_sfx(body_lower, bg, False) + [{"sfx_id": "roof_breach_boom.wav", "offset_sec": 0.48, "gain_db": -2.5}]
        elif has_ab_dilemma:
            camera = {"effect": "handheld_tremor", "intensity": 0.10, "dutch_deg": 0.0}
            lighting = {"fog_density": 0.20, "darkness_level": 0.20, "flashlight_sweep": False}
            transition = "whip_pan"
            sfx = [{"sfx_id": "heartbeat.wav", "offset_sec": 0.20, "gain_db": -5.5}]
        elif is_whisper:
            camera = {"effect": "dolly_zoom_vertigo", "intensity": 0.14, "dutch_deg": 0.0}
            lighting = {"fog_density": 0.28, "darkness_level": 0.28, "flashlight_sweep": True}
            transition = "zoom_through"
            sfx = [{"sfx_id": "heartbeat.wav", "offset_sec": 0.15, "gain_db": -7.0}] + _pick_foley_sfx(body_lower, bg, False)
        else:
            eff = ("slow_push_in", "orbit_drift", "pan_tilt_up", "dutch_tilt", "crash_zoom", "pan_left")[idx % 6]
            camera = {"effect": eff, "intensity": 0.13, "dutch_deg": 3.0 if eff == "dutch_tilt" else 0.0}
            lighting = {"fog_density": 0.22, "darkness_level": 0.18, "flashlight_sweep": "flashlight" in body_lower}
            transition = "fade_black" if idx == 0 else (("zoom_through" if shot_type in ("insert_detail", "closeup_emotion") else "whip_pan"))
            sfx = _pick_foley_sfx(body_lower, bg, idx == 0)

        # Ending A/B choice metadata & bespoke panel art prompts (word-safe auto-fit labels!)
        ab_m = re.search(r"(?i)\bnow(?:\s+you)?\s+decide\s*:\s*([^,.;!?]+?)\s*,?\s+or\s+([^.!?]+)", body)
        cyan_kws: list[str] = []
        amber_kws: list[str] = []
        if ab_m:
            opt_a, opt_b = ab_m.group(1).strip(), ab_m.group(2).strip()
            a_lbl = _smart_choice_badge("[A]", opt_a, max_chars=44)
            b_lbl = _smart_choice_badge("[B]", opt_b, max_chars=44)
            a_trig = next((w.lower().strip(".,!?") for w in opt_a.split() if len(w) >= 3 and w.lower() not in {"the", "for", "your", "out", "into"}), "flip")
            b_trig = next((w.lower().strip(".,!?") for w in opt_b.split() if len(w) >= 3 and w.lower() not in {"the", "for", "your", "out", "into"}), "sprint")
            cyan_kws = [a_trig]
            amber_kws = [b_trig]
            env_ctx = _BG_ENV_DESC.get(bg, bg.replace("_", " "))
            pa_prompt = f"stylized 3D horror stage background of {opt_a} inside {env_ctx}, bright cyan rim lighting, wet rain reflections, EMPTY 3D stage only, strictly no people or humans"
            pb_prompt = f"stylized 3D horror stage background of {opt_b} inside {env_ctx}, glowing amber rim lighting, misty atmosphere, EMPTY 3D stage only, strictly no people or humans"
        else:
            a_lbl, b_lbl, a_trig, b_trig, pa_prompt, pb_prompt = "[A] CHOICE A", "[B] CHOICE B", "salt", "sprint", "", ""

        ending_choice = {
            "enabled": has_ab_dilemma,
            "option_a_label": a_lbl,
            "option_b_label": b_lbl,
            "cta_text": "COMMENT A OR B",
            "option_a_trigger_word": a_trig,
            "option_b_trigger_word": b_trig,
            "sting_tail_sec": 1.20,
            "panel_a_prompt": pa_prompt,
            "panel_b_prompt": pb_prompt,
        }

        # Replace confusing mid-episode "OTHER PATH — FROZEN" boxes with clean full-screen cutaway shots!
        split_spec = {
            "enabled": False,
            "layout": "top_bottom",
            "panel_a_background": None,
            "panel_a_char_id": None,
            "panel_a_label": "OTHER PATH — FROZEN",
            "panel_b_label": "ACTIVE — YOUR PATH",
        }

        img_prompt = _build_art_prompt(bg, shot_type, body, characters, monster)
        act_prompt = ""
        exclude_red = set(cyan_kws + amber_kws)
        total_words += len(body.split())

        scenes.append(
            {
                "scene_id": f"shot_{idx + 1:02d}_{'cliffhanger' if has_ab_dilemma else ('reveal' if is_jumpscare else ('whisper' if is_whisper else shot_type[:8]))}",
                "background": bg,
                "shot_type": shot_type,
                "focus_mode": focus_mode,
                "animated_prop": animated_prop,
                "image_prompt": img_prompt,
                "action_prompt": act_prompt,
                "ambient_sfx": "rain_ambience.wav",
                "ambient_gain_db": -20.0,
                "drone_sfx": "horror_drone_low.wav",
                "drone_gain_db": -20.0,
                "riser_swell": is_jumpscare,
                "camera": camera,
                "lighting": lighting,
                "split_screen": split_spec,
                "ending_choice": ending_choice,
                "transition_in": transition,
                "sfx_triggers": sfx,
                "characters": characters,
                "dialogue": [
                    {
                        "speaker": speaker,
                        "is_narrator": is_narrator,
                        "text": body,
                        "delivery": delivery,
                        "whisper_silence_cut": is_whisper,
                        "red_keywords": _extract_red_keywords(body, exclude=exclude_red),
                        "cyan_keywords": cyan_kws,
                        "amber_keywords": amber_kws,
                        "speed": speed,
                        "pause_after_sec": pause,
                    }
                ],
            }
        )

    return EpisodeScript(
        episode_id=ep_stem,
        title=title,
        subtitle="Hatinggabi Survival",
        night_number=sub.night_number,
        dawn_countdown_start=format_mmss(start_dawn_sec),
        continues_from_choice=sub.continues_from_choice,
        max_word_cap=max(220, total_words + 35),
        tts_engine=sub.tts_engine,
        caption_style="horror_3color",
        scenes=scenes,
    )


def compile_storyboard(sub: StoryboardSubmission, project_root: Path | None = None) -> EpisodeScript:
    """Direct storyboard via free-tier LLM Cinematographer if configured, else smart local director."""
    ai_settings = load_ai_settings(project_root)
    LAST_DIRECTOR_INFO["used"] = "offline_template"
    LAST_DIRECTOR_INFO["note"] = "AI director OFF (LLM provider / art mode offline) -> offline template used."
    if ai_settings.art_mode != "offline_noir" and ai_settings.llm_provider != "offline":
        LAST_DIRECTOR_INFO["note"] = "WARNING: AI director failed (no key, rate limit, or bad JSON) -> offline template used."
        llm_data = direct_storyboard_with_llm(sub, ai_settings)
        if llm_data and isinstance(llm_data.get("scenes"), list) and llm_data["scenes"]:
            try:
                raw_title = str(llm_data.get("title") or sub.title or "Untitled").strip()[:120]
                slug = sanitize_episode_stem(raw_title.lower().replace(" ", "_"))[:38].strip("_")
                ep_stem = sanitize_episode_stem(sub.episode_id) if sub.episode_id else f"night_{sub.night_number:02d}_{slug or 'storyboard'}"
                scenes = _sanitize_llm_script_dict(llm_data["scenes"], sub.night_number)
                if len(scenes) < 6:
                    raise ValueError(f"LLM returned too few valid scenes ({len(scenes)}).")
                # Enforce Law 13 bridge on scene 1 if needed
                if sub.continues_from_choice in ("A", "B") and scenes[0].get("dialogue"):
                    txt0 = str(scenes[0]["dialogue"][0].get("text", ""))
                    if f"since you chose {sub.continues_from_choice.lower()}" not in txt0.lower():
                        scenes[0]["dialogue"][0]["text"] = f"Since you chose {sub.continues_from_choice}, {txt0[0].lower() + txt0[1:] if len(txt0) > 1 else txt0}"
                total_words = sum(
                    len(str(ln.get("text", "")).split())
                    for sc in scenes
                    for ln in (sc.get("dialogue") or [])
                )
                script = EpisodeScript.model_validate(
                    {
                        "episode_id": ep_stem,
                        "title": raw_title,
                        "subtitle": "Hatinggabi Survival",
                        "night_number": sub.night_number,
                        "dawn_countdown_start": sub.dawn_countdown_start,
                        "continues_from_choice": sub.continues_from_choice,
                        "max_word_cap": max(220, total_words + 40),
                        "tts_engine": sub.tts_engine,
                        "caption_style": "horror_3color",
                        "scenes": scenes,
                    }
                )
                LAST_DIRECTOR_INFO["used"] = "ai_llm"
                LAST_DIRECTOR_INFO["note"] = f"AI director wrote {len(script.scenes)} shots."
                return script
            except Exception:
                LAST_DIRECTOR_INFO["note"] = "WARNING: AI director returned an invalid script -> offline template used."
    return _compile_storyboard_local(sub)
