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
    env_desc = _BG_ENV_DESC.get(bg, bg.replace(".png", "").replace("_", " "))
    low = text.lower()
    if "bus" in low:
        env_desc = "rusted abandoned Philippine provincial bus interior at 3 AM, torn vinyl seats, wet puddle aisle, flickering warm amber ceiling dome lamp, rain streaking cracked glass windows"
    elif "mirror" in low:
        env_desc = "cracked wet rearview mirror inside dark rusted Philippine provincial bus, dashboard glow and rain-streaked windshield behind"
    elif "luggage" in low or "rack" in low:
        env_desc = "rusted metal overhead luggage rack above torn seats inside dark Philippine provincial bus, cold moonlight and flashlight edge glow"

    angle_map = {
        "establishing_wide": "low symmetrical wide 3D perspective establishing shot, volumetric light beam cutting through rain mist",
        "medium_action": "dynamic 35mm 3D medium tracking shot, bright warm practical rim light against deep midnight shadows",
        "closeup_emotion": "tight 85mm 3D close-up on terrified Filipino survivor face with glistening sweat and wide eyes reflecting amber light, shallow depth of field",
        "insert_detail": "extreme macro 3D object close-up with razor-sharp wet specular detail and dramatic spotlighting",
        "pov_dread": "first-person POV hands gripping bright white LED flashlight beam slicing into claustrophobic darkness",
        "over_shoulder": "claustrophobic over-the-shoulder 3D camera angle behind soaked survivor staring toward threat in the shadows",
        "low_angle_reveal": "18mm worm's-eye low-angle upward tilt reveal with ominous overhead backlighting",
        "high_angle_stalk": "eerie high-corner rafters downward 3D surveillance angle isolating survivor below",
        "ab_cliffhanger": "high-tension 3D thriller split action framing facing imminent supernatural threat",
    }
    angle = angle_map.get(shot_type, "cinematic 3D horror shot")
    char_desc_map = {
        "maria": "young Filipina woman in soaked dark-teal cardigan with dark ponytail",
        "juan": "young Filipino man in rain-soaked olive field jacket",
    }
    subj_parts = [char_desc_map.get(c["char_id"], c["char_id"].replace("_", " ")) for c in chars]
    subjects = ", ".join(subj_parts) if subj_parts else "ominous unoccupied foreground detail"
    if monster:
        subjects += f", terrifying 3D Philippine folklore {monster.replace('_shadow', '').replace('_', ' ')} with glistening fangs and glowing eyes emerging from shadow"
    clean_beat = re.sub(r"\s+", " ", text)[:140]
    return f"{angle}, {env_desc}, subject: {subjects}, dramatic scene action: {clean_beat}"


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

        # Characters using consistent episode cast!
        characters: list[dict[str, Any]]
        if is_jumpscare and monster:
            characters = [{"char_id": monster, "position": "center", "scale": 1.18, "expression": "wide_panic", "eye_target": "look_camera", "prop": "none"}]
        elif has_ab_dilemma:
            characters = []
        elif is_split:
            characters = [
                {"char_id": lead_female, "position": "left", "scale": 0.90, "expression": "dread", "eye_target": "look_left", "prop": "none"},
                {"char_id": lead_male, "position": "right", "scale": 0.90, "expression": "dread", "eye_target": "look_right", "prop": lead_prop},
            ]
        elif is_whisper:
            characters = [{"char_id": speaker if speaker != "narrator" else lead_female, "position": "center", "scale": 1.02, "expression": "whisper_tense", "eye_target": "look_up_roof", "prop": "warning_hand"}]
        else:
            active_char = speaker if speaker != "narrator" else lead_male
            characters = [{"char_id": active_char, "position": "center", "scale": 1.0, "expression": "wide_panic" if is_named_dialogue else "dread", "eye_target": "look_left" if idx % 2 else "look_right", "prop": "warning_hand" if is_named_dialogue else lead_prop}]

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
            pa_prompt = f"dramatic 3D horror action shot with bright cyan rim lighting, terrified Filipino survivor {opt_a} inside {env_ctx}, wet rain reflections"
            pb_prompt = f"dramatic 3D horror action shot with glowing amber rim lighting, panicked Filipino survivor {opt_b} inside {env_ctx}, dynamic motion energy"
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
        if is_jumpscare or (shot_type in ("low_angle_reveal", "insert_detail") and idx % 3 == 1):
            act_prompt = f"{img_prompt}, SUDDEN ACTION 1 SECOND LATER: threat lunging sharply closer into foreground light with razor focus and intense crimson highlight"
        exclude_red = set(cyan_kws + amber_kws)
        total_words += len(body.split())

        scenes.append(
            {
                "scene_id": f"shot_{idx + 1:02d}_{'cliffhanger' if has_ab_dilemma else ('reveal' if is_jumpscare else ('whisper' if is_whisper else shot_type[:8]))}",
                "background": bg,
                "shot_type": shot_type,
                "focus_mode": focus_mode,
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
                scenes = llm_data["scenes"]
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
