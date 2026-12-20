"""Local Storyboard-to-Episode Compiler for hatinggabi-studio.

Lets the user submit ONLY plain-text storyboard beats — the Director compiles
them automatically into a Gate-1-compliant 1080x1920 @ 30fps `EpisodeScript`:
- Infers Philippine folklore backgrounds & real-alpha entity sprites
- Injects mandatory Law 13 ("Since you chose [A/B]...") spoken bridge
- Auto-wires monotonic `MM:SS` `DAWN IN` countdown timers
- Detects `[Whisper]` / breath cues -> dead-silence cuts + flashlight sweep
- Detects `[Split Screen]` / choice-comparison beats
- Detects `[Jumpscare]` / monster reveals -> lunge camera + RGB impact flash
- Highlights horror danger words for 3-color verbatim captions
- ZERO external LLM calls, ZERO rate limits, 100% local & deterministic.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from src.schema import (
    EpisodeScript,
    StoryboardSubmission,
    format_mmss,
    parse_mmss,
    sanitize_episode_stem,
)

_TAG_RE = re.compile(r"\[([^\]]+)\]")
_BEAT_HEADER_RE = re.compile(
    r"^\s*(?:beat|panel|scene|shot)\s*\d*\s*[:.\-–—]\s*",
    re.IGNORECASE,
)
_NUMBERED_RE = re.compile(r"^\s*\d+\s*[\).:-]\s+")
_SPEAKER_RE = re.compile(r"^(juan|maria|narrator)\s*:\s*", re.IGNORECASE)

_DANGER_WORDS: set[str] = {
    "midnight", "knock", "knocks", "scratch", "scratches", "blood",
    "blind", "breath", "breathing", "dead", "die", "lock", "run", "sprint",
    "salt", "dark", "darkness", "crack", "open", "killed", "stopped", "barking",
    "manananggal", "aswang", "kapre", "white", "lady", "veil", "balete",
    "smoke", "cigar", "ash", "ember", "shadow", "eyes", "scream", "whisper",
    "stop", "door", "roof", "tin", "bars", "steel", "alone", "corrugated",
    "cold", "candle", "chapel", "highway", "waiting", "shed", "fog", "voice",
    "grave", "claw", "wing", "wings", "torn", "tore", "bite", "seam",
}

STORYBOARD_TEMPLATES: list[dict[str, Any]] = [
    {
        "id": "night_06_balete_kapre",
        "label": "Night 6: Balete Kapre",
        "title": "Cigar Smoke in the Balete Branches",
        "night_number": 6,
        "continues_from_choice": "A",
        "dawn_countdown_start": "02:30",
        "storyboard_text": (
            "Beat 1: Juan: You stayed off the main road and slipped into the balete trail after midnight. The rain suddenly smelled like burning tobacco.\n\n"
            "Beat 2: [Split Screen] Juan: If you took Choice B, you ran straight for the chapel candles. Instead, you hid beneath wet aerial roots.\n\n"
            "Beat 3: [Whisper] Maria: Stop breathing... ash just fell onto my shoulder from directly above us.\n\n"
            "Beat 4: [Jumpscare] Juan: Two burning amber eyes opened inside the canopy. The kapre stepped down. Now decide: drop the flashlight, or sprint blindly into the fog."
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
            "Beat 1: Juan: The provincial highway went dead quiet under the flickering amber streetlight. A figure stood inside the waiting shed.\n\n"
            "Beat 2: [Split Screen] Maria: If you kept driving past the bridge, her reflection stayed in the mirror. Instead, the engine stalled right in the fog.\n\n"
            "Beat 3: [Whisper] Maria: Do not make eye contact... her white veil is closer to the windshield now.\n\n"
            "Beat 4: [Jumpscare] Juan: The white lady tapped cold fingernails against the glass. Now decide: honk the horn three times, or bolt toward the abandoned chapel."
        ),
    },
    {
        "id": "night_05_roof_classic",
        "label": "Night 5: Tin Roof",
        "title": "The Third Scratch on the Roof",
        "night_number": 5,
        "continues_from_choice": "B",
        "dawn_countdown_start": "02:15",
        "storyboard_text": (
            "Beat 1: Juan: Since you chose B and killed the lantern, the street went blind before three A.M. Every dog stopped barking.\n\n"
            "Beat 2: [Split Screen] Juan: If you took Choice A, you stayed behind steel bars. Instead, you crawled under corrugated tin while scratches slid above our heads.\n\n"
            "Beat 3: [Whisper] Maria: Hold your breath... the lower half of that manananggal is standing beside the banana trees.\n\n"
            "Beat 4: [Jumpscare] Juan: The third scratch tore the tin wide open. Now decide: salt the gap, or sprint into the dark."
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
            "Beat 1: Juan: Three sharp knocks hit the sari-sari steel shutter just past midnight.\n\n"
            "Beat 2: [Whisper] Maria: Do not answer the voice waiting in the rain."
        ),
    },
]


def _split_into_beats(raw_text: str) -> list[str]:
    text = raw_text.replace("\r\n", "\n").strip()
    if not text:
        return []

    # Primary split: explicit `---` or blank lines
    blocks = [b.strip() for b in re.split(r"\n\s*---+\s*\n|\n\s*\n+", text) if b.strip()]

    # Secondary split: single newline list of Beat/Panel/Scene/Numbered items
    if len(blocks) == 1:
        lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
        if len(lines) >= 2 and sum(1 for ln in lines if _BEAT_HEADER_RE.match(ln) or _NUMBERED_RE.match(ln)) >= 2:
            blocks = lines
        elif len(lines) >= 2:
            blocks = lines

    # Tertiary split: single paragraph -> group sentences into 2-4 crisp beats
    if len(blocks) == 1:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", blocks[0]) if s.strip()]
        if len(sentences) >= 2:
            if len(sentences) <= 5:
                blocks = sentences
            else:
                chunk_size = max(2, (len(sentences) + 3) // 4)
                blocks = [
                    " ".join(sentences[i : i + chunk_size])
                    for i in range(0, len(sentences), chunk_size)
                ]

    return blocks[:8]


def _has_any_word(text: str, terms: tuple[str, ...]) -> bool:
    for term in terms:
        if re.search(rf"\b{re.escape(term)}\b", text):
            return True
    return False


def _pick_background(text_lower: str, tag_lower: str) -> str:
    combined = f"{tag_lower} {text_lower}"
    if _has_any_word(combined, ("banana", "lower half", "sagingan")):
        return "banana_grove_moonlit.png"
    if _has_any_word(combined, ("steel bars", "rehas", "barred", "choice a")):
        return "barred_steel_window.png"
    if _has_any_word(combined, ("seam", "ceiling", "first scratch")):
        return "tin_ceiling_closeup.png"
    if _has_any_word(combined, ("lantern", "barangay")):
        return "barangay_street_lantern.png"
    if _has_any_word(combined, ("balete", "forest", "woods", "branch", "branches", "root", "roots", "jungle", "kapre")):
        return "balete_forest_midnight.png"
    if _has_any_word(combined, ("highway", "road", "waiting shed", "shed", "streetlight", "street light", "jeep", "tricycle", "windshield", "engine", "bridge")):
        return "provincial_highway_fog.png"
    if _has_any_word(combined, ("chapel", "church", "altar", "candle", "candles", "corridor", "hallway", "hospital", "school")):
        return "abandoned_chapel_corridor.png"
    if _has_any_word(combined, ("roof", "tin", "rafter", "rafters", "nipa", "hut", "scratch", "scratches", "manananggal")):
        return "nipa_hut_tin_roof.png"
    if _has_any_word(combined, ("radio", "bunker", "frequency", "broadcast", "monitor")):
        return "bunker_radio_room.png"
    return "sari_sari_midnight.png"


def _pick_monster(text_lower: str, tag_lower: str, full_story_lower: str = "") -> str | None:
    combined = f"{tag_lower} {text_lower}"
    for hay in (combined, full_story_lower):
        if _has_any_word(hay, ("kapre", "cigar", "tobacco")):
            return "kapre_shadow"
        if _has_any_word(hay, ("white lady", "kaperosa", "veil", "woman in white", "ghost")):
            return "white_lady"
        if _has_any_word(hay, ("manananggal", "aswang", "severed", "wing", "wings")):
            return "manananggal_shadow"
    return None


def _extract_red_keywords(text: str) -> list[str]:
    found: list[str] = []
    seen: set[str] = set()
    for raw in text.split():
        clean = raw.lower().strip(".,!?;:\"'()*—…")
        if clean in _DANGER_WORDS and clean not in seen:
            seen.add(clean)
            found.append(clean)
            if len(found) >= 5:
                break
    return found


def compile_storyboard(sub: StoryboardSubmission, project_root: Path | None = None) -> EpisodeScript:
    """Compile a plain-text storyboard into a Gate-1-compliant EpisodeScript."""
    del project_root  # Reserved for future custom asset scanning
    raw_beats = _split_into_beats(sub.storyboard_text)
    if not raw_beats:
        raise ValueError("Storyboard text is empty. Add at least one beat or sentence.")

    # Auto title / safe stem
    first_clean = _TAG_RE.sub("", _BEAT_HEADER_RE.sub("", raw_beats[0])).strip()
    title = sub.title.strip() or (first_clean[:54].rstrip(".,;:") + ("…" if len(first_clean) > 54 else ""))
    if sub.episode_id and sub.episode_id.strip():
        ep_stem = sanitize_episode_stem(sub.episode_id)
    else:
        slug = sanitize_episode_stem(title.lower().replace(" ", "_"))[:38].strip("_")
        ep_stem = f"night_{sub.night_number:02d}_{slug or 'storyboard'}"

    start_dawn_sec = max(30, parse_mmss(sub.dawn_countdown_start))
    full_story_lower = sub.storyboard_text.lower()
    scenes: list[dict[str, Any]] = []
    total_words = 0

    for idx, raw_beat in enumerate(raw_beats):
        tags = [t.strip().lower() for t in _TAG_RE.findall(raw_beat)]
        tag_str = " ".join(tags)
        body = _TAG_RE.sub("", raw_beat).strip()
        body = _BEAT_HEADER_RE.sub("", body).strip()
        body = _NUMBERED_RE.sub("", body).strip()

        speaker = "juan"
        sp_match = _SPEAKER_RE.match(body)
        if sp_match:
            speaker = sp_match.group(1).lower()
            if speaker == "narrator":
                speaker = "juan"
            body = body[sp_match.end() :].strip()

        body = re.sub(r"\s+", " ", body).strip()
        if not body:
            continue

        # Law 13 continuity bridge automatically woven into Scene 1 if missing
        if idx == 0 and sub.continues_from_choice in ("A", "B"):
            expected = f"since you chose {sub.continues_from_choice.lower()}"
            if expected not in body.lower():
                lower_first = body[0].lower() + body[1:] if len(body) > 1 and not body[:2].isupper() else body
                body = f"Since you chose {sub.continues_from_choice}, {lower_first}"

        body_lower = body.lower()
        is_last = idx == len(raw_beats) - 1
        is_whisper = any(
            k in f"{tag_str} {body_lower}"
            for k in ("whisper", "stop breathing", "hold your breath", "don't breathe", "do not breathe", "quiet", "shh")
        )
        is_split = any(
            k in f"{tag_str} {body_lower}"
            for k in ("split", "if you took choice", "instead, you", "choice a")
        ) and idx > 0
        is_jumpscare = ("jumpscare" in tag_str) or ("impact" in tag_str) or (is_last and len(raw_beats) >= 3)

        if is_whisper and sp_match is None:
            speaker = "maria"

        bg = _pick_background(body_lower, tag_str)
        monster = _pick_monster(body_lower, tag_str, full_story_lower if is_jumpscare else "")

        # Delivery mode
        if is_whisper:
            delivery = "whisper"
            speed = 0.92
            pause = 0.36
        elif is_jumpscare or is_split:
            delivery = "urgent"
            speed = 1.0
            pause = 0.34
        else:
            delivery = "baritone"
            speed = 0.96
            pause = 0.32

        # Characters (v2 rigged expressions + eye targets + props)
        characters: list[dict[str, Any]]
        if is_jumpscare and monster:
            characters = [{"char_id": monster, "position": "center", "scale": 1.12, "expression": "wide_panic", "eye_target": "look_camera", "prop": "none"}]
        elif is_split:
            characters = [
                {"char_id": "maria", "position": "left", "scale": 0.90, "expression": "dread", "eye_target": "look_up_roof", "prop": "none"},
                {"char_id": "juan", "position": "right", "scale": 0.90, "expression": "dread", "eye_target": "look_up_roof", "prop": "flashlight"},
            ]
        elif is_whisper:
            characters = [{"char_id": "maria" if speaker == "maria" else "juan", "position": "center", "scale": 1.02, "expression": "whisper_tense", "eye_target": "look_up_roof", "prop": "warning_hand"}]
        elif speaker == "maria":
            characters = [{"char_id": "maria", "position": "center", "scale": 1.0, "expression": "dread", "eye_target": "look_camera", "prop": "none"}]
        else:
            characters = [{"char_id": "juan", "position": "center", "scale": 1.0, "expression": "dread", "eye_target": "look_camera", "prop": "lantern" if idx == 0 else "flashlight"}]

        # Camera & Lighting
        has_ab_dilemma = is_last and bool(re.search(r"\bdecide\b.*\bor\b", body_lower))
        if is_jumpscare:
            camera = {"effect": "crash_zoom", "intensity": 0.18, "dutch_deg": -3.5}
            lighting = {"fog_density": 0.28, "darkness_level": 0.28, "flashlight_sweep": False, "impact_flash_at_sec": 0.9}
            transition = "glitch_cut"
            sfx = [{"sfx_id": "roof_breach_boom.wav", "offset_sec": 0.9, "gain_db": -2.5}, {"sfx_id": "heartbeat.wav", "offset_sec": 2.1, "gain_db": -6.0}]
        elif is_whisper:
            camera = {"effect": "slow_push_in", "intensity": 0.10}
            lighting = {"fog_density": 0.34, "darkness_level": 0.42, "flashlight_sweep": True}
            transition = "fade_black"
            sfx = [{"sfx_id": "heartbeat.wav", "offset_sec": 0.25, "gain_db": -7.5}]
        elif is_split:
            camera = {"effect": "pan_right", "intensity": 0.08}
            lighting = {"fog_density": 0.24, "darkness_level": 0.28, "flashlight_sweep": True}
            transition = "glitch_cut"
            sfx = [{"sfx_id": "tin_roof_scratch.wav" if "roof" in bg else "wood_rafter_creak.wav", "offset_sec": 0.4, "gain_db": -6.5}]
        else:
            camera = {"effect": "slow_push_in" if idx % 2 == 0 else "handheld_tremor", "intensity": 0.08}
            lighting = {"fog_density": 0.28, "darkness_level": 0.24, "flashlight_sweep": "flashlight" in tag_str}
            transition = "fade_black"
            sfx = [{"sfx_id": "heavy_knock.wav", "offset_sec": 0.35, "gain_db": -5.5}] if idx == 0 else []

        ending_choice = {
            "enabled": has_ab_dilemma,
            "option_a_label": "[A] CHOICE A",
            "option_b_label": "[B] CHOICE B",
            "cta_text": "COMMENT A OR B",
            "option_a_trigger_word": "salt" if "salt" in body_lower else "drop",
            "option_b_trigger_word": "sprint" if "sprint" in body_lower else "bolt",
            "sting_tail_sec": 1.20,
        }

        # Split screen panel A contrasting background
        panel_a_bg = "barred_steel_window.png" if bg != "barred_steel_window.png" else "sari_sari_midnight.png"
        split_spec = {
            "enabled": False,
            "layout": "top_bottom",
            "panel_a_background": panel_a_bg if is_split else None,
            "panel_a_char_id": "juan" if is_split else None,
            "panel_a_label": "CHOICE A — FROZEN",
            "panel_b_label": "ACTIVE — YOUR PATH",
        }

        scene_dawn_sec = max(15, start_dawn_sec - idx * 16)
        total_words += len(body.split())

        scenes.append(
            {
                "scene_id": f"scene_{idx + 1:02d}_{'climax' if is_jumpscare else ('whisper' if is_whisper else ('split' if is_split else 'beat'))}",
                "background": bg,
                "dawn_timer_start": format_mmss(scene_dawn_sec),
                "ambient_sfx": "rain_ambience.wav",
                "ambient_gain_db": -20.0,
                "drone_sfx": "horror_drone_low.wav",
                "drone_gain_db": -20.0,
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
                        "is_narrator": (speaker == "juan" or "you " in body_lower or has_ab_dilemma),
                        "text": body,
                        "delivery": delivery,
                        "whisper_silence_cut": is_whisper,
                        "red_keywords": _extract_red_keywords(body),
                        "cyan_keywords": ["salt"] if "salt" in body_lower else [],
                        "amber_keywords": ["sprint"] if "sprint" in body_lower else [],
                        "speed": speed,
                        "pause_after_sec": pause,
                    }
                ],
            }
        )

    if not scenes:
        raise ValueError("No spoken beats could be parsed from the storyboard.")

    return EpisodeScript(
        episode_id=ep_stem,
        title=title,
        subtitle="Hatinggabi Survival",
        night_number=sub.night_number,
        dawn_countdown_start=format_mmss(start_dawn_sec),
        continues_from_choice=sub.continues_from_choice,
        max_word_cap=max(190, total_words + 25),
        tts_engine=sub.tts_engine,
        caption_style="horror_3color",
        scenes=scenes,
    )
