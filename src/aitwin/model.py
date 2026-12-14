"""Owner-fitted retrieval, citation-bearing briefs and a local scene renderer."""

from __future__ import annotations

import math
import random
import re
from copy import deepcopy
from functools import cache
from heapq import nsmallest
from itertools import chain, islice

import numpy as np
from PIL import Image, ImageColor, ImageDraw

from .history import is_preference_event
from .images import save_generated_png
from .semantic import DocumentEmbeddings, MiniLMEncoder, document_text
from .sensory_cue import SensoryCue, _snapshot_descriptors, _snapshot_vector, _strength

_IGNORED = {
    "generate",
    "draw",
    "image",
    "picture",
    "scene",
    "recall",
    "remember",
    "create",
    "photo",
    "show",
    "saw",
    "heard",
    "seeing",
    "hearing",
}
_ALIASES = {
    "woods": "forest",
    "forests": "forest",
    "woodland": "forest",
    "woodlands": "forest",
    "creek": "stream",
    "brook": "stream",
    "streams": "stream",
    "creeks": "stream",
    "brooks": "stream",
}
_HEX_COLOR = re.compile(r"#[0-9a-fA-F]{6}\Z")
_RATINGS = {"positive", "negative", "neutral", "unspecified"}


@cache
def _ignored_words():
    from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

    return ENGLISH_STOP_WORDS | _IGNORED


def _tokens(text):
    ignored = _ignored_words()
    words = re.findall(r"[^\W_]+", text.casefold(), re.UNICODE)
    return [_ALIASES.get(w, w) for w in words if len(w) > 1 and w not in ignored]


def _limit(query, limit, cue=None):
    if cue is not None and not isinstance(cue, SensoryCue):
        raise ValueError("Use a supported sensory cue.")
    if not isinstance(query, str) or (cue is None and not query.strip()):
        raise ValueError("A query requires text.")
    if type(limit) is not int or limit < 1:
        raise ValueError("The limit must be a positive integer.")


class _Index:
    """Lexical retrieval with an owner-specific signed relevance feedback profile."""

    def __init__(self, records, semantic, threshold, preference_weight, document_cache, senses):
        self.records = records
        self._senses = senses
        self.matrix = None
        self.semantic = semantic
        self.threshold = threshold
        self.preference_weight = preference_weight
        self.dense = None
        self.preference = np.zeros(len(records))
        ratings = np.array([r["reaction"] for r in records], dtype=object)
        self.negative = ratings == "negative"
        documents = [document_text(r) for r in records]
        if semantic is not None and documents:
            self.dense = document_cache.matrix(documents)
        if not any(_tokens(d) for d in documents):
            return
        from sklearn.feature_extraction.text import TfidfVectorizer

        self.encoder = TfidfVectorizer(analyzer=_tokens, sublinear_tf=True)
        self.matrix = self.encoder.fit_transform(documents)
        self.terms = self.encoder.get_feature_names_out()
        # The smoothed mean similarity to positively and negatively rated records
        # equals a projection onto the difference of their two mean vectors.
        weights = np.zeros(len(records))
        for mask, sign in ((ratings == "positive", 1), (self.negative, -1)):
            weights[mask] = sign / (1 + mask.sum())
        profile = self.matrix.T @ weights
        self.preference = self.matrix @ profile

    def _sense_vector(self, index, channel):
        descriptors = self._senses.get(self.records[index]["id"])
        if descriptors is None:
            return None
        vector = descriptors.get(channel)
        if isinstance(vector, (dict, tuple)):
            vector = _snapshot_vector(channel, vector)
            descriptors[channel] = vector
        return vector

    def _score(self, query, *, cue=None, allowed_ids=None, use_reactions=True):
        has_text = bool(query.strip())
        if not self.records or (has_text and not _tokens(query)):
            return
        lexical = np.zeros(len(self.records))
        query_terms = set()
        if has_text and self.matrix is not None:
            probe = self.encoder.transform([query])
            lexical = (self.matrix @ probe.T).toarray().ravel()
            query_terms = set(probe.indices)
        semantic_similarity = None
        relevance, supported = lexical, lexical > 0
        if has_text and self.dense is not None:
            semantic_similarity = self.dense @ self.semantic.encode([query])[0]
            relevance = 0.65 * lexical + 0.35 * semantic_similarity
            supported = semantic_similarity >= self.threshold
        sensory_hits = {}
        if cue is not None:
            indices = np.flatnonzero(supported) if has_text else range(len(self.records))
            fused = np.zeros(len(self.records))
            supported = np.zeros(len(self.records), dtype=bool)
            for i in indices:
                if allowed_ids is not None and self.records[i]["id"] not in allowed_ids:
                    continue
                similarities = cue._match(lambda channel: self._sense_vector(i, channel))
                if similarities is None:
                    continue
                text = float(np.clip(relevance[i], 0.0, 1.0)) if has_text else 0.0
                fused[i] = (text + _strength(similarities)) / (has_text + len(similarities))
                supported[i] = True
                sensory_hits[i] = similarities
            relevance = fused
        scores = (
            relevance * (1 + self.preference_weight * self.preference)
            if use_reactions
            else relevance
        )
        return scores, supported, lexical, semantic_similarity, query_terms, sensory_hits

    def ranked(self, query, *, cue=None, allowed_ids=None, use_reactions=True):
        result = self._score(query, cue=cue, allowed_ids=allowed_ids, use_reactions=use_reactions)
        if result is None:
            return
        scores, supported, lexical, semantic_similarity, query_terms, sensory_hits = result
        eligible = np.flatnonzero(supported)
        if allowed_ids is not None:
            eligible = (i for i in eligible if self.records[i]["id"] in allowed_ids)
        ranked = sorted(eligible, key=lambda i: (-scores[i], self.records[i]["id"]))
        for i in ranked:
            row = {
                **deepcopy(self.records[i]),
                "score": float(scores[i]),
                "lexical_similarity": float(lexical[i]),
                "semantic_similarity": (
                    float(semantic_similarity[i]) if semantic_similarity is not None else None
                ),
                "preference_score": float(self.preference[i]),
                "matched_terms": sorted(
                    self.terms[j] for j in query_terms & set(self.matrix[i].indices)
                )
                if query_terms
                else [],
            }
            if cue is not None:
                row["cue_similarity"] = sensory_hits[i]
            yield row

    def brief_sources(self, query, limit, *, cue=None):
        """Select evidence and exclusion IDs from the same scores before copying any rows."""
        result = self._score(query, cue=cue)
        if result is None:
            return [], [], {}
        scores, supported, *_, sensory_hits = result

        def best(mask):
            return nsmallest(
                limit,
                np.flatnonzero(supported & mask),
                key=lambda i: (-scores[i], self.records[i]["id"]),
            )

        indices = best(~self.negative)
        selected = [deepcopy(self.records[i]) for i in indices]
        excluded = [self.records[i]["id"] for i in best(self.negative)]
        similarities = {
            self.records[i]["id"]: sensory_hits[i] for i in indices if i in sensory_hits
        }
        return selected, excluded, similarities


class PersonalModel:
    """An in-memory snapshot. Construct a fresh instance after editing the vault."""

    def __init__(
        self,
        records,
        *,
        excluded_ids=(),
        semantic_model=None,
        semantic_threshold=0.4,
        preference_weight=0.25,
        _document_cache=None,
        _revision=None,
    ):
        if not 0.0 < semantic_threshold <= 1.0:
            raise ValueError("The semantic similarity threshold must be in (0, 1].")
        if not 0.0 <= preference_weight <= 1.0:
            raise ValueError("The preference weight must be in [0, 1].")
        semantic = semantic_model
        if semantic is not None and not isinstance(semantic, MiniLMEncoder):
            semantic = MiniLMEncoder(semantic)
        excluded = set(excluded_ids)
        eligible = {"recall": [], "create": []}
        senses = {}
        seen = set()
        for record in records:
            if is_preference_event(record):
                continue
            record_id = record["id"]
            if record_id in excluded:
                continue
            if not isinstance(record_id, str) or not record_id or record_id in seen:
                raise ValueError("Experience IDs must be unique nonempty strings.")
            seen.add(record_id)
            uses = record.get("uses", [])
            if not isinstance(uses, (list, tuple)) or not set(uses) <= eligible.keys():
                raise ValueError("Expected a list of permitted uses.")
            if not uses:
                continue
            description = record["description"]
            tags = record.get("tags", [])
            reaction = record.get("reaction", "unspecified")
            if not isinstance(description, str) or not isinstance(tags, list):
                raise TypeError("Expected experience text and a list of tags.")
            if not all(isinstance(t, str) for t in tags) or reaction not in _RATINGS:
                raise ValueError("Invalid experience tag or reaction.")
            features = record.get("features", {})
            palette = features.get("palette", []) if isinstance(features, dict) else []
            valid_colors = (
                [c.lower() for c in palette if isinstance(c, str) and _HEX_COLOR.fullmatch(c)]
                if isinstance(palette, list)
                else []
            )
            evidence = {
                "id": record_id,
                "description": description,
                "tags": list(tags),
                "reaction": reaction,
                "modality": record.get("modality"),
                "occurred_at": record.get("occurred_at"),
                "palette": valid_colors[:4],
            }
            if descriptors := _snapshot_descriptors(record):
                senses[record_id] = descriptors
            for purpose in set(uses):
                eligible[purpose].append(evidence)
        if semantic is not None:
            _document_cache = _document_cache or DocumentEmbeddings()
            _document_cache.prepare(chain.from_iterable(eligible.values()), semantic, _revision)
        self._recall = _Index(
            eligible["recall"],
            semantic,
            semantic_threshold,
            preference_weight,
            _document_cache,
            senses,
        )
        self._create = (
            self._recall
            if eligible["create"] == eligible["recall"]
            else _Index(
                eligible["create"],
                semantic,
                semantic_threshold,
                preference_weight,
                _document_cache,
                senses,
            )
        )

    def recall(self, query="", limit=5, *, cue=None):
        """Rank purpose-permitted episodes that pass the configured relevance gate."""
        _limit(query, limit, cue)
        return list(islice(self._recall.ranked(query, cue=cue), limit))

    def candidates(
        self, query, purpose, limit=32, *, cue=None, allowed_ids=None, use_reactions=True
    ):
        """Return relevant source records in base ranking order for a personal activity."""
        _limit(query, limit, cue)
        return list(
            islice(
                self.iter_candidates(
                    query, purpose, cue=cue, allowed_ids=allowed_ids, use_reactions=use_reactions
                ),
                limit,
            )
        )

    def iter_candidates(self, query, purpose, *, cue=None, allowed_ids=None, use_reactions=True):
        """Yield every matching, permitted source in descending base-score and ID tie order."""
        _limit(query, 1, cue)
        if purpose not in {"recall", "create"}:
            raise ValueError("Choose recall or create.")
        index = self._recall if purpose == "recall" else self._create
        return index.ranked(query, cue=cue, allowed_ids=allowed_ids, use_reactions=use_reactions)

    def brief(self, query="", limit=5, *, cue=None):
        """Quote relevant observations and identify the basis of visual choices."""
        _limit(query, limit, cue)
        selected, excluded, similarities = self._create.brief_sources(query, limit, cue=cue)
        result = grounded_brief(query, selected, excluded)
        if cue is not None:
            result["cue_modalities"] = list(cue.modalities)
            for evidence in result["evidence"]:
                evidence["cue_similarity"] = similarities[evidence["id"]]
        return result


def grounded_brief(query, selected, excluded=()):
    evidence = [
        {"id": r["id"], "description": r["description"], "reaction": r["reaction"]}
        for r in selected
    ]
    lines = [f"[{r['id']}] {r['description']}" for r in selected]
    return {
        "query": query,
        "text": "\n".join(lines) or "No eligible personal evidence matched.",
        "evidence_ids": [r["id"] for r in selected],
        "evidence": evidence,
        "exclusions": [
            {"id": key, "reason": "Owner recorded a negative reaction to this episode."}
            for key in excluded
        ],
        "scene": _scene_controls(query, selected),
    }


# The first matching ranked observation supplies each visual control.
# Explicit tags prevent a negated phrase in free text from setting a control.
_VISUAL_TAGS = {
    "light": {"night": "night", "dusk": "dusk", "sunset": "sunset", "sunrise": "sunrise"},
    "season": {"autumn": "autumn", "fall": "autumn", "snow": "snow", "winter": "winter"},
    "tree": {"pine": "pine", "pines": "pine", "conifer": "pine", "birch": "birch"},
    "mist": {"mist": True, "fog": True},
    "rocks": {"rock": True, "rocks": True, "stones": True, "boulders": True},
    "rapids": {"rapids": True, "whitewater": True},
}


def _scene_controls(query, selected):
    subjects = sorted(set(_tokens(query)) & {"forest", "stream"})
    inactive = {"forest": "tree", "stream": "rapids"}
    skip = {
        control for subject, control in inactive.items() if subjects and subject not in subjects
    }
    values, sources = {}, {}
    for r in selected:
        for tag in r["tags"]:
            tag = tag.strip().casefold()
            for control, vocabulary in _VISUAL_TAGS.items():
                if control not in values and control not in skip and tag in vocabulary:
                    values[control], sources[control] = vocabulary[tag], r["id"]
        if r["palette"] and "palette" not in values:
            values["palette"], sources["palette"] = r["palette"], r["id"]
    return {"subjects": subjects, "controls": values, "sources": sources}


def _blend(left, right, amount):
    return tuple(round(a + (b - a) * amount) for a, b in zip(left, right))


def _colors(controls):
    # Horizon, upper sky, bank, foliage, water.
    colors = [(224, 224, 201), (134, 179, 197), (137, 146, 89), (66, 104, 70), (94, 153, 165)]
    if controls.get("season") == "autumn":
        colors[2:4] = [(163, 128, 76), (167, 91, 43)]
    elif controls.get("season") == "snow":
        colors[2:4] = [(218, 225, 219), (105, 131, 127)]
    elif controls.get("season") == "winter":
        colors[2:4] = [(150, 144, 135), (111, 109, 99)]
    if controls.get("light") == "night":
        colors = [_blend(c, (14, 29, 56), 0.76) for c in colors]
    elif controls.get("light") == "sunset":
        colors[0:2] = [(255, 206, 143), (146, 128, 158)]
    elif controls.get("light") == "sunrise":
        colors[0:2] = [(250, 211, 194), (157, 165, 190)]
    elif controls.get("light") == "dusk":
        colors[0:2] = [(182, 159, 175), (95, 110, 149)]
    palette = [ImageColor.getrgb(c) for c in controls.get("palette", [])]
    if palette:
        colors = [_blend(c, palette[i % len(palette)], 0.38) for i, c in enumerate(colors)]
    return colors


def _tree(draw, x, y, height, shape, color):
    width = height * 0.22
    trunk = (200, 196, 177) if shape == "birch" else _blend(color, (50, 40, 37), 0.55)
    draw.polygon([(x - height * 0.025, y), (x, y - height), (x + height * 0.035, y)], fill=trunk)
    if shape == "pine":
        for level in range(3):
            tip = y - height + level * height * 0.20
            radius = width * (0.65 + level * 0.18)
            draw.polygon(
                [(x, tip), (x - radius, tip + height * 0.44), (x + radius, tip + height * 0.44)],
                fill=color,
            )
    else:
        for offset in (-0.4, 0.4, 0):
            mid = x + offset * width
            tip = y - height * (1 - abs(offset) * 0.32)
            draw.ellipse(
                (mid - width * 0.72, tip, mid + width * 0.72, tip + height * 0.60), fill=color
            )
        if shape == "birch":
            for fraction in (0.12, 0.24, 0.31):
                draw.line(
                    (x - 2, y - height * fraction, x + 2, y - height * fraction),
                    fill=(79, 75, 64),
                    width=1,
                )


def render_scene(brief, path, *, allow_generic=False):
    """Create an exclusive PNG export. The renderer supports forest and stream cues."""
    return save_generated_png(generate_scene(brief, allow_generic=allow_generic), path)


def generate_scene(brief, *, allow_generic=False):
    """Render the scene in memory until the owner publishes it."""
    if not brief["evidence_ids"]:
        raise ValueError("The scene requires eligible personal evidence.")
    scene = brief["scene"]
    subjects, controls = scene["subjects"], scene["controls"]
    if not subjects:
        raise ValueError("The PNG renderer supports forest and stream cues.")
    if not controls and not allow_generic:
        raise ValueError("A personal scene needs an applicable scene tag or a captured palette.")
    width, height, horizon = 768, 512, 212
    sky, upper, bank, foliage, water = _colors(controls)
    im = Image.new("RGB", (width, height), bank)
    draw = ImageDraw.Draw(im)
    rng = random.Random(73)
    for y in range(horizon):
        draw.line((0, y, width, y), fill=_blend(upper, sky, y / horizon))
    for layer in range(3):
        points = [
            (
                x,
                horizon
                - 40
                + layer * 16
                + math.sin(x / 88 + layer) * 24
                + math.cos(x / 45 - layer) * 8,
            )
            for x in range(-16, width + 17, 8)
        ]
        shade = _blend(foliage, sky, 0.77 - layer * 0.16 + 0.10 * bool(controls.get("mist")))
        draw.polygon(points + [(width + 16, horizon + 32), (-16, horizon + 32)], fill=shade)

    def channel(depth):
        return width * (0.51 + 0.19 * math.sin(depth * 5.0) * depth), 3 + 139 * depth**1.3

    has_stream = "stream" in subjects
    for y in range(horizon, height):
        depth = (y - horizon) / (height - horizon)
        draw.line((0, y, width, y), fill=_blend(bank, foliage, depth * 0.29))
        if has_stream:
            center, radius = channel(depth)
            draw.line(
                (center - radius, y, center + radius, y),
                fill=_blend(sky, water, 0.44 + 0.50 * depth),
            )
            if rng.random() < (0.70 if controls.get("rapids") else 0.26):
                x = center + rng.uniform(-0.85, 0.68) * radius
                length = (2 + depth * 0.14 * radius) * rng.uniform(0.4, 1.5)
                draw.line((x, y, x + length, y), fill=_blend(water, sky, 0.65))
    for i in range(320):
        # Increasing depth implements painter's order for overlapping features.
        depth = ((i + 1) / 320) ** 1.75
        x = rng.uniform(-32, width + 32)
        y = horizon + depth * (height - horizon)
        center, radius = channel(depth)
        in_stream = has_stream and abs(x - center) < radius * 1.08
        if in_stream:
            if controls.get("rocks") and i % 4 == 0:
                size = 2 + 12 * depth
                draw.ellipse(
                    (x - size, y - size * 0.45, x + size, y), fill=_blend(bank, (83, 82, 76), 0.7)
                )
            continue
        if "forest" in subjects or ("tree" in controls and i % 4 == 0):
            size = (9 + 170 * depth) * rng.uniform(0.66, 1.22)
            shade = _blend(foliage, sky, (1 - depth) * (0.59 if controls.get("mist") else 0.32))
            shade = _blend(shade, (54, 57, 46), rng.uniform(0, 0.25))
            _tree(draw, x, y, size, controls.get("tree"), shade)
        else:
            size = 2 + 8 * depth
            draw.line((x, y, x - size / 2, y - size), fill=foliage, width=2)
        if controls.get("rocks") and i % 17 == 0:
            size = 2 + 12 * depth
            draw.ellipse(
                (x - size, y - size * 0.48, x + size, y), fill=_blend(bank, (83, 82, 76), 0.7)
            )
    return im
