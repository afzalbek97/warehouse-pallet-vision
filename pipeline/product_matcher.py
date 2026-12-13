"""
Resolve noisy OCR output to a known product from the warehouse catalogue.

Design note — why not an LLM:

The catalogue is closed (134 items), so this is a nearest-neighbour lookup,
not a reasoning problem. Edit distance solves it exactly, deterministically,
and in microseconds.

An LLM introduces the one failure mode that matters most here: it will
confidently return a plausible product that is not the one on the label,
with no signal that it guessed. A wrong product written into inventory is
far more expensive than a flagged unknown. Fuzzy matching returns a score,
so ambiguous cases can be routed to a human instead.

Four techniques do the work:
  1. Multi-frame voting   — combine several OCR reads of the SAME label
  2. Fuzzy matching       — snap the consensus to the closest catalogue entry
  3. Digit-aware scoring  — numeric tokens are the main discriminator
  4. Quantity tiebreak    — separates entries whose names are identical

Requires: pip install rapidfuzz
"""

import os
import re
import json
from collections import Counter

from rapidfuzz import fuzz


# --------------------------------------------------------------- settings

# Accept outright. Tune on real data — start high and lower only if you
# measure that genuine matches are being rejected.
ACCEPT_SCORE = 88

# Between REVIEW_SCORE and ACCEPT_SCORE: probably right, but a human should
# confirm. Below REVIEW_SCORE: reject outright, do not guess.
REVIEW_SCORE = 70

# A match is only trusted if it beats the runner-up by this margin. Two
# catalogue entries scoring 89 and 88 means the read is ambiguous, however
# high the top score looks.
MIN_MARGIN = 6

# When the label carries a lot code, candidates scoring within this many
# points of the best are all considered, and one whose lot matches wins.
#
# Lot preference cannot be confined to groups of identically named items:
# "과일 트레이 25-1" and "과일 트레이 딸기&블루베리(26-1)"
# differ by more than the lot, so they never share a group, and without
# this the lot printed on the box would be ignored entirely.
LOT_TIEBREAK_MARGIN = 20

# Numeric tokens (200g, 430g, 1Cup, 26-1) are the main discriminator in this
# catalogue and also what OCR most often gets wrong. Plain string similarity
# treats a digit error as a small penalty, so "크림 컵 380g" misread as "크림 컵 180g"
# lands exactly on another real product and is accepted with confidence.
#
# When the digits disagree, the match is downgraded regardless of how well
# the rest of the string lines up.
DIGIT_MISMATCH_PENALTY = 35

# Text pre-printed on every carton (company name, address, phone block).
# Identical on all pallets, so it carries no identifying information — and
# because it repeats on every box, it wins a naive majority vote over the
# actual product name. Matched loosely, so OCR errors inside these strings
# still get filtered.
#
# Only generic field words live in code. The site-specific words (company
# name, address parts) and phone-number groups are deployment data and are
# loaded from STATIC_TEXT_CONFIG; see config/static_text.example.json.
STATIC_TEXT_PATTERNS = [
    "공장", "본사", "TEL", "FAX",
]

# Phone-number groups from the carton block. These must match a WHOLE
# numeric token: as substrings, "02" would drop "1020ml" and "879" would
# drop any quantity that happens to contain those digits.
STATIC_NUMBER_TOKENS = set()

STATIC_TEXT_CONFIG = os.environ.get(
    "STATIC_TEXT_CONFIG", os.path.join("config", "static_text.json"))


def load_static_text_config(path=STATIC_TEXT_CONFIG):
    """
    Add the site's pre-printed carton text from a JSON file:

        {"text_patterns": ["<company name>", "<city>", ...],
         "number_tokens": ["<area code>", "<phone group>", ...]}

    Missing file means only the generic patterns above are used.
    """
    if not path or not os.path.exists(path):
        return False

    with open(path, encoding="utf-8") as fh:
        data = json.load(fh)

    for pattern in data.get("text_patterns", []):
        if pattern not in STATIC_TEXT_PATTERNS:
            STATIC_TEXT_PATTERNS.append(pattern)

    STATIC_NUMBER_TOKENS.update(str(t) for t in data.get("number_tokens", []))
    return True


load_static_text_config()

# Company-form marker "(주)". Checked on the raw text with spaces removed,
# because normalize() strips the parentheses and a bare "주" would then
# drop every product name containing that syllable (e.g. 사과주스).
STATIC_RAW_MARKERS = ["(주)", "㈜"]

# A fragment must score at least this against some catalogue entry to be
# considered a candidate at all. Below it, the fragment is noise.
CANDIDATE_FLOOR = 55

# Fragments shorter than this are dropped — OCR produces many one- and
# two-character artefacts that match things by accident.
MIN_FRAGMENT_LENGTH = 3

# Minimum length before partial matching is allowed. Below this a short
# fragment matches almost any long catalogue name by accident.
MIN_PARTIAL_LENGTH = 6

# Korean production labels are laid out as labelled fields:
#   품명 (product) · 수량 (quantity) · 생산일자 (date) · 작업자 (worker) · 비고 (remarks)
#
# The value usually follows its field label, but only in roughly 60% of
# reads — OCR reorders fragments, splits cells, and sometimes misses the
# label entirely. So field position is used to PREFER a candidate, never
# to require one. When no field is found, matching falls back to scoring
# every fragment as before.
FIELD_LABELS = {
    "product": ["품명", "품 명", "품  명"],
    "quantity": ["수량", "수 량", "수  량"],
    "date": ["생산일자", "생산 일자"],
    "worker": ["작업자", "작 업 자"],
    "remarks": ["비고", "비 고"],
}

# How many fragments after a field label to treat as its value.
FIELD_VALUE_LOOKAHEAD = 2


# ------------------------------------------------------------ normalising

# Characters OCR routinely confuses with digits. Applied only to letters
# sitting directly beside a digit — "크림 컵 38Og" becomes "크림 컵 380g", while
# "Spin 3Cup" is left alone. A blanket substitution would corrupt names
# like "I.L Paper Cup" and "종이컵 3Cup".
OCR_DIGIT_CONFUSIONS = {
    "O": "0", "o": "0", "D": "0", "Q": "0",
    "I": "1", "l": "1", "|": "1",
    "S": "5", "s": "5",
    "B": "8",
    "Z": "2", "z": "2",
    "G": "6",
}


# Letters that, directly AFTER a digit, are almost always a misread digit
# rather than a unit. Everything else in OCR_DIGIT_CONFUSIONS doubles as a
# unit or word start after a number ("380G", "5BOX", "3D"), so those are
# only repaired when a digit follows them as well.
TRAILING_DIGIT_CONFUSIONS = {"O", "o", "Q", "I", "|"}


def fix_digit_confusions(text):
    """Repair digit-like letters that sit next to real digits."""
    chars = list(text)

    for i, ch in enumerate(chars):
        if ch not in OCR_DIGIT_CONFUSIONS:
            continue

        prev_is_digit = i > 0 and chars[i - 1].isdigit()
        next_is_digit = i + 1 < len(chars) and chars[i + 1].isdigit()

        # Followed by a digit: inside or at the start of a number.
        # Preceded only: could be a unit ("380G" must not become "3806"),
        # so only the unambiguous look-alikes are repaired.
        if next_is_digit or (prev_is_digit
                             and ch in TRAILING_DIGIT_CONFUSIONS):
            chars[i] = OCR_DIGIT_CONFUSIONS[ch]

    return "".join(chars)


# Lot / revision codes embedded in catalogue names: 26-1, 25-2, 24-2-1.
#
# These are removed from the string used for SIMILARITY, because the label
# often prints a different lot than the catalogue records (a box marked
# 25-1 against a catalogue entry reading 26-1) and a mismatch there would
# otherwise destroy an otherwise correct match.
#
# They are NOT discarded. Two entries can legitimately differ only by lot,
# so the code is kept per item and used to separate them — the same role
# unit_qty plays for identically named products. The catalogue is still
# being filled in, so this must keep working as new entries arrive.
LOT_CODE_PATTERN = re.compile(r"(?<![\d-])\d{2}-\d+(?:-\d+)?(?!\d)")


def lot_codes_of(text):
    """Lot codes present in a raw string, normalised to '26-1' form."""
    return {m.group(0) for m in LOT_CODE_PATTERN.finditer(text)}


def normalize(text):
    """
    Strip away variation that carries no identifying information.

    OCR inconsistently inserts spaces and confuses similar glyphs, so
    comparing raw strings understates real matches.

    NOT GUARANTEED IDEMPOTENT — do not apply to already-normalised text.
    Lot-code removal and the digit repair run on a string whose spacing
    and case have already changed, which can alter digits a second time.
    Always normalise from the original OCR string.
    """
    text = fix_digit_confusions(text)
    text = LOT_CODE_PATTERN.sub(" ", text)
    text = text.upper()
    text = re.sub(r"\s+", "", text)          # OCR spacing is unreliable
    text = re.sub(r"[^\w가-힣]", "", text)    # drop punctuation, keep Hangul
    return text


def digits_of(text):
    """Extract numeric tokens, which carry most of the identifying weight."""
    return tuple(re.findall(r"\d+", text))


def numbers_in(text):
    """
    All integers appearing in raw OCR text, commas removed.

    Used for the quantity tiebreak: pallet labels often print the pack
    quantity, which is the only thing separating some catalogue entries.
    """
    cleaned = text.replace(",", "")
    return {int(n) for n in re.findall(r"\d+", cleaned)}


def is_static_text(text):
    """
    True if this fragment is part of the pre-printed carton block.

    Checked on the normalised form so OCR spacing and punctuation errors
    do not let the text through.
    """
    normalised = normalize(text)

    if len(normalised) < MIN_FRAGMENT_LENGTH:
        return True

    for pattern in STATIC_TEXT_PATTERNS:
        key = normalize(pattern)
        if key and key in normalised:
            return True

    compact = re.sub(r"\s+", "", text)
    if any(marker in compact for marker in STATIC_RAW_MARKERS):
        return True

    # Whole numeric tokens only, after the usual digit repair so that an
    # OCR'd "O43" still counts as the phone prefix.
    tokens = set(re.findall(r"\d+", fix_digit_confusions(text)))
    if tokens & STATIC_NUMBER_TOKENS:
        return True

    return False


def merge_adjacent(fragments, max_join=3):
    """
    Also try joined runs of consecutive fragments.

    EasyOCR frequently splits one printed line into pieces — "크림 컵" and
    "380g" arrive separately and neither matches the catalogue on its own.
    Joining short runs recovers those cases.
    """
    joined = list(fragments)

    for size in range(2, max_join + 1):
        for i in range(len(fragments) - size + 1):
            joined.append(" ".join(fragments[i:i + size]))

    return joined


def _matches_field_label(fragment, label_variants):
    """
    True if this fragment is ONLY a field label, with no value attached.

    The length check matters: "수량 210 EA" contains the label but also its
    value, and treating it as a bare label sends the parser looking for the
    value in the NEXT fragment, losing the one it already had.
    """
    norm = normalize(fragment)

    if not norm:
        return False

    for variant in label_variants:
        key = normalize(variant)
        if key and key in norm and len(norm) <= len(key) + 2:
            return True

    return False


def extract_fields(readings):
    """
    Pull labelled field values out of an ordered list of OCR fragments.

    Two layouts are handled:

      - label and value in separate fragments: ["품명", "과일 트레이"]
      - label and value in one fragment:       ["품명 과일 트레이"]

    Returns {field: [values]}. A field is simply absent when its label was
    not read, which happens often — callers must cope with that rather
    than depending on it.
    """
    found = {name: [] for name in FIELD_LABELS}

    for index, fragment in enumerate(readings):
        if not fragment or not fragment.strip():
            continue

        for field, variants in FIELD_LABELS.items():
            # Case 1: fragment IS the label — take what follows.
            if _matches_field_label(fragment, variants):
                for offset in range(1, FIELD_VALUE_LOOKAHEAD + 1):
                    if index + offset >= len(readings):
                        break

                    value = readings[index + offset]

                    if not value or not value.strip():
                        continue

                    # Stop if we ran into the next field label.
                    if any(_matches_field_label(value, v)
                           for v in FIELD_LABELS.values()):
                        break

                    found[field].append(value)
                break

            # Case 2: label and value share a fragment — take the remainder.
            for variant in variants:
                stripped = fragment.replace(variant, "", 1).strip(" :|[]")
                if stripped != fragment.strip(" :|[]") and stripped:
                    found[field].append(stripped)
                    break

    return found


# ------------------------------------------------------------- catalogue

class ProductCatalogue:
    """
    Closed set of known products with fuzzy lookup.

    Each item is a dict with: code, name, category, unit_qty.
    """

    def __init__(self, items):
        self.items = list(items)

        # Group by normalised name. Several catalogue entries can share the
        # same key — either genuinely identical names, or names differing
        # only by a lot code (which normalisation removes). Both cases are
        # separated later, by lot code first and then quantity.
        self.by_key = {}
        for it in self.items:
            it.setdefault("lots", lot_codes_of(it["name"]))
            self.by_key.setdefault(normalize(it["name"]), []).append(it)

        self.keys = list(self.by_key.keys())

    @classmethod
    def from_json(cls, path):
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        items = data["products"] if isinstance(data, dict) else data
        return cls(items)

    def duplicate_report(self):
        """
        List catalogue entries sharing a normalised name, and how (or
        whether) they can be told apart.

        Run this whenever the catalogue changes. Entries separable only by
        lot code or quantity are handled automatically but never
        auto-accepted; entries with neither can never be distinguished
        from an image and need a data fix.

        Returns (by_lot, by_quantity, unresolvable).
        """
        by_lot, by_quantity, unresolvable = [], [], []

        for key, group in self.by_key.items():
            if len(group) < 2:
                continue

            lots = [frozenset(i.get("lots") or set()) for i in group]
            qtys = [i["unit_qty"] for i in group]

            if all(lots) and len(set(lots)) == len(group):
                by_lot.append(group)
            elif len(set(qtys)) == len(group):
                by_quantity.append(group)
            else:
                unresolvable.append(group)

        return by_lot, by_quantity, unresolvable

    def _score(self, query, key):
        """
        Similarity, tolerant of extra text on either side.

        Partial matching is needed in BOTH directions:

          - The OCR string is longer. Real labels carry a pack quantity,
            a date, and the pre-printed company block alongside the name.

          - The CATALOGUE name is longer. Printed labels abbreviate:
            "과일 트레이" on the box against
            "과일 트레이 딸기&블루베리(26-1)" in the catalogue.

        Plain ratio scores that second case around 50 and rejects a correct
        match, which is exactly what happened on the first real recording.
        The short-length guard stops a two-character fragment matching
        every long name by accident.

        The digit rule is directional: every number in the catalogue name
        must appear in the OCR text, but extra numbers in the OCR text are
        fine (quantity, date, phone). This still catches "크림 컵 380g" misread
        as "크림 컵 180g", which is the case that matters.
        """
        base = fuzz.ratio(query, key)

        if min(len(query), len(key)) >= MIN_PARTIAL_LENGTH:
            base = max(base, fuzz.partial_ratio(query, key))

        key_digits = set(digits_of(key))
        if key_digits and not key_digits.issubset(set(digits_of(query))):
            base -= DIGIT_MISMATCH_PENALTY

        return max(base, 0.0)

    def best_score_for_key(self, normalised):
        """Highest similarity of an ALREADY-NORMALISED string to the catalogue."""
        if not normalised:
            return 0.0
        return max(self._score(normalised, k) for k in self.keys)

    def best_score(self, text):
        """Highest similarity of this fragment to any catalogue entry."""
        return self.best_score_for_key(normalize(text))

    def match(self, text, raw_text=None):
        """
        Return (item, score, verdict).

        verdict is one of: "accept", "review", "reject", "ambiguous"

        raw_text is the un-normalised OCR string, used for the quantity
        tiebreak (normalisation strips the thousands separators that make
        printed quantities recognisable).
        """
        query = normalize(text)

        if not query:
            return None, 0.0, "reject"

        scored = sorted(((self._score(query, k), k) for k in self.keys),
                        reverse=True)

        best_score, best_key = scored[0]
        runner_up = scored[1][0] if len(scored) > 1 else 0.0
        margin = best_score - runner_up


        # Below the review floor, return nothing at all. Handing back a name
        # alongside a reject verdict invites callers to use it without
        # checking, which is exactly the silent-wrong-answer failure this
        # module exists to prevent.
        if best_score < REVIEW_SCORE:
            return None, best_score, "reject"

        # A lot code printed on the label is a strong signal, so let it
        # choose among everything scoring close to the best — not just
        # within the winning name group. Entries that differ by more than
        # the lot never share a group, and the printed lot would otherwise
        # be ignored on exactly the products it was meant to separate.
        label_lots = lot_codes_of(raw_text or text)

        if label_lots:
            near = [k for s, k in scored
                    if s >= best_score - LOT_TIEBREAK_MARGIN
                    and s >= REVIEW_SCORE]

            lot_hits = [
                (self._score(query, normalize(item["name"])), item)
                for key in near
                for item in self.by_key[key]
                if (item.get("lots") or set()) & label_lots
            ]

            if lot_hits:
                lot_hits.sort(key=lambda pair: pair[0], reverse=True)

                top_score, top_item = lot_hits[0]
                second = lot_hits[1][0] if len(lot_hits) > 1 else 0.0

                # Several entries can share a lot — 용기 and 뚜껑 of the same
                # product both read 26-1. Name similarity settles those, so
                # only call it ambiguous when the names are close too.
                if len(lot_hits) == 1 or top_score - second >= MIN_MARGIN:
                    return top_item, max(top_score, REVIEW_SCORE), "review"

                return top_item, best_score, "ambiguous"

        else:
            # No lot printed, or it was not read. If the top candidates are
            # close in name AND carry different lots, the lot is the only
            # thing separating them and we failed to read it.
            near_items = [
                item
                for s, key in scored
                if s >= best_score - MIN_MARGIN and s >= REVIEW_SCORE
                for item in self.by_key[key]
            ]

            distinct_lots = {frozenset(i.get("lots") or set())
                             for i in near_items}

            if len(near_items) > 1 and len(distinct_lots) > 1:
                return near_items[0], best_score, "ambiguous"

        group = self.by_key[best_key]

        # Several entries share this key — either the same name, or names
        # differing only by a lot code, which normalisation removed.
        if len(group) > 1:
            item = self._resolve_within_group(group, raw_text or text)

            if item is None:
                return group[0], best_score, "ambiguous"

            # Even when one is picked, a human should confirm: the decision
            # rests on a single lot code or quantity the OCR may have
            # misread, and the alternatives are otherwise identical.
            return item, best_score, "review"

        item = group[0]

        # A lot code on the label that contradicts the catalogue entry is
        # worth surfacing — it may be a genuinely different product that
        # has not been added to the catalogue yet.
        label_lots = lot_codes_of(raw_text or text)
        item_lots = item.get("lots") or set()

        if label_lots and item_lots and not (label_lots & item_lots):
            return item, best_score, "review"

        if best_score >= ACCEPT_SCORE and margin >= MIN_MARGIN:
            return item, best_score, "accept"

        return item, best_score, "review"

    @staticmethod
    def _resolve_within_group(group, raw_text):
        """
        Pick one entry from a group sharing a normalised name.

        Lot code is tried first, since it is printed on the label as its
        own token; pack quantity second. Returns None when neither
        separates them, which means no code can — the catalogue itself
        needs fixing.
        """
        label_lots = lot_codes_of(raw_text)

        if label_lots:
            hits = [i for i in group if (i.get("lots") or set()) & label_lots]
            if len(hits) == 1:
                return hits[0]

        found_numbers = numbers_in(raw_text)
        hits = [i for i in group if i["unit_qty"] in found_numbers]

        if len(hits) == 1:
            return hits[0]

        return None


# ---------------------------------------------------------------- voting

def vote(candidates, catalogue=None, preferred=None):
    """
    Choose which candidate string to match against the catalogue.

    Frequency alone is the wrong criterion. Merged fragments like
    "과일 트레이 300 EA" occur about as often as the clean product
    name but score worse, because the appended quantity dilutes the match.
    The goal is to find the catalogue entry, so candidates are ranked by
    how well they match, with frequency breaking ties.

    `preferred` holds values that appeared under the 품명 field. Those win
    ties at equal score, since a value printed in the product-name cell is
    more likely to be the product than the same text found loose. It is a
    preference and not a filter — the field label is only read about 60%
    of the time, so ranking must still work without it.

    Returns (consensus_normalised, representative_raw, agreement_ratio).
    """
    usable = [c for c in candidates if c and c.strip()]

    if not usable:
        return None, None, 0.0

    counts = Counter(normalize(c) for c in usable)
    preferred_keys = {normalize(p) for p in (preferred or []) if p}

    def rank(key):
        frequency = counts[key]
        is_preferred = 1 if key in preferred_keys else 0

        if catalogue is None:
            return (is_preferred, frequency, 0)

        return (round(catalogue.best_score_for_key(key), 1),
                is_preferred, frequency)

    best_key = max(counts, key=rank)

    raw = next(c for c in usable if normalize(c) == best_key)
    agreement = counts[best_key] / len(usable)

    return best_key, raw, agreement


def filter_relevant(readings, catalogue):
    """
    Reduce raw OCR fragments to those that could be a product name.

    Two stages, in this order:

      1. Drop the pre-printed carton block. Without this it dominates —
         the same company address appears on every box, so it repeats far
         more often than the product name and wins any majority vote.

      2. Score what remains against the catalogue and keep what plausibly
         matches something. This is a positive test rather than a blocklist,
         so unexpected text (a shipping sticker, a handwritten note) is
         rejected automatically without anyone having to anticipate it.

    Returns (candidates, dropped) so the rejects can be logged while tuning.
    """
    usable = [r for r in readings if r and r.strip()]

    stage_one = [r for r in usable if not is_static_text(r)]
    dropped_static = [r for r in usable if is_static_text(r)]

    if not stage_one:
        return [], dropped_static

    # Include joined runs, since OCR splits printed lines.
    expanded = merge_adjacent(stage_one)

    candidates, dropped_score = [], []

    for fragment in expanded:
        if catalogue.best_score(fragment) >= CANDIDATE_FLOOR:
            candidates.append(fragment)
        elif fragment in stage_one:
            dropped_score.append(fragment)

    return candidates, dropped_static + dropped_score


def resolve(readings, catalogue, verbose=False):
    """
    Full pipeline: raw OCR strings in, one decision out.

    Returns a dict ready to log or push to the backend.
    """
    candidates, dropped = filter_relevant(readings, catalogue)

    # Field labels are read only some of the time, so these are hints that
    # improve ranking when present and are simply absent otherwise.
    fields = extract_fields(readings)
    preferred = fields.get("product", [])

    # Any product-field value that survived filtering deserves to compete
    # even if it did not reach the candidate floor on its own.
    for value in preferred:
        if value not in candidates and not is_static_text(value):
            candidates.append(value)

    if verbose:
        if dropped:
            print(f"[FILTER] dropped {len(dropped)}: {dropped[:6]}")
        for name, values in fields.items():
            if values:
                print(f"[FIELD] {name}: {values[:3]}")

    if not candidates:
        return {
            "code": None, "name": None, "category": None, "unit_qty": None,
            "score": 0.0, "verdict": "reject",
            "reason": "no fragment resembled a catalogue item",
            "raw_readings": readings,
        }

    consensus, raw, agreement = vote(candidates, catalogue, preferred)

    if consensus is None:
        return {"code": None, "name": None, "verdict": "reject",
                "reason": "no OCR output", "raw_readings": readings}

    item, score, verdict = catalogue.match(
        # Pass the RAW representative, not the normalised consensus.
        # normalize() is not guaranteed idempotent, so it must always
        # start from the original OCR string.
        raw,
        # Search the 수량 field first, then every candidate, for the pack
        # quantity. The quantity often arrives as its own fragment, so the
        # consensus text alone would miss it and leave genuinely separable
        # duplicates marked ambiguous.
        raw_text=" ".join(fields.get("quantity", []) + candidates),
    )

    # Check what the other candidates resolved to. If one maps to a
    # different real product, the readings disagreed on exactly the token
    # that separates two catalogue entries — the most dangerous case,
    # because the winner still scores 100.
    alternatives = set()
    for fragment in candidates:
        alt, _, alt_verdict = catalogue.match(fragment, raw_text=fragment)
        if alt and item and alt["code"] != item["code"] \
                and alt_verdict != "reject":
            alternatives.add(alt["code"])

    if alternatives and verdict == "accept":
        verdict = "review"

    if verdict == "accept" and agreement < 0.5:
        verdict = "review"

    return {
        "code": item["code"] if item else None,
        "name": item["name"] if item else None,
        "category": item["category"] if item else None,
        "unit_qty": item["unit_qty"] if item else None,
        "score": round(score, 1),
        "verdict": verdict,
        "agreement": round(agreement, 2),
        "alternatives": sorted(alternatives),
        "candidates": candidates[:8],
        "fields": {k: v[:2] for k, v in fields.items() if v},
        "raw_readings": readings,
    }


# ------------------------------------------------------------------ demo

if __name__ == "__main__":
    catalogue = ProductCatalogue.from_json(os.environ.get("PRODUCTS_JSON", "config/products.json"))
    print(f"Catalogue: {len(catalogue.items)} items\n")

    by_lot, by_quantity, unresolvable = catalogue.duplicate_report()

    if by_lot:
        print("Same name, separable by LOT CODE:")
        for g in by_lot:
            codes = ", ".join(
                f"{i['code']}({'/'.join(sorted(i['lots']))})" for i in g)
            print(f"  {g[0]['name']}  ->  {codes}")

    if by_quantity:
        print("\nSame name, separable by QUANTITY:")
        for g in by_quantity:
            codes = ", ".join(f"{i['code']}(qty={i['unit_qty']})" for i in g)
            print(f"  {g[0]['name']}  ->  {codes}")

    if unresolvable:
        print("\nSame name, SAME lot and quantity — needs a data fix:")
        print("(no code can tell these apart from an image)")
        for g in unresolvable:
            codes = ", ".join(i["code"] for i in g)
            print(f"  {g[0]['name']}  ->  {codes}")

    if not (by_lot or by_quantity or unresolvable):
        print("No duplicate names.")
