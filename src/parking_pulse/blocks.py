"""Match street blocks between the 2019 history and today's road segments.

There is no shared bay ID between the 2019 sensor history and the live feed, but both
describe *where* a bay is:

    2019:    StreetName="BOURKE STREET", BetweenStreet1="RUSSELL STREET", BetweenStreet2="EXHIBITION STREET"
    today:   RoadSegmentDescription="Bourke Street between Russell Street and Exhibition Street"

So a block is identified by its street plus its two cross streets, in either order.
Everything here is pure Python on small tables (hundreds of blocks), so it's easy to test.
"""

from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass

# Abbreviation -> full word, applied only to the LAST word of a name so that
# "ST KILDA ROAD" keeps its "ST" (Saint) but "BOURKE ST" becomes "BOURKE STREET".
SUFFIXES = {
    "ST": "STREET", "STR": "STREET",
    "RD": "ROAD",
    "AVE": "AVENUE", "AV": "AVENUE",
    "PDE": "PARADE",
    "PL": "PLACE",
    "LA": "LANE", "LN": "LANE",
    "CRES": "CRESCENT", "CR": "CRESCENT",
    "HWY": "HIGHWAY",
    "BVD": "BOULEVARD", "BLVD": "BOULEVARD",
    "DR": "DRIVE",
    "TCE": "TERRACE",
    "SQ": "SQUARE",
    "CL": "CLOSE",
    "CT": "COURT",
    "GV": "GROVE",
    "WY": "WAY",
    "ESP": "ESPLANADE",
}
# Applied only to the FIRST word: "LT COLLINS STREET" -> "LITTLE COLLINS STREET".
PREFIXES = {"LT": "LITTLE", "LTL": "LITTLE"}

_DESCRIPTION = re.compile(r"^\s*(?P<street>.+?)\s+between\s+(?P<a>.+)\s+and\s+(?P<b>.+?)\s*$", re.IGNORECASE)


def normalise_street(name: str | None) -> str | None:
    """Canonical form of a street name: upper case, no punctuation, expanded abbreviations."""
    if name is None:
        return None
    cleaned = re.sub(r"[.,'’`]", "", str(name)).upper()
    words = re.sub(r"[^A-Z0-9 ]+", " ", cleaned).split()
    if not words:
        return None
    words[0] = PREFIXES.get(words[0], words[0])
    if len(words) > 1:
        words[-1] = SUFFIXES.get(words[-1], words[-1])
    return " ".join(words)


def block_key(street: str | None, cross_a: str | None, cross_b: str | None) -> str | None:
    """'STREET|CROSS1|CROSS2' with the cross streets sorted, so order doesn't matter."""
    s, a, b = normalise_street(street), normalise_street(cross_a), normalise_street(cross_b)
    if not (s and a and b):
        return None
    first, second = sorted((a, b))
    return f"{s}|{first}|{second}"


def parse_description(description: str | None) -> tuple[str, str, str] | None:
    """'Bourke Street between Russell Street and Exhibition Street' -> (street, cross_a, cross_b).

    Splits on the first ' between ' and the LAST ' and ', so a cross street with 'and'
    in its name is unlikely but handled on the street side. Returns None if the
    description doesn't follow the 'X between A and B' pattern.
    """
    if not description:
        return None
    m = _DESCRIPTION.match(description)
    if not m:
        return None
    return m.group("street"), m.group("a"), m.group("b")


@dataclass(frozen=True)
class Segment:
    road_segment_id: int
    description: str
    key: str


@dataclass(frozen=True)
class BlockMatch:
    street: str
    cross_a: str
    cross_b: str
    road_segment_id: int | None
    match_type: str  # exact | one_cross_street | ambiguous | no_candidate | unparseable


def build_segments(rows: Iterable[tuple[int, str]]) -> list[Segment]:
    """(RoadSegmentID, RoadSegmentDescription) pairs -> parsed, de-duplicated segments."""
    seen: dict[int, Segment] = {}
    for seg_id, description in rows:
        seg_id = int(seg_id)
        parsed = parse_description(description)
        key = block_key(*parsed) if parsed else None
        if key and seg_id not in seen:
            seen[seg_id] = Segment(seg_id, description, key)
    return list(seen.values())


def match_blocks(
    blocks: Iterable[tuple[str, str, str]], segments: Iterable[Segment]
) -> list[BlockMatch]:
    """Match each 2019 (street, cross_a, cross_b) to a road segment.

    1. exact:            same street and the same two cross streets (any order).
    2. one_cross_street: same street and exactly one shared cross street, and only one
                         such segment exists (e.g. a cross street that was renamed).
    Anything else is left unmatched and reported, rather than guessed.
    """
    by_key: dict[str, list[Segment]] = defaultdict(list)
    by_street: dict[str, list[tuple[Segment, set[str]]]] = defaultdict(list)
    for seg in segments:
        by_key[seg.key].append(seg)
        street, a, b = seg.key.split("|")
        by_street[street].append((seg, {a, b}))

    results = []
    for street, cross_a, cross_b in blocks:
        key = block_key(street, cross_a, cross_b)
        if key is None:
            results.append(BlockMatch(street, cross_a, cross_b, None, "unparseable"))
            continue

        exact = by_key.get(key, [])
        if exact:
            # Several segment IDs can share a description; take the lowest for a stable choice.
            best = min(s.road_segment_id for s in exact)
            results.append(BlockMatch(street, cross_a, cross_b, best, "exact"))
            continue

        s, a, b = key.split("|")
        partial = [seg for seg, crosses in by_street.get(s, []) if len(crosses & {a, b}) == 1]
        if len(partial) == 1:
            seg_id = partial[0].road_segment_id
            results.append(BlockMatch(street, cross_a, cross_b, seg_id, "one_cross_street"))
        elif len(partial) > 1:
            results.append(BlockMatch(street, cross_a, cross_b, None, "ambiguous"))
        else:
            results.append(BlockMatch(street, cross_a, cross_b, None, "no_candidate"))
    return results
