"""Match street blocks between the 2019 history and today's road segments.

There is no shared bay ID between the 2019 sensor history and the live feed, but both
describe *where* a bay is:

    2019:    StreetName="BOURKE STREET", BetweenStreet1="RUSSELL STREET", BetweenStreet2="EXHIBITION STREET"
    today:   RoadSegmentDescription="Bourke Street between Russell Street and Exhibition Street"

The forecasting unit is the 2019 block (that's where the training history lives).
Today's map is finer: one 2019 block can be cut into several segments at laneways, e.g.

    2019:  City Road between Kings Way and Power Street
    today: City Road between Power Street and Balston Street
           City Road between Balston Street and Kings Way

So each 2019 block is matched to the *chain* of today's segments that runs along the same
street from one cross street to the other. If no such chain exists the block is left
unmatched: a wrong match (e.g. to the neighbouring block) would silently corrupt the data.

Everything here is pure Python on small tables (hundreds of blocks), so it's easy to test.
"""

from __future__ import annotations

import re
from collections import defaultdict, deque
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

MAX_CHAIN = 4  # a 2019 block split into more than 4 pieces today is suspicious; leave it unmatched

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
    if not (s and a and b) or a == b:
        return None
    first, second = sorted((a, b))
    return f"{s}|{first}|{second}"


def block_name(key: str) -> str:
    """'CITY ROAD|KINGS WAY|POWER STREET' -> 'City Road (Kings Way – Power Street)'."""
    street, a, b = key.split("|")
    return f"{street.title()} ({a.title()} – {b.title()})"


def parse_description(description: str | None) -> tuple[str, str, str] | None:
    """'Bourke Street between Russell Street and Exhibition Street' -> (street, cross_a, cross_b).

    Returns None for descriptions that aren't street blocks, such as
    'Intersection of Lygon Street and Pelham Street' or 'Chester Lane from Flinders Lane'.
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
    block_id: str | None  # the normalised 2019 key, or None if unparseable
    segment_ids: tuple[int, ...]  # today's road segments that make up this block
    match_type: str  # exact | chain | no_street | no_path | unparseable

    @property
    def matched(self) -> bool:
        return bool(self.segment_ids)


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


def _street_graphs(segments: Iterable[Segment]) -> dict[str, dict[str, dict[str, list[int]]]]:
    """street -> cross street -> neighbouring cross street -> segment IDs joining them."""
    graphs: dict[str, dict[str, dict[str, list[int]]]] = defaultdict(lambda: defaultdict(dict))
    for seg in segments:
        street, a, b = seg.key.split("|")
        graphs[street][a].setdefault(b, []).append(seg.road_segment_id)
        graphs[street][b].setdefault(a, []).append(seg.road_segment_id)
    return graphs


def _shortest_chain(graph: dict[str, dict[str, list[int]]], start: str, end: str, max_hops: int):
    """Breadth-first search along one street; returns the hops [(u, v), ...] or None."""
    if start not in graph or end not in graph:
        return None
    previous: dict[str, str | None] = {start: None}
    queue = deque([(start, 0)])
    while queue:
        node, depth = queue.popleft()
        if node == end:
            hops, current = [], end
            while previous[current] is not None:
                hops.append((previous[current], current))
                current = previous[current]
            return hops[::-1]
        if depth == max_hops:
            continue
        for neighbour in sorted(graph[node]):  # sorted: deterministic results
            if neighbour not in previous:
                previous[neighbour] = node
                queue.append((neighbour, depth + 1))
    return None


def match_blocks(
    blocks: Iterable[tuple[str, str, str]], segments: Iterable[Segment], max_chain: int = MAX_CHAIN
) -> list[BlockMatch]:
    """Match each 2019 (street, cross_a, cross_b) to the chain of today's segments between them.

    exact      one hop: today has a segment with the same street and cross streets
               (every segment with that description is included)
    chain      2..max_chain hops along the same street, e.g. split at a laneway
    no_street  the street has no parseable segments today
    no_path    the street exists, but its segments don't connect the two cross streets
    """
    graphs = _street_graphs(segments)
    results = []
    for street, cross_a, cross_b in blocks:
        key = block_key(street, cross_a, cross_b)
        if key is None:
            results.append(BlockMatch(street, cross_a, cross_b, None, (), "unparseable"))
            continue
        s, a, b = key.split("|")
        if s not in graphs:
            results.append(BlockMatch(street, cross_a, cross_b, key, (), "no_street"))
            continue
        hops = _shortest_chain(graphs[s], a, b, max_chain)
        if not hops:
            results.append(BlockMatch(street, cross_a, cross_b, key, (), "no_path"))
            continue
        ids = sorted({seg_id for u, v in hops for seg_id in graphs[s][u][v]})
        results.append(
            BlockMatch(street, cross_a, cross_b, key, tuple(ids), "exact" if len(hops) == 1 else "chain")
        )
    return results
