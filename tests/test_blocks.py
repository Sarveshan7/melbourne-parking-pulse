import pytest

from parking_pulse.blocks import (
    block_key,
    build_segments,
    match_blocks,
    normalise_street,
    parse_description,
)


@pytest.mark.parametrize(
    "raw, expected",
    [
        ("BOURKE STREET", "BOURKE STREET"),
        ("Bourke Street", "BOURKE STREET"),
        ("  bourke   st. ", "BOURKE STREET"),
        ("St Kilda Road", "ST KILDA ROAD"),  # leading ST is Saint, not Street
        ("Lt Collins St", "LITTLE COLLINS STREET"),
        ("O'Connell Street", "OCONNELL STREET"),
        ("Flinders La", "FLINDERS LANE"),
        ("", None),
        (None, None),
    ],
)
def test_normalise_street(raw, expected):
    assert normalise_street(raw) == expected


def test_block_key_ignores_cross_street_order_and_case():
    a = block_key("BOURKE STREET", "RUSSELL STREET", "EXHIBITION STREET")
    b = block_key("Bourke St", "Exhibition Street", "Russell St")
    assert a == b == "BOURKE STREET|EXHIBITION STREET|RUSSELL STREET"


def test_block_key_needs_all_three_names():
    assert block_key("BOURKE STREET", "RUSSELL STREET", None) is None


def test_parse_description():
    assert parse_description("Exhibition Street between Little Collins Street and Bourke Street") == (
        "Exhibition Street",
        "Little Collins Street",
        "Bourke Street",
    )
    assert parse_description("Docklands Drive") is None
    assert parse_description(None) is None


SEGMENTS = build_segments(
    [
        (20141, "Exhibition Street between Little Collins Street and Bourke Street"),
        (20142, "Bourke Street between Russell Street and Exhibition Street"),
        (20143, "Bourke Street between Exhibition Street and Spring Street"),
        (20150, "Lonsdale Street between Swanston Street and Russell Street"),
        (20151, "Lonsdale Street between Russell Street and Exhibition Street"),
        (20142, "Bourke Street between Russell Street and Exhibition Street"),  # duplicate row
        (99999, "Docklands Drive"),  # unparseable, ignored
    ]
)


def test_build_segments_dedupes_and_skips_unparseable():
    assert sorted(s.road_segment_id for s in SEGMENTS) == [20141, 20142, 20143, 20150, 20151]


def test_exact_match_any_order():
    [m] = match_blocks([("BOURKE STREET", "EXHIBITION STREET", "RUSSELL STREET")], SEGMENTS)
    assert (m.road_segment_id, m.match_type) == (20142, "exact")


def test_unique_partial_match_on_one_cross_street():
    # "SPRING ST" side matches only one Bourke St segment, even though the other cross street differs.
    [m] = match_blocks([("BOURKE STREET", "SPRING STREET", "PARLIAMENT PLACE")], SEGMENTS)
    assert (m.road_segment_id, m.match_type) == (20143, "one_cross_street")


def test_ambiguous_partial_is_not_guessed():
    # Russell St is a cross street of two Lonsdale St segments: don't guess.
    [m] = match_blocks([("LONSDALE STREET", "RUSSELL STREET", "UNKNOWN LANE")], SEGMENTS)
    assert (m.road_segment_id, m.match_type) == (None, "ambiguous")


def test_no_candidate_and_unparseable():
    blocks = [("NOWHERE STREET", "A STREET", "B STREET"), ("BOURKE STREET", None, None)]
    results = match_blocks(blocks, SEGMENTS)
    assert [r.match_type for r in results] == ["no_candidate", "unparseable"]
