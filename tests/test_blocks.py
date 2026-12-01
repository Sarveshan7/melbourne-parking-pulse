import pytest

from parking_pulse.blocks import (
    block_key,
    block_name,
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
        ("A'Beckett Street", "ABECKETT STREET"),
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


def test_block_key_needs_two_different_cross_streets():
    assert block_key("BOURKE STREET", "RUSSELL STREET", None) is None
    assert block_key("BOURKE STREET", "RUSSELL STREET", "Russell St") is None


def test_block_name():
    assert block_name("CITY ROAD|KINGS WAY|POWER STREET") == "City Road (Kings Way – Power Street)"


def test_parse_description():
    assert parse_description("Exhibition Street between Little Collins Street and Bourke Street") == (
        "Exhibition Street",
        "Little Collins Street",
        "Bourke Street",
    )
    assert parse_description("Intersection of Lygon Street and Pelham Street") is None
    assert parse_description("Chester Lane from Flinders Lane") is None
    assert parse_description(None) is None


SEGMENTS = build_segments(
    [
        # Bourke St: one segment per block, and a duplicate description with another ID
        (20142, "Bourke Street between Russell Street and Exhibition Street"),
        (20144, "Bourke Street between Russell Street and Exhibition Street"),
        (20143, "Bourke Street between Exhibition Street and Spring Street"),
        # City Road: the 2019 block Kings Way-Power St is split in two today
        (22050, "City Road between Power Street and Balston Street"),
        (22048, "City Road between Balston Street and Kings Way"),
        (22040, "City Road between Kings Way and Clarke Street"),
        # La Trobe St: the Wills St-William St piece is missing today (a gap)
        (20024, "La Trobe Street between Elizabeth Street and Queen Street"),
        (20026, "La Trobe Street between Queen Street and Wills Street"),
        (20028, "La Trobe Street between William Street and King Street"),
        # A street split into 6 pieces: longer than MAX_CHAIN
        (30001, "Long Road between A Street and B Street"),
        (30002, "Long Road between B Street and C Street"),
        (30003, "Long Road between C Street and D Street"),
        (30004, "Long Road between D Street and E Street"),
        (30005, "Long Road between E Street and F Street"),
        (30006, "Long Road between F Street and G Street"),
        (20142, "Bourke Street between Russell Street and Exhibition Street"),  # duplicate row
        (99999, "Intersection of Lygon Street and Pelham Street"),  # not a block, ignored
    ]
)


def match_one(street, a, b):
    [m] = match_blocks([(street, a, b)], SEGMENTS)
    return m


def test_build_segments_dedupes_and_skips_non_blocks():
    ids = {s.road_segment_id for s in SEGMENTS}
    assert 99999 not in ids and len(ids) == 15


def test_exact_match_includes_every_segment_with_that_description():
    m = match_one("BOURKE STREET", "EXHIBITION STREET", "RUSSELL STREET")
    assert (m.segment_ids, m.match_type) == ((20142, 20144), "exact")
    assert m.block_id == "BOURKE STREET|EXHIBITION STREET|RUSSELL STREET"


def test_chain_joins_a_block_split_at_a_laneway():
    m = match_one("CITY ROAD", "KINGS WAY", "POWER STREET")
    assert (m.segment_ids, m.match_type) == ((22048, 22050), "chain")


def test_gap_is_not_matched_to_the_neighbouring_block():
    # The old one-cross-street rule would have picked William-King (the next block). Never guess.
    m = match_one("LA TROBE STREET", "WILLIAM STREET", "QUEEN STREET")
    assert (m.segment_ids, m.match_type, m.matched) == ((), "no_path", False)


def test_chain_longer_than_limit_is_not_matched():
    assert match_one("LONG ROAD", "A STREET", "E STREET").match_type == "chain"  # 4 hops: allowed
    assert match_one("LONG ROAD", "A STREET", "F STREET").match_type == "no_path"  # 5 hops: too long


def test_no_street_and_unparseable():
    assert match_one("NOWHERE STREET", "A STREET", "B STREET").match_type == "no_street"
    assert match_one("BOURKE STREET", None, None).match_type == "unparseable"
