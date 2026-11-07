from split_puzzles import deduplicate_rows, partition_rows, puzzle_identity


def make_row(puzzle_id):
    return {
        "puzzle_id": puzzle_id,
        "source_fen": "source",
        "setup_move": "e2e4",
        "solution_moves": "e7e5",
    }


def identities(rows):
    return {puzzle_identity(row) for row in rows}


def test_deduplicate_rows_removes_repeated_puzzle_ids():
    rows = [make_row("a"), make_row("b"), make_row("a")]

    unique_rows, duplicate_count = deduplicate_rows(rows)

    assert identities(unique_rows) == {"a", "b"}
    assert duplicate_count == 1


def test_partition_is_deterministic_disjoint_and_complete():
    rows = [make_row(f"puzzle-{index}") for index in range(100)]

    first = partition_rows(rows, seed=42)
    second = partition_rows(list(reversed(rows)), seed=42)

    assert [puzzle_identity(row) for row in first["train"]] == [
        puzzle_identity(row) for row in second["train"]
    ]
    assert len(first["train"]) == 80
    assert len(first["val"]) == 10
    assert len(first["test"]) == 10

    train_ids = identities(first["train"])
    val_ids = identities(first["val"])
    test_ids = identities(first["test"])

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)
    assert train_ids | val_ids | test_ids == identities(rows)


def test_partition_changes_when_seed_changes():
    rows = [make_row(f"puzzle-{index}") for index in range(100)]

    first = partition_rows(rows, seed=42)
    second = partition_rows(rows, seed=43)

    assert identities(first["train"]) != identities(second["train"])
