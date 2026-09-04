"""Select a deterministic, broadly distributed sample from a very large PGN.

Reading every game in the 198 GB February database would be unnecessarily
expensive for the thesis experiments. Stopping after the first N eligible games
is fast but may overrepresent a narrow portion of the month. This module uses a
middle ground:

1. Divide the source file into evenly spaced byte regions.
2. Align each region to the next complete PGN ``[Event ...]`` header.
3. Scan the same configurable number of games from every region.
4. Apply the eligibility rules from ``filter_pgn.py``.
5. Keep the target number of eligible games with the smallest seeded hashes.

The result is deterministic for the same source file and configuration, covers
the entire file, and scans only a documented fraction of the raw database.
This is systematic window sampling rather than a mathematically perfect random
sample of every game; the summary records that limitation transparently.
"""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import csv
import hashlib
import heapq
import json
from pathlib import Path
from typing import BinaryIO, Iterator

import chess.pgn

from filter_pgn import (
    GameFilterConfig,
    classify_speed,
    game_fingerprint,
    mainline_uci_moves,
    rejection_reason,
    safe_int,
)


SPEED_POLICIES: dict[str, tuple[str, ...]] = {
    # Ultrabullet remains excluded from both policies because it represents an
    # especially different move-selection regime with extremely little time.
    "include_bullet": ("bullet", "blitz", "rapid", "classical"),
    "exclude_bullet": ("blitz", "rapid", "classical"),
}


@dataclass(frozen=True)
class SamplingConfig:
    """Configuration that fully identifies one representative sampling run."""

    target_games: int = 5000
    num_windows: int = 100
    games_per_window: int = 1000
    seed: int = 42
    speed_policy: str = "include_bullet"
    require_full_target: bool = True

    def validate(self) -> None:
        if self.target_games <= 0:
            raise ValueError("target_games must be positive.")
        if self.num_windows <= 0:
            raise ValueError("num_windows must be positive.")
        if self.games_per_window <= 0:
            raise ValueError("games_per_window must be positive.")
        if self.speed_policy not in SPEED_POLICIES:
            valid = ", ".join(sorted(SPEED_POLICIES))
            raise ValueError(f"Unknown speed_policy {self.speed_policy!r}; choose one of: {valid}.")


@dataclass
class SampledGame:
    """An eligible candidate retained by deterministic bottom-k sampling."""

    game: chess.pgn.Game
    fingerprint: str
    selection_key: int
    window_index: int
    byte_offset: int
    order_within_window: int
    plies: int


@dataclass
class SamplingStats:
    """Counts needed to audit source coverage and filtering effects."""

    source_bytes: int = 0
    games_scanned: int = 0
    eligible_candidates: int = 0
    selected_games: int = 0
    selected_duplicate_candidates: int = 0
    rejection_reasons: Counter = None
    games_scanned_by_window: dict[int, int] = None
    eligible_by_window: dict[int, int] = None

    def __post_init__(self) -> None:
        # Avoid mutable objects as dataclass defaults while keeping construction
        # concise at the call site.
        if self.rejection_reasons is None:
            self.rejection_reasons = Counter()
        if self.games_scanned_by_window is None:
            self.games_scanned_by_window = {}
        if self.eligible_by_window is None:
            self.eligible_by_window = {}

    def to_dict(self) -> dict:
        return {
            "source_bytes": self.source_bytes,
            "games_scanned": self.games_scanned,
            "eligible_candidates": self.eligible_candidates,
            "selected_games": self.selected_games,
            "selected_duplicate_candidates": self.selected_duplicate_candidates,
            "rejection_reasons": dict(sorted(self.rejection_reasons.items())),
            "games_scanned_by_window": self.games_scanned_by_window,
            "eligible_by_window": self.eligible_by_window,
        }


def build_filter_config(speed_policy: str) -> GameFilterConfig:
    """Translate the named experiment policy into explicit eligibility rules."""

    if speed_policy not in SPEED_POLICIES:
        valid = ", ".join(sorted(SPEED_POLICIES))
        raise ValueError(f"Unknown speed_policy {speed_policy!r}; choose one of: {valid}.")
    return GameFilterConfig(allowed_speeds=SPEED_POLICIES[speed_policy])


def window_offsets(file_size: int, num_windows: int) -> list[int]:
    """Return starting offsets for equal-width regions across the whole file.

    Starting at each region boundary ensures a one-window run begins at byte
    zero and cannot skip the only game in a small file. Nonzero offsets are
    aligned forward to the next Event header afterward.
    """

    if file_size <= 0:
        raise ValueError("The source PGN is empty.")
    if num_windows <= 0:
        raise ValueError("num_windows must be positive.")
    return [int(file_size * index / num_windows) for index in range(num_windows)]


def align_to_next_game(stream: BinaryIO, approximate_offset: int) -> int | None:
    """Seek to the next complete ``[Event`` header and return its byte offset.

    A byte offset may fall in the middle of UTF-8 text or a game. Working in
    binary mode lets us safely discard partial lines until the beginning of a
    new PGN is found. ``None`` means the end of file was reached first.
    """

    stream.seek(max(0, approximate_offset))
    if approximate_offset > 0:
        stream.readline()  # Discard the remainder of the partial current line.

    while True:
        line_offset = stream.tell()
        line = stream.readline()
        if not line:
            return None
        if line.startswith(b"[Event "):
            stream.seek(line_offset)
            return line_offset


def games_from_window(
    input_path: Path,
    approximate_offset: int,
    games_limit: int,
) -> Iterator[tuple[chess.pgn.Game, int, int]]:
    """Yield complete games and source locations from one sampling window.

    A fresh file handle is used per window. This keeps seeking independent and
    makes later parallelization possible without sharing parser state.
    """

    with input_path.open("rb") as binary_stream:
        aligned_offset = align_to_next_game(binary_stream, approximate_offset)
        if aligned_offset is None:
            return

        # TextIOWrapper would close the binary handle when it leaves scope. The
        # nested context is therefore the sole owner after alignment.
        import io

        with io.TextIOWrapper(binary_stream, encoding="utf-8", errors="ignore", newline=None) as text_stream:
            for order_within_window in range(games_limit):
                game_offset = binary_stream.tell()
                game = chess.pgn.read_game(text_stream)
                if game is None:
                    break
                yield game, game_offset, order_within_window


def selection_key(fingerprint: str, seed: int) -> int:
    """Convert a game ID and seed into a deterministic pseudo-random integer."""

    digest = hashlib.sha256(f"{seed}:{fingerprint}".encode("utf-8")).digest()
    return int.from_bytes(digest, byteorder="big", signed=False)


def consider_candidate(
    heap: list[tuple[int, str, SampledGame]],
    selected_ids: set[str],
    candidate: SampledGame,
    target_games: int,
) -> bool:
    """Retain the smallest seeded hashes using at most ``target_games`` memory.

    Python provides a min-heap, so the stored key is negated. The heap root is
    consequently the largest (worst) retained selection key and can be replaced
    whenever a better candidate is encountered.

    Returns False only when the same trajectory is already retained.
    """

    if candidate.fingerprint in selected_ids:
        return False

    entry = (-candidate.selection_key, candidate.fingerprint, candidate)
    if len(heap) < target_games:
        heapq.heappush(heap, entry)
        selected_ids.add(candidate.fingerprint)
        return True

    worst_selection_key = -heap[0][0]
    if candidate.selection_key < worst_selection_key:
        removed = heapq.heapreplace(heap, entry)[2]
        selected_ids.remove(removed.fingerprint)
        selected_ids.add(candidate.fingerprint)
    return True


def selected_records(heap: list[tuple[int, str, SampledGame]]) -> list[SampledGame]:
    """Return retained games in stable hash order for reproducible output."""

    return sorted((entry[2] for entry in heap), key=lambda record: record.selection_key)


def write_sampled_pgn(path: Path, records: list[SampledGame]) -> None:
    with path.open("w", encoding="utf-8") as stream:
        for record in records:
            print(record.game, file=stream, end="\n\n")


def write_sampling_manifest(path: Path, records: list[SampledGame]) -> None:
    """Preserve selection provenance and useful game metadata."""

    fieldnames = [
        "game_id",
        "selection_rank",
        "window_index",
        "byte_offset",
        "order_within_window",
        "site",
        "date",
        "white",
        "black",
        "white_elo",
        "black_elo",
        "result",
        "speed",
        "time_control",
        "plies",
    ]
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fieldnames)
        writer.writeheader()
        for rank, record in enumerate(records, start=1):
            headers = record.game.headers
            writer.writerow({
                "game_id": record.fingerprint,
                "selection_rank": rank,
                "window_index": record.window_index,
                "byte_offset": record.byte_offset,
                "order_within_window": record.order_within_window,
                "site": headers.get("Site", ""),
                "date": headers.get("Date", ""),
                "white": headers.get("White", ""),
                "black": headers.get("Black", ""),
                "white_elo": safe_int(headers.get("WhiteElo")),
                "black_elo": safe_int(headers.get("BlackElo")),
                "result": headers.get("Result", ""),
                "speed": classify_speed(headers),
                "time_control": headers.get("TimeControl", ""),
                "plies": record.plies,
            })


def sample_games(
    input_pgn: str,
    output_dir: str,
    config: SamplingConfig = SamplingConfig(),
) -> SamplingStats:
    """Sample eligible games across a large PGN and write audit artifacts."""

    config.validate()
    input_path = Path(input_pgn)
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=True)

    file_size = input_path.stat().st_size
    offsets = window_offsets(file_size, config.num_windows)
    filter_config = build_filter_config(config.speed_policy)
    stats = SamplingStats(source_bytes=file_size)
    heap: list[tuple[int, str, SampledGame]] = []
    selected_ids: set[str] = set()

    for window_index, approximate_offset in enumerate(offsets):
        window_scanned = 0
        window_eligible = 0
        for game, byte_offset, order_within_window in games_from_window(
            input_path,
            approximate_offset,
            config.games_per_window,
        ):
            window_scanned += 1
            stats.games_scanned += 1
            moves = mainline_uci_moves(game)
            reason = rejection_reason(game, filter_config, moves)
            if reason is not None:
                stats.rejection_reasons[reason] += 1
                continue

            stats.eligible_candidates += 1
            window_eligible += 1
            fingerprint = game_fingerprint(game, moves)
            candidate = SampledGame(
                game=game,
                fingerprint=fingerprint,
                selection_key=selection_key(fingerprint, config.seed),
                window_index=window_index,
                byte_offset=byte_offset,
                order_within_window=order_within_window,
                plies=len(moves),
            )
            if not consider_candidate(heap, selected_ids, candidate, config.target_games):
                stats.selected_duplicate_candidates += 1

        stats.games_scanned_by_window[window_index] = window_scanned
        stats.eligible_by_window[window_index] = window_eligible
        print(
            f"Window {window_index + 1}/{config.num_windows}: "
            f"scanned {window_scanned}, eligible {window_eligible}"
        )

    records = selected_records(heap)
    stats.selected_games = len(records)
    if config.require_full_target and len(records) < config.target_games:
        raise ValueError(
            f"Only {len(records)} unique eligible games were found; "
            f"target was {config.target_games}. Increase games_per_window or num_windows."
        )

    sampled_pgn = destination / "sampled_games.pgn"
    manifest_path = destination / "sampling_manifest.csv"
    summary_path = destination / "sampling_summary.json"
    write_sampled_pgn(sampled_pgn, records)
    write_sampling_manifest(manifest_path, records)

    summary = {
        "method": "evenly_spaced_byte_windows_with_seeded_bottom_k_selection",
        "limitation": (
            "Systematic window sampling covers the file but is not an exact uniform random "
            "sample of every game; byte regions can differ in game density and length."
        ),
        "input_pgn": str(input_path),
        "output_dir": str(destination),
        "sampling_config": asdict(config),
        "speed_policy_moves": list(SPEED_POLICIES[config.speed_policy]),
        "game_filter_config": asdict(filter_config),
        "window_offsets": offsets,
        "statistics": stats.to_dict(),
    }
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2)
        stream.write("\n")

    print(
        "Representative sampling complete.\n"
        f"Scanned: {stats.games_scanned}\n"
        f"Eligible candidates: {stats.eligible_candidates}\n"
        f"Selected: {stats.selected_games}\n"
        f"Saved to: {destination}"
    )
    return stats


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-pgn", required=True, help="Path to the raw decompressed PGN.")
    parser.add_argument("--output-dir", required=True, help="Directory for sampled PGN and metadata.")
    parser.add_argument("--target-games", type=int, default=5000)
    parser.add_argument("--num-windows", type=int, default=100)
    parser.add_argument("--games-per-window", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--speed-policy",
        choices=sorted(SPEED_POLICIES),
        default="include_bullet",
        help="Use include_bullet for baseline and exclude_bullet for the controlled experiment.",
    )
    parser.add_argument(
        "--allow-shortfall",
        action="store_true",
        help="Write fewer than target-games instead of failing when too few eligible games are found.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    sample_games(
        input_pgn=args.input_pgn,
        output_dir=args.output_dir,
        config=SamplingConfig(
            target_games=args.target_games,
            num_windows=args.num_windows,
            games_per_window=args.games_per_window,
            seed=args.seed,
            speed_policy=args.speed_policy,
            require_full_target=not args.allow_shortfall,
        ),
    )
