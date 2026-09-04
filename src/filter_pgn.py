"""Filter raw Lichess PGNs into a documented supervised-learning corpus.

The old version checked only variant, result, and rating. This version keeps
those rules and adds the quality checks needed for the corrected thesis
baseline. Filtering decisions are separate from file writing so they can be
unit tested without processing the 198 GB raw database.

This module filters games, not individual moves. Opening-ply and clock-based
move filtering belong in sample generation because rejecting one move should
not necessarily reject the complete game.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field
import hashlib
import json
from pathlib import Path
from typing import Iterable, Optional

import chess
import chess.pgn


FINISHED_RESULTS = {"1-0", "0-1", "1/2-1/2"}
STANDARD_VARIANTS = {"standard", "chess"}


@dataclass(frozen=True)
class GameFilterConfig:
    """Rules that determine whether a complete game enters the corpus.

    Defaults describe the proposed primary supervised dataset: both players
    have Elo >= 2000, the game is finished standard chess, BOT accounts and
    custom starts are excluded, bullet is excluded, and at least 20 ply exist.

    Setting ``allowed_speeds=None`` disables speed filtering for an ablation.
    """

    min_elo: int = 2000
    min_plies: int = 20
    allowed_speeds: Optional[tuple[str, ...]] = ("blitz", "rapid", "classical")
    exclude_bots: bool = True
    require_standard_start: bool = True


@dataclass
class FilterStats:
    """Auditable counts produced by one filtering run."""

    games_seen: int = 0
    games_accepted: int = 0
    duplicate_games: int = 0
    rejection_reasons: Counter = field(default_factory=Counter)
    accepted_speeds: Counter = field(default_factory=Counter)

    def to_dict(self) -> dict:
        """Return a JSON-serializable representation for the run summary."""
        return {
            "games_seen": self.games_seen,
            "games_accepted": self.games_accepted,
            "duplicate_games": self.duplicate_games,
            "rejection_reasons": dict(sorted(self.rejection_reasons.items())),
            "accepted_speeds": dict(sorted(self.accepted_speeds.items())),
        }


def safe_int(value: object, default: int = 0) -> int:
    """Convert a PGN header without crashing on ``?`` or blank values."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def classify_speed(headers: chess.pgn.Headers) -> str:
    """Classify a Lichess game into a broad speed category.

    Lichess normally includes the category in Event (for example, ``Rated
    Blitz game``). If absent, use estimated duration: initial + 40 * increment.
    Unknown, correspondence, and multi-stage controls remain explicit rather
    than being silently assigned to another group.
    """

    event = headers.get("Event", "").casefold()
    for speed in ("ultrabullet", "bullet", "blitz", "rapid", "classical", "correspondence"):
        if speed in event:
            return speed

    time_control = headers.get("TimeControl", "").strip()
    if not time_control or time_control in {"-", "?"}:
        return "unknown"
    if "+" not in time_control or ":" in time_control or "/" in time_control:
        return "other"

    try:
        initial_text, increment_text = time_control.split("+", maxsplit=1)
        estimated_seconds = int(initial_text) + 40 * int(increment_text)
    except ValueError:
        return "unknown"

    if estimated_seconds < 29:
        return "ultrabullet"
    if estimated_seconds < 179:
        return "bullet"
    if estimated_seconds < 479:
        return "blitz"
    if estimated_seconds < 1499:
        return "rapid"
    return "classical"


def mainline_uci_moves(game: chess.pgn.Game) -> list[str]:
    """Materialize the mainline once for validation and deduplication."""
    return [move.uci() for move in game.mainline_moves()]


def game_fingerprint(game: chess.pgn.Game, moves: Optional[Iterable[str]] = None) -> str:
    """Create a stable identifier used to prevent duplicate games.

    The initial FEN and ordered move sequence define the chess trajectory. This
    is more reliable than player names and still catches duplicates whose
    nonessential headers differ.
    """

    if moves is None:
        moves = mainline_uci_moves(game)
    payload = f"{game.board().fen()}|{' '.join(moves)}"
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def validate_mainline(game: chess.pgn.Game) -> bool:
    """Replay every mainline move and confirm legality at that position."""

    board = game.board()
    try:
        for move in game.mainline_moves():
            if move not in board.legal_moves:
                return False
            board.push(move)
    except (AssertionError, ValueError):
        return False
    return True


def rejection_reason(
    game: chess.pgn.Game,
    config: GameFilterConfig,
    moves: Optional[list[str]] = None,
) -> Optional[str]:
    """Return the first ineligibility reason, or ``None`` when accepted.

    A reason instead of only True/False makes filtering auditable. The check
    order is stable so summary counts can be compared across runs.
    """

    headers = game.headers
    variant = headers.get("Variant", "Standard").casefold()
    if variant not in STANDARD_VARIANTS:
        return "non_standard_variant"

    if headers.get("Result", "*") not in FINISHED_RESULTS:
        return "unfinished_result"

    white_elo = safe_int(headers.get("WhiteElo"))
    black_elo = safe_int(headers.get("BlackElo"))
    if white_elo < config.min_elo or black_elo < config.min_elo:
        return "rating_below_threshold_or_missing"

    if config.exclude_bots:
        white_title = headers.get("WhiteTitle", "").casefold()
        black_title = headers.get("BlackTitle", "").casefold()
        if white_title == "bot" or black_title == "bot":
            return "bot_player"

    if config.require_standard_start and game.board().fen() != chess.STARTING_FEN:
        # game.board() respects SetUp/FEN, so this also catches imperfect headers.
        return "custom_starting_position"

    speed = classify_speed(headers)
    if config.allowed_speeds is not None and speed not in config.allowed_speeds:
        return f"excluded_speed:{speed}"

    if moves is None:
        moves = mainline_uci_moves(game)
    if len(moves) < config.min_plies:
        return "game_too_short"

    # python-chess records parse problems on Game.errors. Replaying adds an
    # explicit legality guarantee for the labels that will be generated later.
    if game.errors or not validate_mainline(game):
        return "invalid_or_illegal_mainline"

    return None


def write_summary(
    summary_path: Path,
    input_path: Path,
    output_path: Path,
    config: GameFilterConfig,
    stats: FilterStats,
) -> None:
    """Write the exact filter configuration and counts next to the PGN."""

    summary_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "input_pgn": str(input_path),
        "output_pgn": str(output_path),
        "filter_config": asdict(config),
        "statistics": stats.to_dict(),
    }
    with summary_path.open("w", encoding="utf-8") as stream:
        json.dump(payload, stream, indent=2)
        stream.write("\n")


def filter_games(
    input_pgn: str,
    output_pgn: str,
    config: GameFilterConfig = GameFilterConfig(),
    max_accepted_games: Optional[int] = None,
    max_scanned_games: Optional[int] = None,
    summary_path: Optional[str] = None,
) -> FilterStats:
    """Filter games, remove duplicates, and save an auditable JSON summary.

    ``max_accepted_games`` is useful for development, but the first N accepted
    games can be temporally biased. Final construction should combine these
    eligibility rules with the deterministic sampling/splitting stage next.

    ``max_scanned_games`` enables smoke tests without traversing a huge PGN.
    """

    input_path = Path(input_pgn)
    output_path = Path(output_pgn)
    summary = (
        Path(summary_path)
        if summary_path is not None
        else output_path.with_suffix(output_path.suffix + ".summary.json")
    )

    output_path.parent.mkdir(parents=True, exist_ok=True)
    stats = FilterStats()
    seen_fingerprints: set[str] = set()

    with input_path.open("r", encoding="utf-8", errors="ignore") as infile, output_path.open(
        "w", encoding="utf-8"
    ) as outfile:
        while True:
            if max_scanned_games is not None and stats.games_seen >= max_scanned_games:
                break
            if max_accepted_games is not None and stats.games_accepted >= max_accepted_games:
                break

            game = chess.pgn.read_game(infile)
            if game is None:
                break
            stats.games_seen += 1

            moves = mainline_uci_moves(game)
            reason = rejection_reason(game, config, moves)
            if reason is not None:
                stats.rejection_reasons[reason] += 1
                continue

            fingerprint = game_fingerprint(game, moves)
            if fingerprint in seen_fingerprints:
                stats.duplicate_games += 1
                stats.rejection_reasons["duplicate_game"] += 1
                continue
            seen_fingerprints.add(fingerprint)

            print(game, file=outfile, end="\n\n")
            stats.games_accepted += 1
            stats.accepted_speeds[classify_speed(game.headers)] += 1

            if stats.games_accepted % 500 == 0:
                print(f"Accepted {stats.games_accepted} games after scanning {stats.games_seen}...")

    write_summary(summary, input_path, output_path, config, stats)
    print(
        "Filtering complete.\n"
        f"Seen: {stats.games_seen}\n"
        f"Accepted: {stats.games_accepted}\n"
        f"Duplicates: {stats.duplicate_games}\n"
        f"Saved PGN: {output_path}\n"
        f"Saved summary: {summary}"
    )
    return stats


def filter_games_by_rating(
    input_pgn: str,
    output_pgn: str,
    min_elo: int = 2000,
    max_games: int = 5000,
) -> FilterStats:
    """Backward-compatible entry point for older command history.

    It now applies all corrected default quality rules in addition to rating.
    """

    return filter_games(
        input_pgn=input_pgn,
        output_pgn=output_pgn,
        config=GameFilterConfig(min_elo=min_elo),
        max_accepted_games=max_games,
    )


if __name__ == "__main__":
    # Development-sized output only. It is not the final sampled corpus.
    filter_games(
        input_pgn="data/raw/lichess_db_standard_rated_2026-02.pgn",
        output_pgn="data/filtered/lichess_2026_02_eligible_development.pgn",
        config=GameFilterConfig(),
        max_accepted_games=5000,
    )
