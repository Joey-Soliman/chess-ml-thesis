from pathlib import Path
import chess.pgn


def safe_int(value: str, default: int = 0) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


def filter_games_by_rating(
    input_pgn: str,
    output_pgn: str,
    min_elo: int = 2000,
    max_games: int = 5000,
) -> None:
    input_path = Path(input_pgn)
    output_path = Path(output_pgn)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    accepted = 0
    seen = 0

    with input_path.open("r", encoding="utf-8", errors="ignore") as infile, \
         output_path.open("w", encoding="utf-8") as outfile:

        while accepted < max_games:
            game = chess.pgn.read_game(infile)
            if game is None:
                break

            seen += 1

            headers = game.headers
            white_elo = safe_int(headers.get("WhiteElo"))
            black_elo = safe_int(headers.get("BlackElo"))
            variant = headers.get("Variant", "Standard")
            result = headers.get("Result", "*")

            # Keep only standard games with known result and both players above threshold
            if (
                variant == "Standard"
                and result in {"1-0", "0-1", "1/2-1/2"}
                and white_elo >= min_elo
                and black_elo >= min_elo
            ):
                print(game, file=outfile, end="\n\n")
                accepted += 1

                if accepted % 500 == 0:
                    print(f"Accepted {accepted} games...")

    print(f"Done.\nSeen: {seen}\nAccepted: {accepted}\nSaved to: {output_path}")


if __name__ == "__main__":
    filter_games_by_rating(
        input_pgn="data/raw/lichess_db_standard_rated_2026-02.pgn",
        output_pgn="data/filtered/lichess_2026_02_elo2000plus.pgn",
        min_elo=2000,
        max_games=5000,
    )