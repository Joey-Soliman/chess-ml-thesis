from pathlib import Path
import zstandard as zstd


def decompress_zst_file(input_path: str, output_path: str) -> None:
    input_file = Path(input_path)
    output_file = Path(output_path)

    output_file.parent.mkdir(parents=True, exist_ok=True)

    with input_file.open("rb") as compressed, output_file.open("wb") as decompressed:
        dctx = zstd.ZstdDecompressor()
        dctx.copy_stream(compressed, decompressed)

    print(f"Decompressed:\n  {input_file}\n-> {output_file}")


if __name__ == "__main__":
    input_path = "data/raw/lichess_db_standard_rated_2026-02.pgn.zst"
    output_path = "data/raw/lichess_db_standard_rated_2026-02.pgn"
    decompress_zst_file(input_path, output_path)