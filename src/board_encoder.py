import numpy as np
import chess

# Mapping piece type to index
PIECE_TO_INDEX = {
    (chess.PAWN, True): 0,
    (chess.KNIGHT, True): 1,
    (chess.BISHOP, True): 2,
    (chess.ROOK, True): 3,
    (chess.QUEEN, True): 4,
    (chess.KING, True): 5,

    (chess.PAWN, False): 6,
    (chess.KNIGHT, False): 7,
    (chess.BISHOP, False): 8,
    (chess.ROOK, False): 9,
    (chess.QUEEN, False): 10,
    (chess.KING, False): 11,
}

PIECE_VALUES = {
    chess.PAWN: 1,
    chess.KNIGHT: 3,
    chess.BISHOP: 3,
    chess.ROOK: 5,
    chess.QUEEN: 9,
    chess.KING: 0,
}


def compute_material(board: chess.Board):
    white_material = 0
    black_material = 0

    for square in chess.SQUARES:
        piece = board.piece_at(square)
        if piece is None:
            continue

        value = PIECE_VALUES[piece.piece_type]
        if piece.color == chess.WHITE:
            white_material += value
        else:
            black_material += value

    return white_material, black_material


def board_to_tensor(board: chess.Board) -> np.ndarray:
    """
    Convert a chess.Board into a (13, 8, 8) tensor.
    - 12 piece planes
    - 1 side to move plane
    """
    tensor = np.zeros((13, 8, 8), dtype=np.float32)

    # Piece planes (planes 0-11)
    for square in chess.SQUARES:
        piece = board.piece_at(square)

        if piece is None:
            continue

        piece_type = piece.piece_type
        color = piece.color  # True = white, False = black

        plane = PIECE_TO_INDEX[(piece_type, color)]

        row = chess.square_rank(square)
        col = chess.square_file(square)

        tensor[plane][row][col] = 1

    # Side to move (plane 12); all 1s for white, all 0s for black
    if board.turn == chess.WHITE:
        tensor[12][:,:] = 1.0


    return tensor

if __name__ == "__main__":
    board = chess.Board()
    tensor = board_to_tensor(board)
