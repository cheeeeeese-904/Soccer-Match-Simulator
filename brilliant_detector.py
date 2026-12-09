import chess
import chess.engine
import chess.pgn
from tqdm import tqdm   # loading bar

# === CONFIG ===
ENGINE_PATH = r"C:\SFML-3.0.2\ds\stockfish-windows-x86-64-avx2.exe"
PGN_PATH = r"C:\SFML-3.0.2\ds\game.pgn"

NODES = 200000            # ~0.1 sec per move on most CPUs
BRILLIANT_THRESHOLD = 50  # 0.50 pawns
MULTIPV = 2               # Only need best + played move
# ===============================

def centipawn(score, turn):
    s = score.pov(turn)
    if s.is_mate():
        return 100000 if s.mate() > 0 else -100000
    return s.score()

def piece_value(piece):
    if piece.piece_type == chess.PAWN: return 1
    if piece.piece_type == chess.KNIGHT: return 3
    if piece.piece_type == chess.BISHOP: return 3
    if piece.piece_type == chess.ROOK: return 5
    if piece.piece_type == chess.QUEEN: return 9
    return 0

def main():
    engine = chess.engine.SimpleEngine.popen_uci(ENGINE_PATH)

    with open(PGN_PATH, "r", encoding="utf-8") as f:
        game = chess.pgn.read_game(f)

    board = game.board()
    moves = list(game.mainline_moves())

    print(f"Analyzing: {game.headers.get('White', '?')} vs {game.headers.get('Black', '?')}")
    print(f"Event: {game.headers.get('Event', '?')}")
    print("-" * 40)

    # Loading bar
    for move in tqdm(moves, desc="Analyzing moves", ncols=80):

        san = board.san(move)

        # Skip quiet moves to speed up
        if "x" not in san and "+" not in san and "#" not in san:
            board.push(move)
            continue

        info = engine.analyse(
            board,
            limit=chess.engine.Limit(nodes=NODES),
            multipv=MULTIPV
        )

        played = move
        best_move = info[0]["pv"][0]

        eval_best = centipawn(info[0]["score"], board.turn)

        # Find eval of played move
        eval_played = None
        for line in info:
            if line["pv"][0] == played:
                eval_played = centipawn(line["score"], board.turn)
                break

        if eval_played is None:
            board.push(move)
            continue

        diff = abs(eval_best - eval_played)

        # Sacrifice detection
        material_before = sum(piece_value(p) for p in board.piece_map().values())
        board.push(played)
        material_after = sum(piece_value(p) for p in board.piece_map().values())
        is_sacrifice = material_after < material_before

        # Brilliant criteria
        is_not_best = played != best_move
        is_close_eval = diff <= BRILLIANT_THRESHOLD
        is_tactical = ("x" in san or "+" in san or "#" in san)

        if is_not_best and is_close_eval and (is_tactical or is_sacrifice):
            print("\nBRILLIANT MOVE FOUND:", san)
            print(f"  Best eval: {eval_best/100:.2f}")
            print(f"  Played eval: {eval_played/100:.2f}")
            print(f"  Δ = {diff/100:.2f}")
            print("-" * 40)

    engine.quit()

if __name__ == "__main__":
    main()
