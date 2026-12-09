import chess
import chess.engine
import chess.pgn

# === CONFIG ===
ENGINE_PATH = "stockfish.exe"   # Path to your Stockfish binary
PGN_PATH = "game.pgn"           # PGN file to analyze
DEPTH = 20                      # Analysis depth (increase = slower, more accurate)
BRILLIANT_THRESHOLD = 50        # Max eval difference in centipawns (50 = 0.50 pawns)

# ===============================

def centipawn(score, turn):
    s = score.pov(turn)
    if s.is_mate():
        # Treat mate scores as large centipawn values
        return 100000 if s.mate() > 0 else -100000
    return s.score()

def main():
    engine = chess.engine.SimpleEngine.popen_uci(ENGINE_PATH)

    with open(PGN_PATH, "r", encoding="utf-8") as f:
        game = chess.pgn.read_game(f)

    board = game.board()
    move_number = 1

    print(f"Analyzing: {game.headers.get('White', '?')} vs {game.headers.get('Black', '?')}")
    print(f"Event: {game.headers.get('Event', '?')}")
    print("-" * 40)

    for move in game.mainline_moves():
        info = engine.analyse(
            board,
            limit=chess.engine.Limit(depth=DEPTH),
            multipv=3
        )

        played = move
        best_move = info[0]["pv"][0]

        eval_best = centipawn(info[0]["score"], board.turn)

        # Find eval of played move if it's in the top lines, else skip
        eval_played = None
        for line in info:
            if line["pv"][0] == played:
                eval_played = centipawn(line["score"], board.turn)
                break

        if eval_played is None:
            # Played move not in top multipv lines, likely bad
            board.push(move)
            move_number += 1 if board.turn == chess.BLACK else 0
            continue

        diff = abs(eval_best - eval_played)

        # Brilliant criteria:
        # 1. Played move is NOT the top engine move
        # 2. Eval stays within BRILLIANT_THRESHOLD
        # 3. Move is "interesting" (capture, check, or sacrifice)
        is_not_best = played != best_move
        is_close_eval = diff <= BRILLIANT_THRESHOLD

        # Check if it's a capture or check
        san = board.san(played)
        is_tactical = "x" in san or "+" in san or "#" in san

        # Sacrifice heuristic: you give up material (simple version)
        material_before = sum(piece_value(p) for p in board.piece_map().values())
        board.push(played)
        material_after = sum(piece_value(p) for p in board.piece_map().values())
        is_sacrifice = material_after < material_before

        if is_not_best and is_close_eval and (is_tactical or is_sacrifice):
            side = "White" if board.turn == chess.BLACK else "Black"
            print(f"Brilliant? {side} move {move_number}: {san}")
            print(f"  Best eval: {eval_best/100:.2f}, Played eval: {eval_played/100:.2f}, Δ = {diff/100:.2f}")
            print(f"  SAN: {san}")
            print("-" * 40)

        # Increment move number correctly
        move_number += 1 if board.turn == chess.BLACK else 0

    engine.quit()

def piece_value(piece):
    if piece.piece_type == chess.PAWN:
        return 1
    if piece.piece_type == chess.KNIGHT:
        return 3
    if piece.piece_type == chess.BISHOP:
        return 3
    if piece.piece_type == chess.ROOK:
        return 5
    if piece.piece_type == chess.QUEEN:
        return 9
    return 0

if __name__ == "__main__":
    main()
