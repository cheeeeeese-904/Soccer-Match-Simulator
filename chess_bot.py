import pygame
import chess
import requests
from io import BytesIO
import math
import random

# ---------- SETTINGS ----------
WIDTH = 640
SQ = WIDTH // 8
FPS = 60

# ---------- INIT ----------
pygame.init()
screen = pygame.display.set_mode((WIDTH, WIDTH))
pygame.display.set_caption("Chess Bot")
clock = pygame.time.Clock()

board = chess.Board()
last_move = None

# font for status messages
font = pygame.font.SysFont(None, 40)

# ---------- PIECE VALUES FOR BOT ----------
piece_values = {
    chess.PAWN: 100,
    chess.KNIGHT: 320,
    chess.BISHOP: 330,
    chess.ROOK: 500,
    chess.QUEEN: 900,
    chess.KING: 20000
}

# ---------- POSITIONAL HELPERS ----------
CENTER_SQUARES = {
    chess.D4, chess.E4, chess.D5, chess.E5,
    chess.C3, chess.D3, chess.E3, chess.F3,
    chess.C4, chess.F4,
    chess.C5, chess.F5,
    chess.C6, chess.D6, chess.E6, chess.F6
}

def positional_bonus(piece, sq):
    bonus = 0
    # center activity
    if sq in CENTER_SQUARES:
        if piece.piece_type in (chess.KNIGHT, chess.BISHOP):
            bonus += 15
        elif piece.piece_type == chess.QUEEN:
            bonus += 5
    # pawn advancement
    if piece.piece_type == chess.PAWN:
        rank = chess.square_rank(sq)
        if piece.color:  # white
            bonus += rank * 2
        else:  # black
            bonus += (7 - rank) * 2
    return bonus

# ---------- MOVE ORDERING ----------
def ordered_moves(bd):
    moves = list(bd.legal_moves)
    moves.sort(
        key=lambda m: (
            bd.is_capture(m),
            bd.gives_check(m)
        ),
        reverse=True
    )
    return moves

# ---------- EVALUATION ----------
def evaluate(bd):
    if bd.is_checkmate():
        return -99999 if bd.turn else 99999
    if bd.is_stalemate():
        return 0

    score = 0
    for sq in chess.SQUARES:
        piece = bd.piece_at(sq)
        if piece:
            val = piece_values[piece.piece_type]
            pos = positional_bonus(piece, sq)
            total = val + pos
            score += total if piece.color else -total
    return score

# ---------- QUIESCENCE SEARCH (CAPPED) ----------
def quiescence(bd, alpha, beta, q_depth=4):
    stand_pat = evaluate(bd)
    if stand_pat >= beta:
        return beta
    if alpha < stand_pat:
        alpha = stand_pat

    if q_depth == 0:
        return stand_pat

    for move in bd.legal_moves:
        if not bd.is_capture(move):
            continue
        bd.push(move)
        score = -quiescence(bd, -beta, -alpha, q_depth - 1)
        bd.pop()

        if score >= beta:
            return beta
        if score > alpha:
            alpha = score
    return alpha

# ---------- BOT MINIMAX ----------
def minimax(bd, depth, alpha, beta, maximizing):
    if depth == 0 or bd.is_game_over():
        return quiescence(bd, alpha, beta)

    moves = ordered_moves(bd)

    if maximizing:
        best = -math.inf
        for m in moves:
            bd.push(m)
            score = minimax(bd, depth - 1, alpha, beta, False)
            bd.pop()
            if score > best:
                best = score
            if score > alpha:
                alpha = score
            if beta <= alpha:
                break
        return best
    else:
        best = math.inf
        for m in moves:
            bd.push(m)
            score = minimax(bd, depth - 1, alpha, beta, True)
            bd.pop()
            if score < best:
                best = score
            if score < beta:
                beta = score
            if beta <= alpha:
                break
        return best

def find_best_move(bd, depth=3):
    best_move = None
    best_score = math.inf
    moves = ordered_moves(bd)

    for m in moves:
        bd.push(m)
        score = minimax(bd, depth - 1, -math.inf, math.inf, True)
        bd.pop()

        if score < best_score:
            best_score = score
            best_move = m
        elif score == best_score and random.random() < 0.2:
            best_move = m

    return best_move

# ---------- LOAD PIECES FROM INTERNET ----------
urls = {
    "wp": "https://images.chesscomfiles.com/chess-themes/pieces/neo/150/wp.png",
    "wr": "https://images.chesscomfiles.com/chess-themes/pieces/neo/150/wr.png",
    "wn": "https://images.chesscomfiles.com/chess-themes/pieces/neo/150/wn.png",
    "wb": "https://images.chesscomfiles.com/chess-themes/pieces/neo/150/wb.png",
    "wq": "https://images.chesscomfiles.com/chess-themes/pieces/neo/150/wq.png",
    "wk": "https://images.chesscomfiles.com/chess-themes/pieces/neo/150/wk.png",
    "bp": "https://images.chesscomfiles.com/chess-themes/pieces/neo/150/bp.png",
    "br": "https://images.chesscomfiles.com/chess-themes/pieces/neo/150/br.png",
    "bn": "https://images.chesscomfiles.com/chess-themes/pieces/neo/150/bn.png",
    "bb": "https://images.chesscomfiles.com/chess-themes/pieces/neo/150/bb.png",
    "bq": "https://images.chesscomfiles.com/chess-themes/pieces/neo/150/bq.png",
    "bk": "https://images.chesscomfiles.com/chess-themes/pieces/neo/150/bk.png"
}

pieces = {}
for key, url in urls.items():
    img_data = requests.get(url).content
    img = pygame.image.load(BytesIO(img_data))
    img = pygame.transform.scale(img, (SQ, SQ))
    pieces[key] = img

# ---------- HELPERS ----------
def mouse_to_square(pos):
    x, y = pos
    col = x // SQ
    row = y // SQ
    return chess.square(col, 7 - row)

def draw_status():
    if board.is_checkmate():
        text = "Checkmate!"
    elif board.is_stalemate():
        text = "Stalemate"
    elif board.is_check():
        text = "Check!"
    else:
        text = ""
    if text:
        msg = font.render(text, True, (255, 0, 0))
        screen.blit(msg, (10, 10))

def highlight_moves(sq):
    for move in board.legal_moves:
        if move.from_square == sq:
            col = chess.square_file(move.to_square)
            row = 7 - chess.square_rank(move.to_square)
            circle = pygame.Surface((SQ, SQ), pygame.SRCALPHA)
            pygame.draw.circle(circle, (0, 0, 255, 100), (SQ // 2, SQ // 2), SQ // 3)
            screen.blit(circle, (col * SQ, row * SQ))

# ---------- DRAW BOARD ----------
def draw_board(dragging, start_sq):
    colors = [(240, 217, 181), (181, 136, 99)]
    screen.fill((0, 0, 0))
    for r in range(8):
        for c in range(8):
            pygame.draw.rect(screen, colors[(r + c) % 2], (c * SQ, r * SQ, SQ, SQ))

    # highlight last move
    if last_move:
        for sq in [last_move.from_square, last_move.to_square]:
            col = chess.square_file(sq)
            row = 7 - chess.square_rank(sq)
            highlight = pygame.Surface((SQ, SQ))
            highlight.set_alpha(100)
            highlight.fill((255, 255, 0))
            screen.blit(highlight, (col * SQ, row * SQ))

    # highlight legal moves for selected piece
    if dragging and start_sq is not None:
        highlight_moves(start_sq)

    # draw pieces
    for sq in chess.SQUARES:
        piece = board.piece_at(sq)
        if piece:
            if dragging and start_sq == sq:
                continue
            col = chess.square_file(sq)
            row = 7 - chess.square_rank(sq)
            key = ("w" if piece.color else "b") + piece.symbol().lower()
            screen.blit(pieces[key], (col * SQ, row * SQ))

# ---------- MAIN LOOP ----------
dragging = False
start_sq = None

running = True
while running:
    clock.tick(FPS)
    for event in pygame.event.get():
        if event.type == pygame.QUIT:
            running = False

        # pick up piece
        if event.type == pygame.MOUSEBUTTONDOWN and board.turn and not board.is_game_over():
            sq = mouse_to_square(pygame.mouse.get_pos())
            piece = board.piece_at(sq)
            if piece and piece.color:
                dragging = True
                start_sq = sq

        # drop piece
        if event.type == pygame.MOUSEBUTTONUP and dragging:
            end_sq = mouse_to_square(pygame.mouse.get_pos())
            piece = board.piece_at(start_sq)
            if piece:
                if piece.piece_type == chess.PAWN and chess.square_rank(end_sq) in [0, 7]:
                    move = chess.Move(start_sq, end_sq, promotion=chess.QUEEN)
                else:
                    move = chess.Move(start_sq, end_sq)
                if move in board.legal_moves:
                    board.push(move)
                    last_move = move
                    if not board.is_game_over():
                        bot_move = find_best_move(board, depth=3)
                        if bot_move is not None:
                            board.push(bot_move)
                            last_move = bot_move
            dragging = False
            start_sq = None

    draw_board(dragging, start_sq)

    if dragging and start_sq is not None:
        piece = board.piece_at(start_sq)
        if piece:
            key = ("w" if piece.color else "b") + piece.symbol().lower()
            img = pieces[key]
            x, y = pygame.mouse.get_pos()
            screen.blit(img, (x - SQ // 2, y - SQ // 2))

    draw_status()
    pygame.display.flip()

pygame.quit()
