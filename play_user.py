"""Play as White against the trained NeuralAI from agents.py.

Place this file beside agents.py and brain.npz, then run:
    python play_user.py

Requires: pygame, python-chess, numpy
"""
import sys
import pygame
import chess
from agents import NeuralAI

BOARD_SIZE = 640
SQ = BOARD_SIZE // 8
PANEL_W = 260
WIDTH, HEIGHT = BOARD_SIZE + PANEL_W, BOARD_SIZE
LIGHT = (181, 136, 99)
DARK = (238, 216, 181)
HIGHLIGHT = (246, 226, 91)
LAST_MOVE = (130, 190, 220)
WHITE_PIECES = {chess.KING:'♔', chess.QUEEN:'♕', chess.ROOK:'♖', chess.BISHOP:'♗', chess.KNIGHT:'♘', chess.PAWN:'♙'}
BLACK_PIECES = {chess.KING:'♚', chess.QUEEN:'♛', chess.ROOK:'♜', chess.BISHOP:'♝', chess.KNIGHT:'♞', chess.PAWN:'♟'}


def main():
    pygame.init()
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption('Play against Net')
    clock = pygame.time.Clock()
    piece_font = pygame.font.SysFont('segoeuisymbol,dejavusans,arial', 60)
    ui_font = pygame.font.SysFont('arial', 20)
    title_font = pygame.font.SysFont('arial', 27, bold=True)

    # Load the same saved network used by the training project.
    net = NeuralAI(path='brain.npz')
    board = chess.Board()
    selected = None
    legal_targets = []
    last_move = None
    message = 'Your turn: White'
    result_saved = False
    running = True

    def save_result():
        nonlocal result_saved, message
        if result_saved or not board.is_game_over():
            return
        outcome = board.outcome()
        if outcome is None:
            return
        # The project trains from the final board and White's result.
        white_result = 0 if outcome.winner is None else (1 if outcome.winner == chess.WHITE else -1)
        try:
            net.learn(board, white_result)
            net.save()
            result_saved = True
            label = 'Draw' if white_result == 0 else ('You won' if white_result == 1 else 'Net won')
            message = f'{label}. Learned and saved.'
        except Exception as exc:
            result_saved = True
            message = f'Game over. Learning/save error: {exc}'

    while running:
        # Net plays Black. Its turn is processed outside the event loop.
        if not board.is_game_over() and board.turn == chess.BLACK:
            message = 'Net is thinking...'
            pygame.display.set_caption('Net is thinking...')
            pygame.display.flip()
            try:
                move = net.choose(board, explore=0)
                if move is None or move not in board.legal_moves:
                    message = 'Net returned no legal move.'
                else:
                    board.push(move)
                    last_move = move
                    message = 'Your turn: White'
            except Exception as exc:
                message = f'Net move error: {exc}'
            save_result()

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_r:
                    board.reset()
                    selected = None
                    legal_targets = []
                    last_move = None
                    result_saved = False
                    message = 'New game. Your turn: White'
                elif event.key == pygame.K_ESCAPE:
                    selected = None
                    legal_targets = []
            elif event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if board.is_game_over() or board.turn != chess.WHITE:
                    continue
                x, y = event.pos
                if x >= BOARD_SIZE or y >= BOARD_SIZE:
                    continue
                file_ = x // SQ
                rank = 7 - (y // SQ)
                square = chess.square(file_, rank)
                piece = board.piece_at(square)
                if selected is None:
                    if piece and piece.color == chess.WHITE:
                        selected = square
                        legal_targets = [m.to_square for m in board.legal_moves if m.from_square == square]
                else:
                    candidate = chess.Move(selected, square)
                    moving = board.piece_at(selected)
                    if moving and moving.piece_type == chess.PAWN and chess.square_rank(square) == 7:
                        candidate.promotion = chess.QUEEN
                    if candidate in board.legal_moves:
                        board.push(candidate)
                        last_move = candidate
                        selected = None
                        legal_targets = []
                        message = 'Net is thinking...'
                        save_result()
                    elif piece and piece.color == chess.WHITE:
                        selected = square
                        legal_targets = [m.to_square for m in board.legal_moves if m.from_square == square]
                    else:
                        selected = None
                        legal_targets = []

        screen.fill((30, 32, 38))
        for rank in range(8):
            for file_ in range(8):
                square = chess.square(file_, 7-rank)
                rect = pygame.Rect(file_*SQ, rank*SQ, SQ, SQ)
                color = LIGHT if (file_ + (7-rank)) % 2 == 0 else DARK
                if last_move and square in (last_move.from_square, last_move.to_square):
                    color = LAST_MOVE
                if square == selected:
                    color = HIGHLIGHT
                pygame.draw.rect(screen, color, rect)
                if square in legal_targets:
                    pygame.draw.circle(screen, (35, 105, 55), rect.center, 10 if board.piece_at(square) is None else 27, 4)
                piece = board.piece_at(square)
                if piece:
                    glyph = (WHITE_PIECES if piece.color else BLACK_PIECES)[piece.piece_type]
                    ink = (250, 250, 245) if piece.color else (25, 25, 28)
                    outline = (35, 35, 35) if piece.color else (235, 235, 225)
                    img = piece_font.render(glyph, True, ink)
                    screen.blit(img, img.get_rect(center=rect.center))

        panel_x = BOARD_SIZE + 20
        screen.blit(title_font.render('You vs Net', True, (245,245,245)), (panel_x, 28))
        screen.blit(ui_font.render('You: White', True, (235,235,235)), (panel_x, 85))
        screen.blit(ui_font.render('Net: Black', True, (235,235,235)), (panel_x, 115))
        games = getattr(net, 'games', '?')
        screen.blit(ui_font.render(f'Training games: {games}', True, (190,205,220)), (panel_x, 165))
        screen.blit(ui_font.render('Click a piece, then a square.', True, (220,220,220)), (panel_x, 225))
        screen.blit(ui_font.render('Promotion: Queen automatically', True, (220,220,220)), (panel_x, 255))
        screen.blit(ui_font.render('R: restart   Esc: deselect', True, (220,220,220)), (panel_x, 285))
        if board.is_game_over():
            status = board.result()
            screen.blit(ui_font.render(f'Result: {status}', True, (255,220,120)), (panel_x, 355))
        # Wrap status text in the side panel.
        words, lines, current = message.split(), [], ''
        for word in words:
            trial = (current + ' ' + word).strip()
            if ui_font.size(trial)[0] > PANEL_W-40 and current:
                lines.append(current)
                current = word
            else:
                current = trial
        if current:
            lines.append(current)
        for i, line in enumerate(lines[:7]):
            screen.blit(ui_font.render(line, True, (255,220,130)), (panel_x, 420+i*27))

        pygame.display.set_caption('Play against Net')
        pygame.display.flip()
        clock.tick(30)

    pygame.quit()
    sys.exit(0)


if __name__ == '__main__':
    main()
