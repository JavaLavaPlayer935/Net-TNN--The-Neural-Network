"""The match viewer.  SPACE pause | UP/DOWN speed | 1-3 AI level | 0 random | R restart"""
import sys, threading
import chess, pygame
from agents import ClassicAI, NeuralAI

SQ, W, H = 80, 1040, 720
NAMES = {1: "pawn", 2: "knight", 3: "bishop", 4: "rook", 5: "queen", 6: "king"}
GLYPH = {1: "♟", 2: "♞", 3: "♝", 4: "♜", 5: "♛", 6: "♚"}
MAX_PLIES = 200

class Game:
    def __init__(self):
        self.net, self.ai = NeuralAI(), ClassicAI(depth=2)
        self.record = [0, 0, 0]          # net wins, draws, AI wins
        self.net_white = True
        self.reset()

    def reset(self):
        self.board = chess.Board()
        self.log, self.taken = [], {True: [], False: []}
        self.result, self.thinking, self.pending = None, False, None
        self.id = getattr(self, "id", 0) + 1

    def player(self):
        return self.net if self.board.turn == self.net_white else self.ai

    def feed(self, move):
        """Both players send moves here. Illegal moves are rejected."""
        b = self.board
        if move not in b.legal_moves: raise ValueError(f"illegal move {move}")
        who = self.player().name
        victim = chess.PAWN if b.is_en_passant(move) else b.piece_type_at(move.to_square)
        text = f"{who}: {b.san(move)}"
        if victim:
            self.taken[b.turn].append(victim)
            text += f"  took {NAMES[victim]}!"
        b.push(move)
        self.log.append((text, bool(victim)))
        over = b.outcome(claim_draw=True)
        if over or len(b.move_stack) >= MAX_PLIES:
            self.finish(over.winner if over else None)

    def finish(self, winner):
        r = 0 if winner is None else (1 if winner else -1)
        net_r = r if self.net_white else -r
        self.record[1 - net_r] += 1
        self.result = "Draw" if r == 0 else (self.net.name if net_r == 1 else self.ai.name) + " wins!"
        self.net.learn(self.board, r); self.net.save()

    def think(self):
        def work(board, player, gid):
            self.pending = (gid, player.choose(board))
        self.thinking = True
        threading.Thread(target=work, args=(self.board.copy(), self.player(), self.id), daemon=True).start()

def draw(screen, g, fonts, paused):
    big, small, pieces, mini = fonts
    screen.fill((28, 28, 32))
    b = g.board
    flip = not g.net_white                  # neural net always at the bottom
    last = b.peek() if b.move_stack else None
    for sq in chess.SQUARES:
        f, r = chess.square_file(sq), chess.square_rank(sq)
        x = (7 - f if flip else f) * SQ + 20
        y = (r if flip else 7 - r) * SQ + 40
        color = (240, 217, 181) if (f + r) % 2 else (181, 136, 99)
        if last and sq in (last.from_square, last.to_square):
            color = (230, 90, 80) if g.log[-1][1] and sq == last.to_square else (205, 210, 106)
        if b.is_check() and sq == b.king(b.turn): color = (220, 60, 60)
        pygame.draw.rect(screen, color, (x, y, SQ, SQ))
        p = b.piece_at(sq)
        if p:
            c = (x + SQ // 2, y + SQ // 2)
            edge = (20, 20, 20) if p.color else (230, 230, 230)
            for dx, dy in ((-2, 0), (2, 0), (0, -2), (0, 2)):
                s = pieces.render(GLYPH[p.piece_type], True, edge)
                screen.blit(s, s.get_rect(center=(c[0] + dx, c[1] + dy)))
            s = pieces.render(GLYPH[p.piece_type], True, (255, 255, 255) if p.color else (15, 15, 15))
            screen.blit(s, s.get_rect(center=c))

    def text(t, y, font=small, color=(230, 230, 230)):
        screen.blit(font.render(t, True, color), (690, y))

    text(f"{g.net.name} vs {g.ai.name} (lvl {g.ai.depth})", 40, big)
    text(f"Training games: {g.net.games}", 82)
    text("Net wins {}  Draws {}  AI wins {}".format(*g.record), 108)
    white_view = g.net.value(b) * (1 if b.turn else -1)
    net_view = white_view if g.net_white else -white_view
    text(f"Net thinks it is: {net_view:+.2f}", 146)
    pygame.draw.rect(screen, (80, 80, 85), (690, 174, 300, 14))
    pygame.draw.rect(screen, (90, 200, 120), (690, 174, int(150 * (net_view + 1)), 14))
    for label, color, y in (("Net captured", g.net_white, 210), ("AI captured", not g.net_white, 270)):
        text(label, y)
        row = "".join(GLYPH[t] for t in g.taken[color])
        screen.blit(mini.render(row, True, (255, 210, 120)), (690, y + 24))
    for i, (line, cap) in enumerate(g.log[-12:]):
        text(line, 340 + i * 26, color=(255, 120, 100) if cap else (200, 200, 200))
    status = g.result or ("Paused" if paused else f"{g.player().name} is thinking...")
    text(status, 670, big, (255, 220, 90))
    pygame.display.flip()

def main():
    pygame.init()
    screen = pygame.display.set_mode((W, H))
    pygame.display.set_caption("Neural Net vs Classic AI")
    sym = "segoeuisymbol,applesymbols,dejavusans,arialunicodems"
    fonts = (pygame.font.SysFont("arial", 24, bold=True), pygame.font.SysFont("arial", 19),
             pygame.font.SysFont(sym, 62), pygame.font.SysFont(sym, 24))
    g, clock = Game(), pygame.time.Clock()
    delay, paused, last_move, ended = 0, False, 0, 0
    while True:
        for e in pygame.event.get():
            if e.type == pygame.QUIT: pygame.quit(); sys.exit()
            if e.type == pygame.KEYDOWN:
                if e.key == pygame.K_SPACE: paused = not paused
                if e.key == pygame.K_UP: delay = max(0, delay - 200)
                if e.key == pygame.K_DOWN: delay += 200
                if e.key == pygame.K_r: g.reset()
                if e.unicode in ("0", "1", "2", "3"): g.ai.depth = int(e.unicode); g.reset()
        now = pygame.time.get_ticks()
        if g.result:
            ended = ended or now
            if now - ended > 0 and not paused:
                g.net_white = not g.net_white; g.reset(); ended = 0
        elif not paused:
            if not g.thinking: g.think()
            elif g.pending and now - last_move >= delay:
                gid, move = g.pending
                g.pending, g.thinking, last_move = None, False, now
                if gid == g.id: g.feed(move)
        draw(screen, g, fonts, paused)
        clock.tick(200)

if __name__ == "__main__":
    main()
