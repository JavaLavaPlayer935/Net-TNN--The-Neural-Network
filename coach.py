"""chess_game.py with Stockfish as coach.  python coach.py PATH_TO_STOCKFISH
It rates every move, and Net learns from Stockfish's score of each position."""
import math, os, random, sys
import chess, chess.engine
import numpy as np
import chess_game
from agents import encode, move_index, VALUES

if len(sys.argv) < 2:
    sys.exit(__doc__)
engine = chess.engine.SimpleEngine.popen_uci(sys.argv[1])      # full strength
MEMORY = "coach_memory.npz"
PIECE_HINT = 0.4         # how much piece values count in each lesson. 0 = turn the hint off

def material(board):
    """Piece count from the side to move: -1 (far behind) to 1 (far ahead)."""
    total = sum((1 if p.color == board.turn else -1) * VALUES[p.piece_type]
                for p in board.piece_map().values())
    return math.tanh(total / 400)

def analyse(board):
    """Centipawns for the side to move, and Stockfish's preferred move."""
    if board.is_checkmate(): return -10000, None
    if board.is_game_over(): return 0, None
    info = engine.analyse(board, chess.engine.Limit(depth=8))
    return info["score"].pov(board.turn).score(mate_score=10000), info.get("pv", [None])[0]

def rate(board, move, best, before, after):
    loss = max(0, max(-1000, min(1000, before)) - max(-1000, min(1000, after)))
    mine = board.piece_type_at(move.from_square)
    victim = board.piece_type_at(move.to_square)
    sacrifice = (mine != chess.PAWN and VALUES[mine] > VALUES.get(victim, 0)
                 and any(VALUES[board.piece_type_at(s)] < VALUES[mine]
                         for s in board.attackers(not board.turn, move.to_square)
                         if board.piece_type_at(s) != chess.KING))
    if loss <= 20 and sacrifice and -100 < after < 600: return "Brilliant!!"
    if move == best: return "Best"
    for limit, label in ((20, "Excellent"), (50, "Good"), (100, "Inaccuracy"), (300, "Mistake")):
        if loss <= limit: return label
    return "Blunder"

class Coached(chess_game.Game):
    def __init__(self):
        super().__init__()
        self.net.name = "Net"
        if os.path.exists(MEMORY):               # revision positions from earlier runs
            d = np.load(MEMORY)
            self.net.memory.extend((x.astype(np.float32), float(y)) for x, y in zip(d["x"], d["y"]))

    def reset(self):
        super().reset()
        self.lessons, self.best_moves, self.cache = [], [], None

    def feed(self, move):
        board = self.board.copy()
        before, best = self.cache or analyse(board)
        net_turn = board.turn == self.net_white
        score = (1 - PIECE_HINT) * math.tanh(before / 400) + PIECE_HINT * material(board)
        self.lessons.append((encode(board), score))
        if PIECE_HINT:                           # "what if this piece were gone?" lesson
            pieces = [s for s, p in board.piece_map().items() if p.piece_type != chess.KING]
            if pieces:
                what_if = board.copy(stack=False)
                what_if.remove_piece_at(random.choice(pieces))
                self.lessons.append((encode(what_if), material(what_if)))
        if best:
            self.best_moves.append((encode(board), move_index(board, best)))
        board.push(move)
        self.cache = analyse(board)
        label = rate(self.board, move, best, before, -self.cache[0])
        super().feed(move)
        if net_turn:
            text, cap = self.log[-1]
            self.log[-1] = (f"{text}  [{label}]", cap)

    def finish(self, winner):
        r = 0 if winner is None else (1 if winner == self.net_white else -1)
        self.record[1 - r] += 1
        self.result = {1: "Net wins!", 0: "Draw", -1: "Classic AI wins!"}[r]
        net = self.net
        net.memory.extend(self.lessons)
        for _ in range(40):
            batch = random.sample(net.memory, min(128, len(net.memory)))
            net.train_step(np.stack([x for x, _ in batch]), np.array([y for _, y in batch], np.float32))
        net.teach_moves(self.best_moves)
        net.games += 1
        net.save()
        np.savez_compressed(MEMORY, x=np.stack([x for x, _ in net.memory]).astype(np.uint8),
                            y=np.array([y for _, y in net.memory], np.float32))

chess_game.Game = Coached
if __name__ == "__main__":
    try:
        chess_game.main()
    finally:
        engine.quit()
