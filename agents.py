"""Two players with the same interface: choose(board) -> move"""
import os, random
from collections import deque
import chess
import numpy as np

VALUES = {1: 100, 2: 320, 3: 330, 4: 500, 5: 900, 6: 0}

# ---------------- The strong AI: alpha-beta search with chess knowledge ----------------
def square_bonus(piece, sq, endgame):
    f, r = chess.square_file(sq), chess.square_rank(sq)
    if piece.color == chess.BLACK:
        r = 7 - r
    center = 6 - (abs(2 * f - 7) + abs(2 * r - 7)) // 2
    t = piece.piece_type
    if t == chess.PAWN:   return r * 8 + (center * 4 if 2 <= f <= 5 else 0)
    if t == chess.KNIGHT: return center * 10 - 20
    if t == chess.BISHOP: return center * 6 - 10
    if t == chess.ROOK:   return 20 if r == 6 else 0
    if t == chess.QUEEN:  return center * 2
    return center * 10 if endgame else -r * 20 - center * 5   # king

class ClassicAI:
    name = "Classic AI"

    def __init__(self, depth=3):
        self.depth = depth

    def evaluate(self, b):
        pieces = b.piece_map()
        endgame = len(pieces) <= 12
        s = 0
        for sq, p in pieces.items():
            v = VALUES[p.piece_type] + square_bonus(p, sq, endgame)
            s += v if p.color == b.turn else -v
        return s

    def ordered(self, b, moves):
        def key(m):
            victim = b.piece_type_at(m.to_square)
            cap = 10 * VALUES[victim] - VALUES[b.piece_type_at(m.from_square)] if victim else 0
            return cap + (900 if m.promotion else 0)
        return sorted(moves, key=key, reverse=True)

    def quiet(self, b, alpha, beta):          # finish capture chains before judging
        score = self.evaluate(b)
        if score >= beta: return beta
        alpha = max(alpha, score)
        for m in self.ordered(b, b.generate_legal_captures()):
            b.push(m); score = -self.quiet(b, -beta, -alpha); b.pop()
            if score >= beta: return beta
            alpha = max(alpha, score)
        return alpha

    def search(self, b, depth, alpha, beta, ply):
        if b.is_checkmate(): return -100000 + ply
        if b.is_stalemate() or b.is_insufficient_material() or b.is_repetition(3) or b.halfmove_clock >= 100:
            return 0
        if depth == 0: return self.quiet(b, alpha, beta)
        for m in self.ordered(b, b.legal_moves):
            b.push(m); score = -self.search(b, depth - 1, -beta, -alpha, ply + 1); b.pop()
            if score >= beta: return beta
            alpha = max(alpha, score)
        return alpha

    def choose(self, board):
        b = board.copy()
        if self.depth == 0:                    # level 0 = random moves
            return random.choice(list(b.legal_moves))
        best, alpha = None, -10**9
        moves = list(b.legal_moves); random.shuffle(moves)
        for m in self.ordered(b, moves):
            b.push(m); score = -self.search(b, self.depth - 1, -10**9, -alpha, 1); b.pop()
            if score > alpha: best, alpha = m, score
        return best

# ---------------- The neural network: knows ONLY the rules ----------------
def encode(b):
    """64 squares x 12 piece types, always seen from the side to move."""
    x = np.zeros(768, dtype=np.float32)
    for sq, p in b.piece_map().items():
        s = sq if b.turn else chess.square_mirror(sq)
        x[(p.piece_type - 1 + (0 if p.color == b.turn else 6)) * 64 + s] = 1
    return x

def move_index(b, m):
    """A move as (which piece, to which square), seen from the side to move."""
    to = m.to_square if b.turn else chess.square_mirror(m.to_square)
    return (b.piece_type_at(m.from_square) - 1) * 64 + to

class NeuralAI:
    name = "Neural Net"

    def __init__(self, path="brain.npz", lr=0.001):
        self.path, self.lr, self.games, self.t = path, lr, 0, 0
        self.depth = 2                           # moves it looks ahead
        self.shared_locked = False               # True once other games use the brain
        sizes = [768, 256, 64, 1]
        self.p = []
        for i, o in zip(sizes, sizes[1:]):
            self.p += [(np.random.randn(i, o) / np.sqrt(i)).astype(np.float32), np.zeros(o, np.float32)]
        if os.path.exists(path):
            d = np.load(path)
            self.p = [d[f"p{i}"] for i in range(6)]
            self.games = int(d["games"])
            self.shared_locked = any(k.startswith("game_") for k in d.files)
        # move instinct: which moves are worth it. Starts blank and is saved in the same file.
        self.policy = np.zeros((self.p[1].size, 384), np.float32)
        if os.path.exists(path) and "policy" in d.files:
            self.policy = d["policy"]
        self.reset_policy_optimizer()
        self.m = [np.zeros_like(a) for a in self.p]
        self.v = [np.zeros_like(a) for a in self.p]
        self.memory = deque(maxlen=30000)

    def forward(self, x):
        W1, b1, W2, b2, W3, b3 = self.p
        h1 = np.maximum(x @ W1 + b1, 0)
        h2 = np.maximum(h1 @ W2 + b2, 0)
        return h1, h2, np.tanh(h2 @ W3 + b3)[:, 0]

    def value(self, board):
        """How good the network thinks this is for the side to move (-1..1)."""
        return float(self.forward(encode(board)[None])[2][0])

    def reset_policy_optimizer(self):
        self.pm, self.pv, self.pt = np.zeros_like(self.policy), np.zeros_like(self.policy), 0
        self.move_memory = deque(maxlen=20000)

    def priors(self, b, moves):
        h1 = np.maximum(encode(b) @ self.p[0] + self.p[1], 0)
        z = (h1 @ self.policy)[[move_index(b, m) for m in moves]]
        z = np.exp(z - z.max())
        return z / z.sum()

    def teach_moves(self, examples, steps=20):
        """examples: (position, move_index) pairs worth imitating. Value layers are untouched."""
        self.move_memory.extend(examples)
        if not self.move_memory: return
        for _ in range(steps):
            batch = random.sample(self.move_memory, min(128, len(self.move_memory)))
            h1 = np.maximum(np.stack([x for x, _ in batch]) @ self.p[0] + self.p[1], 0)
            z = h1 @ self.policy
            prob = np.exp(z - z.max(1, keepdims=True))
            prob /= prob.sum(1, keepdims=True)
            prob[np.arange(len(batch)), [t for _, t in batch]] -= 1
            g = h1.T @ prob / len(batch)
            self.pt += 1
            self.pm = 0.9 * self.pm + 0.1 * g
            self.pv = 0.999 * self.pv + 0.001 * g * g
            self.policy -= self.lr * (self.pm / (1 - 0.9 ** self.pt)) / (np.sqrt(self.pv / (1 - 0.999 ** self.pt)) + 1e-8)

    def follow_captures(self, b, stand, depth=3):
        """Value for the side to move, after playing out the captures it likes."""
        if depth == 0: return stand
        captures = list(b.generate_legal_captures())
        if not captures: return stand
        states = []
        for m in captures:
            b.push(m); states.append(encode(b)); b.pop()
        for m, v in zip(captures, self.forward(np.stack(states))[2]):
            if -v <= stand - 0.3: continue      # clearly bad capture, don't bother
            b.push(m)
            score = -self.follow_captures(b, float(v), depth - 1)
            if b.is_checkmate(): score = 1.0
            b.pop()
            stand = max(stand, score)
        return stand

    def choose(self, board, explore=0.1):
        """Instinct: try each move, then every reply, and expect the worst reply."""
        b = board.copy()
        moves = list(b.legal_moves)
        if random.random() < explore:
            for m in moves:                      # still never miss a mate in one
                b.push(m); mate = b.is_checkmate(); b.pop()
                if mate: return m
            return random.choice(moves)
        prior = self.priors(b, moves)
        best, best_score = moves[0], -9.0
        for i in np.argsort(-prior):              # most promising moves first
            m, bonus = moves[i], 0.05 * float(prior[i]) + random.random() * 0.002
            b.push(m)
            if b.is_checkmate(): return m
            if b.is_stalemate() or b.is_insufficient_material() or b.is_repetition(3):
                worst = 0.0
            elif self.depth < 2:
                worst = -self.value(b)
            else:
                worst = self.worst_reply(b, best_score - bonus)
            b.pop()
            if worst + bonus > best_score: best, best_score = m, worst + bonus
        return best

    def worst_reply(self, b, good_enough):
        """How bad it can get after the opponent answers. Stops early once it can't matter."""
        replies, states, worst = [], [], 2.0
        for r in list(b.legal_moves):
            b.push(r)
            if b.is_checkmate(): b.pop(); return -1.0
            if b.is_stalemate() or b.is_insufficient_material(): worst = min(worst, 0.0)
            else: replies.append(r); states.append(encode(b))
            b.pop()
        if not states: return worst
        stands = self.forward(np.stack(states))[2]
        for k in np.argsort(stands):              # most dangerous replies first
            if stands[k] >= worst or worst <= good_enough: break
            b.push(replies[k])
            worst = min(worst, self.follow_captures(b, float(stands[k])))
            b.pop()
        return worst

    def grow(self, extra1, extra2):
        """Add neurons. Their outgoing links start at zero, so nothing is forgotten."""
        W1, b1, W2, b2, W3, b3 = self.p
        n1, n2 = W2.shape
        new_w1 = (np.random.randn(768, extra1) / np.sqrt(768)).astype(np.float32)
        new_w2 = (np.random.randn(n1 + extra1, extra2) / np.sqrt(n1 + extra1)).astype(np.float32)
        W2 = np.vstack([W2, np.zeros((extra1, n2), np.float32)])
        self.p = [np.hstack([W1, new_w1]), np.append(b1, np.zeros(extra1, np.float32)),
                  np.hstack([W2, new_w2]), np.append(b2, np.zeros(extra2, np.float32)),
                  np.vstack([W3, np.zeros((extra2, 1), np.float32)]), b3]
        self.m = [np.zeros_like(a) for a in self.p]
        self.v = [np.zeros_like(a) for a in self.p]
        self.policy = np.vstack([self.policy, np.zeros((extra1, 384), np.float32)])
        self.reset_policy_optimizer()
        if os.path.exists(self.path):            # widen the other games' layers too
            data = dict(np.load(self.path))
            for k in list(data):
                if k.endswith("_W1"):
                    data[k] = np.hstack([data[k], np.random.randn(len(data[k]), extra1).astype(np.float32) * 0.05])
                elif k.endswith("_b1"):
                    data[k] = np.append(data[k], np.zeros(extra1, np.float32))
                elif k.endswith("_W3"):
                    data[k] = np.vstack([data[k], np.zeros((extra2, 1), np.float32)])
            np.savez(self.path, **data)

    def train_step(self, x, y):
        W1, b1, W2, b2, W3, b3 = self.p
        h1, h2, out = self.forward(x)
        d3 = ((out - y) * (1 - out ** 2))[:, None] / len(y)
        d2 = (d3 @ W3.T) * (h2 > 0)
        d1 = (d2 @ W2.T) * (h1 > 0)
        grads = [x.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ d3, d3.sum(0)]
        self.t += 1
        for i, g in enumerate(grads):                  # Adam
            if self.shared_locked and i in (2, 3):     # other games rely on this layer
                continue
            self.m[i] = 0.9 * self.m[i] + 0.1 * g
            self.v[i] = 0.999 * self.v[i] + 0.001 * g * g
            mh = self.m[i] / (1 - 0.9 ** self.t)
            vh = self.v[i] / (1 - 0.999 ** self.t)
            self.p[i] -= self.lr * mh / (np.sqrt(vh) + 1e-8)

    def learn(self, board, white_result):
        """After a game, replay it. white_result: +1 win, 0 draw, -1 loss."""
        b = board.root()
        history, good = [], []
        for m in board.move_stack:
            history.append((encode(b), b.turn))
            if white_result and b.turn == (white_result > 0):     # imitate the winner
                good.append((history[-1][0], move_index(b, m)))
            b.push(m)
        history.append((encode(b), b.turn))
        n = len(history)
        for i, (x, turn) in enumerate(history):
            z = white_result if turn else -white_result
            self.memory.append((x, z * 0.98 ** (n - 1 - i)))   # late positions matter more
        for _ in range(40):
            batch = random.sample(self.memory, min(128, len(self.memory)))
            self.train_step(np.stack([s for s, _ in batch]), np.array([t for _, t in batch], np.float32))
        self.teach_moves(good)
        self.games += 1

    def save(self):
        data = dict(np.load(self.path)) if os.path.exists(self.path) else {}
        data.update(games=self.games, policy=self.policy, **{f"p{i}": a for i, a in enumerate(self.p)})
        np.savez(self.path, **data)
