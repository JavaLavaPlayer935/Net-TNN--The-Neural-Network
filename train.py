"""Fast training without graphics: python train.py 2000   (Ctrl+C is safe)"""
import sys
import chess
from agents import ClassicAI, NeuralAI

def play(white, black, max_plies=200):
    b = chess.Board()
    while not b.is_game_over(claim_draw=True) and len(b.move_stack) < max_plies:
        b.push((white if b.turn else black).choose(b))
    o = b.outcome(claim_draw=True)
    return b, 0 if not o or o.winner is None else (1 if o.winner else -1)

def test(net, games=20):
    """Score against a random mover, with exploration off."""
    class Serious:
        choose = staticmethod(lambda b: net.choose(b, explore=0))
    total = 0
    for i in range(games):
        if i % 2: total += (1 - play(ClassicAI(0), Serious)[1]) / 2
        else:     total += (1 + play(Serious, ClassicAI(0))[1]) / 2
    return 100 * total / games

if __name__ == "__main__":
    net = NeuralAI()
    net.depth = 1                        # 1 = much faster practice games
    for i in range(1, int(sys.argv[1] if len(sys.argv) > 1 else 1000) + 1):
        net.learn(*play(net, net))        # self-play: it teaches itself
        if i % 50 == 0:
            net.save()
            print(f"games {net.games}: score vs random mover {test(net):.0f}%", flush=True)
    net.save()
