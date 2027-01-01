"""Many games without graphics.  python evaluate.py PATH_TO_STOCKFISH [random_share] [games]"""
import random, sys
import chess, chess.engine
from agents import NeuralAI
from train import play

path = sys.argv[1]
share = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0
games = int(sys.argv[3]) if len(sys.argv) > 3 else 50
net = NeuralAI()
engine = chess.engine.SimpleEngine.popen_uci(path)
engine.configure({"Skill Level": 0})

class Net:
    choose = staticmethod(lambda b: net.choose(b, explore=0))
class Fish:
    @staticmethod
    def choose(b):
        if random.random() < share:
            return random.choice(list(b.legal_moves))
        return engine.play(b, chess.engine.Limit(depth=1)).move

record = [0, 0, 0]                               # win, draw, loss
try:
    for i in range(games):
        r = -play(Fish, Net)[1] if i % 2 else play(Net, Fish)[1]
        record[1 - r] += 1
    print(f"{games} games, {share:.0%} random: Net wins/draws/losses = {record}")
finally:
    engine.quit()
