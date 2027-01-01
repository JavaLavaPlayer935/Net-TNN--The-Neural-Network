"""Train brain.npz on real games.  python learn_pgn.py games.pgn [max_games] [games_to_skip]
Accepts .pgn or .pgn.zst (the latter needs: pip install zstandard)."""
import io, os, random, shutil, sys
import chess.pgn
import numpy as np
from agents import NeuralAI, encode

RESULTS = {"1-0": 1, "0-1": -1, "1/2-1/2": 0}

def open_pgn(path):
    if path.endswith(".zst"):
        import zstandard
        raw = zstandard.ZstdDecompressor().stream_reader(open(path, "rb"))
        return io.TextIOWrapper(raw, encoding="utf-8", errors="replace")
    return open(path, encoding="utf-8", errors="replace")

def train(net):
    for _ in range(len(net.memory) // 64):
        batch = random.sample(net.memory, min(128, len(net.memory)))
        net.train_step(np.stack([x for x, _ in batch]), np.array([y for _, y in batch], np.float32))
    net.save()

def main():
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    limit = int(sys.argv[2]) if len(sys.argv) > 2 else 5000
    if os.path.exists("brain.npz") and not os.path.exists("brain_backup.npz"):
        shutil.copy("brain.npz", "brain_backup.npz")
        print("Old brain saved as brain_backup.npz")
    net, done, fresh = NeuralAI(), 0, 0
    skip = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    with open_pgn(sys.argv[1]) as f:
        for i in range(skip):                    # resume where you stopped
            if not chess.pgn.skip_game(f):
                break
        while done < limit:
            game = chess.pgn.read_game(f)
            if game is None:
                break
            result = RESULTS.get(game.headers.get("Result"))
            if result is None or game.headers.get("Variant", "Standard") != "Standard" or game.errors:
                continue
            board, history = game.board(), []
            for move in game.mainline_moves():
                board.push(move)
                history.append((encode(board), board.turn))
            if len(history) < 10:                # skip abandoned games
                continue
            for i, (x, turn) in enumerate(history):
                z = result if turn else -result
                net.memory.append((x, z * 0.98 ** (len(history) - 1 - i)))
            done, fresh, net.games = done + 1, fresh + len(history), net.games + 1
            if fresh >= 10000:
                train(net); fresh = 0
                print(f"{done} games learned (next skip: about {skip + done})", flush=True)
    if fresh:
        train(net)
    print(f"Finished: {done} games. brain.npz updated.")

if __name__ == "__main__":
    main()
