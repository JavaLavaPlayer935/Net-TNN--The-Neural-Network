"""Stockfish-coached training on CPU, no graphics.  python kaggle_coach.py [hours]
Same lessons as coach.py, with one game running on every CPU core."""
import os
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[v] = "1"                  # must be set before numpy is imported

import glob, math, random, shutil, signal, sys, time
import multiprocessing as mp
import chess, chess.engine
import numpy as np

# agents.py may sit next to this script or in an attached dataset
for p in glob.glob("/kaggle/input/**/agents.py", recursive=True):
    sys.path.append(os.path.dirname(p))
from agents import ClassicAI, NeuralAI, encode, move_index, VALUES

WORK = "/kaggle/working" if os.path.isdir("/kaggle/working") else "."
BRAIN = os.path.join(WORK, "brain.npz")
MEMORY = os.path.join(WORK, "coach_memory.npz")
PIECE_HINT = 0.4         # keep the same as coach.py
DEPTH = 8                # Stockfish depth, same as coach.py
SF = shutil.which("stockfish") or "/usr/games/stockfish"

def material(board):
    total = sum((1 if p.color == board.turn else -1) * VALUES[p.piece_type]
                for p in board.piece_map().values())
    return math.tanh(total / 400)

# ---------------- workers: play one game and collect the lessons ----------------
def start_worker():
    global engine, player, opponent
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    engine = chess.engine.SimpleEngine.popen_uci(SF)
    player, opponent = NeuralAI(path=""), ClassicAI(depth=2)

def analyse(board):
    """Centipawns for the side to move, and Stockfish's preferred move."""
    if board.is_checkmate(): return -10000, None
    if board.is_game_over(): return 0, None
    info = engine.analyse(board, chess.engine.Limit(depth=DEPTH))
    return info["score"].pov(board.turn).score(mate_score=10000), info.get("pv", [None])[0]

def play_game(weights, policy, net_white):
    player.p, player.policy = weights, policy
    board, lessons, best_moves, losses = chess.Board(), [], [], []
    before, best = analyse(board)
    while not board.is_game_over(claim_draw=True) and len(board.move_stack) < 200:
        net_turn = board.turn == net_white
        score = (1 - PIECE_HINT) * math.tanh(before / 400) + PIECE_HINT * material(board)
        x = encode(board)
        lessons.append((x, score))
        if PIECE_HINT:                       # "what if this piece were gone?" lesson
            pieces = [s for s, p in board.piece_map().items() if p.piece_type != chess.KING]
            if pieces:
                what_if = board.copy(stack=False)
                what_if.remove_piece_at(random.choice(pieces))
                lessons.append((encode(what_if), material(what_if)))
        if best:
            best_moves.append((x, move_index(board, best)))
        board.push((player if net_turn else opponent).choose(board))
        after, next_best = analyse(board)
        if net_turn:                         # how much the move gave away
            clip = lambda s: max(-1000, min(1000, s))
            losses.append(max(0, clip(before) - clip(-after)))
        before, best = after, next_best
    o = board.outcome(claim_draw=True)
    result = 1 if not o or o.winner is None else (0 if o.winner == net_white else 2)
    return lessons, best_moves, result, losses

# ---------------- main process: learns from the finished games ----------------
def games_in(path):
    with np.load(path) as d:
        return int(d["games"])

def resume():
    """Continue from whichever brain has played the most games."""
    found = glob.glob("/kaggle/input/**/brain.npz", recursive=True)
    if os.path.exists(BRAIN):
        found.append(BRAIN)
    if not found:
        sys.exit("No brain.npz found. Attach your dataset under Input.")
    best = max(found, key=games_in)
    old = os.path.join(os.path.dirname(best), "coach_memory.npz")
    if best != BRAIN:
        shutil.copy(best, BRAIN)
        if os.path.exists(old):
            shutil.copy(old, MEMORY)
    print(f"Resuming from {best} ({games_in(BRAIN)} games)", flush=True)

def save(net):
    net.save()
    if net.memory:
        tmp = MEMORY + ".tmp.npz"
        np.savez_compressed(tmp, x=np.stack([x for x, _ in net.memory]).astype(np.uint8),
                            y=np.array([y for _, y in net.memory], np.float32))
        os.replace(tmp, MEMORY)

def learn(net, lessons, best_moves):
    net.memory.extend(lessons)
    for _ in range(40):
        batch = random.sample(net.memory, min(128, len(net.memory)))
        net.train_step(np.stack([x for x, _ in batch]), np.array([y for _, y in batch], np.float32))
    net.teach_moves(best_moves)
    net.games += 1

def main():
    hours = float(sys.argv[1]) if len(sys.argv) > 1 else 11
    if not os.path.exists(SF):
        sys.exit("Stockfish not found. Run: !apt-get install -y stockfish")
    resume()
    net = NeuralAI(path=BRAIN)
    if os.path.exists(MEMORY):
        with np.load(MEMORY) as d:
            net.memory.extend((x.astype(np.float32), float(y)) for x, y in zip(d["x"], d["y"]))

    cores = os.cpu_count() or 1
    print(f"{cores} CPU cores, running {hours} hours", flush=True)
    record, losses = [0, 0, 0], []
    start = last_save = last_game = time.time()
    with mp.Pool(cores, initializer=start_worker) as pool:
        def new_game(number):
            weights = [a.copy() for a in net.p]
            return pool.apply_async(play_game, (weights, net.policy.copy(), number % 2 == 0))

        next_number = net.games
        jobs = []
        for _ in range(cores + 2):           # spare games queued, so no core waits
            jobs.append(new_game(next_number)); next_number += 1
        try:
            while time.time() - start < hours * 3600:
                done = [j for j in jobs if j.ready()]
                if not done:
                    if time.time() - last_game > 900:
                        print("No game finished in 15 minutes, stopping.", flush=True)
                        break
                    time.sleep(0.002)
                    continue
                for job in done:
                    jobs.remove(job)
                    lessons, best_moves, result, game_losses = job.get()
                    learn(net, lessons, best_moves)
                    record[result] += 1
                    losses += game_losses
                    jobs.append(new_game(next_number)); next_number += 1
                    last_game = time.time()
                if time.time() - last_save > 600:
                    save(net); last_save = time.time()
                    print(f"saved at {net.games} games, W/D/L {record}, "
                          f"avg centipawns lost per move {np.mean(losses or [0]):.0f}", flush=True)
                    record, losses = [0, 0, 0], []
        except KeyboardInterrupt:
            print("Stopped by you, saving...", flush=True)
        finally:
            save(net)
    print(f"Finished at {net.games} games, W/D/L since last report {record}", flush=True)

if __name__ == "__main__":
    main()
