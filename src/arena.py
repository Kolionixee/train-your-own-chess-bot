#!/usr/bin/env python3
"""Arena: every network plays every other one (C++ engine).

python arena.py                              # all .pt files in the folder
python arena.py net1.pt net2.pt --games 50
"""
import argparse
import itertools
import math
import os
import random
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import chess
import chess.engine
import chess.pgn

HERE = Path(__file__).resolve().parent
ENGINE = HERE / ("engine.exe" if sys.platform == "win32" else "engine")
OPENINGS = ["e4 e5", "e4 c5", "e4 e6", "e4 c6", "d4 d5", "d4 Nf6", "c4 e5", "Nf3 d5",
            "e4 d5", "d4 f5", "e4 e5 Nf3 Nc6", "d4 d5 c4 e6", "e4 c5 Nf3 d6", "d4 Nf6 c4 g6"]


def opening(number):
    """Same starting position for both colors; once the list runs out, random moves are added."""
    board = chess.Board()
    for san in OPENINGS[number % len(OPENINGS)].split():
        board.push_san(san)
    if number >= len(OPENINGS):
        rng = random.Random(number)
        for _ in range(2):
            board.push(rng.choice(list(board.legal_moves)))
    return board


def play_game(white, black, number, seconds):
    """A single game. white and black are paths to .bin files."""
    board = opening(number)
    engines = {}
    try:
        for color, net in ((chess.WHITE, white), (chess.BLACK, black)):
            engines[color] = chess.engine.SimpleEngine.popen_uci(str(ENGINE))
            engines[color].configure({"EvalFile": str(net)})
        while not board.is_game_over(claim_draw=True) and board.ply() < 300:
            board.push(engines[board.turn].play(board, chess.engine.Limit(time=seconds)).move)
    finally:
        for engine in engines.values():
            engine.quit()
    result = board.result(claim_draw=True)
    if result == "*":
        result = "1/2-1/2"
    game = chess.pgn.Game.from_board(board)
    game.headers.update({"Event": "Arena", "White": white.stem, "Black": black.stem,
                         "Result": result})
    return white.stem, black.stem, result, str(game)


def export(source):
    target = source.with_suffix(".bin")
    if not target.exists() or target.stat().st_mtime < source.stat().st_mtime:
        subprocess.run([sys.executable, str(HERE / "export.py"), str(source)],
                       cwd=HERE, check=True)
    return target


def main():
    p = argparse.ArgumentParser()
    p.add_argument("nets", nargs="*", help=".pt files (default: all in the folder)")
    p.add_argument("--games", type=int, default=20, help="games per pair of networks")
    p.add_argument("--time", type=float, default=0.1, help="seconds per move")
    p.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) // 2, 1))
    args = p.parse_args()

    if not ENGINE.exists():
        raise SystemExit(f"{ENGINE.name} not found - compile the engine first.")
    sources = [Path(s).resolve() for s in args.nets] or sorted(HERE.glob("*.pt"))
    names = [s.stem for s in sources]
    if len(sources) < 2 or len(set(names)) != len(names):
        raise SystemExit("At least 2 networks with different names are required.")
    nets = [export(s) for s in sources]

    games = []
    for a, b in itertools.combinations(nets, 2):
        for i in range(args.games):
            white, black = (a, b) if i % 2 == 0 else (b, a)
            games.append((white, black, i // 2, args.time))
    print(f"Arena: {len(nets)} networks, {len(games)} games, {args.workers} in parallel")

    points = {n: 0.0 for n in names}
    played = {n: 0 for n in names}
    pairs = {(x, y): 0.0 for x in names for y in names}
    start = time.time()
    with ProcessPoolExecutor(args.workers) as pool, \
            open(HERE / "arena.pgn", "w", encoding="utf-8") as pgn:
        jobs = [pool.submit(play_game, *g) for g in games]
        for done, job in enumerate(as_completed(jobs), 1):
            white, black, result, game = job.result()
            score = {"1-0": 1.0, "0-1": 0.0}.get(result, 0.5)
            for name, other, value in ((white, black, score), (black, white, 1 - score)):
                points[name] += value
                played[name] += 1
                pairs[name, other] += value
            pgn.write(game + "\n\n")
            pgn.flush()
            print(f"{done:4}/{len(games)}  {white} - {black}: {result}", flush=True)

    ranking = sorted(names, key=lambda n: points[n] / played[n], reverse=True)
    print(f"\nRANKING ({time.time() - start:.0f} s)")
    for place, name in enumerate(ranking, 1):
        share = points[name] / played[name]
        elo = ""
        if 0 < share < 1:  # difference relative to the average opponent in the arena
            elo = f"  {-400 * math.log10(1 / share - 1):+.0f} elo"
        print(f"{place:2}. {name:<20} {points[name]:6.1f}/{played[name]:<4} {100 * share:3.0f}%{elo}")

    print("\nHead to head (points of the network on the left):")
    for name in ranking:
        for other in ranking:
            if ranking.index(name) < ranking.index(other):
                print(f"  {name} - {other}: {pairs[name, other]:g} : {pairs[other, name]:g}")
    print("Games saved to arena.pgn")


if __name__ == "__main__":
    main()
