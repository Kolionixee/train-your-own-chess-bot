#!/usr/bin/env python3
"""Match: your own network (net.pt) vs a weakened Stockfish. train_nn.py must be in the same folder.

python match.py --engine C:\\path\\stockfish.exe --elo 1320 --games 20
python match.py ... --cpp engine.exe      # network in the C++ engine
"""
import argparse
import math
import os
import shutil
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import chess
import chess.engine
import chess.pgn

from train_nn import Engine

# short openings so that games differ; each is played once as white and once as black
OPENINGS = ["e4 e5", "e4 c5", "e4 e6", "e4 c6", "d4 d5", "d4 Nf6", "c4 e5", "Nf3 d5",
            "e4 d5", "d4 f5", "e4 e5 Nf3 Nc6", "d4 d5 c4 e6", "e4 c5 Nf3 d6", "d4 Nf6 c4 g6"]


def play_game(number, args):
    """A single game in a separate process."""
    cpp = chess.engine.SimpleEngine.popen_uci(os.path.abspath(args.cpp)) if args.cpp else None
    if cpp:
        cpp.configure({"EvalFile": str(Path(args.net).with_suffix(".bin").resolve())})
    net = None if cpp else Engine(args.net)
    net_color = chess.WHITE if number % 2 == 0 else chess.BLACK
    board = chess.Board()
    for san in OPENINGS[(number // 2) % len(OPENINGS)].split():
        board.push_san(san)

    stockfish = chess.engine.SimpleEngine.popen_uci(args.engine)
    try:
        stockfish.configure({"UCI_LimitStrength": True, "UCI_Elo": args.elo, "Threads": 1})
        while not board.is_game_over(claim_draw=True) and board.ply() < 300:
            if board.turn == net_color:
                if cpp:  # same time per move as Stockfish
                    move = cpp.play(board, chess.engine.Limit(time=args.time)).move
                else:
                    move = net.best_move(board, args.depth)
            else:
                move = stockfish.play(board, chess.engine.Limit(time=args.time)).move
            board.push(move)
    finally:
        stockfish.quit()
        if cpp:
            cpp.quit()

    result = board.result(claim_draw=True)
    if result == "*":  # 300-ply limit
        result = "1/2-1/2"
    game = chess.pgn.Game.from_board(board)
    name = f"Stockfish {args.elo}"
    game.headers.update({"Event": "Match", "Round": str(number + 1), "Result": result,
                                              "White": args.name if net_color else name,
                                              "Black": name if net_color else args.name})
    if result == "1/2-1/2":
        points = 0.5
    else:
        points = float((result == "1-0") == net_color)
    return number, net_color, points, board.ply(), str(game)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--engine", default=shutil.which("stockfish") or "stockfish")
    p.add_argument("--elo", type=int, default=1320, help="1320-3190")
    p.add_argument("--games", type=int, default=20)
    p.add_argument("--depth", type=int, default=3, help="network search depth")
    p.add_argument("--time", type=float, default=0.1, help="seconds per move for Stockfish (and the C++ engine)")
    p.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) // 2, 1))
    p.add_argument("--cpp", help="use the C++ engine instead of the Python network, e.g. engine.exe")
    p.add_argument("--net", default="net.pt", help="network file (.pt)")
    args = p.parse_args()
    args.name = Path(args.net).stem
    pgn_name = f"match_{args.name}.pgn"

    # check before starting, so an error shows up once and is readable
    if args.cpp:
        check = chess.engine.SimpleEngine.popen_uci(os.path.abspath(args.cpp))
        check.configure({"EvalFile": str(Path(args.net).with_suffix(".bin").resolve())})
        check.play(chess.Board(), chess.engine.Limit(depth=1))
        check.quit()
    else:
        Engine(args.net)
    test = chess.engine.SimpleEngine.popen_uci(args.engine)
    option = test.options["UCI_Elo"]
    test.quit()
    if not option.min <= args.elo <= option.max:
        raise SystemExit(f"--elo must be in the range {option.min}-{option.max}")

    print(f"Net {args.name} vs Stockfish {args.elo}: {args.games} games, {args.workers} in parallel")
    wins = draws = losses = 0
    start = time.time()
    with ProcessPoolExecutor(args.workers) as pool, open(pgn_name, "w", encoding="utf-8") as pgn:
        jobs = [pool.submit(play_game, i, args) for i in range(args.games)]
        for job in as_completed(jobs):
            number, color, points, plies, game = job.result()
            wins += points == 1
            draws += points == 0.5
            losses += points == 0
            pgn.write(game + "\n\n")
            pgn.flush()
            outcome = {1: "network WINS", 0.5: "draw", 0: "network loses"}[points]
            print(f"game {number + 1:3} ({'white' if color else 'black'}): {outcome}, "
                        f"{(plies + 1) // 2} moves  |  +{wins} ={draws} -{losses}")

    score = (wins + draws / 2) / args.games
    print(f"\nNetwork score: {wins + draws / 2}/{args.games}  "
          f"(+{wins} ={draws} -{losses}), {time.time() - start:.0f} s")
    if 0 < score < 1:
        elo = args.elo - 400 * math.log10(1 / score - 1)
        print(f"Estimated network strength: about {elo:.0f} on the Stockfish scale (high variance!)")
    else:
        print("Only wins or only losses - strength cannot be estimated.")
    print(f"Games saved to {pgn_name}")


if __name__ == "__main__":
    main()
