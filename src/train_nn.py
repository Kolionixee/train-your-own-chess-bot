#!/usr/bin/env python3
"""A small custom network that evaluates chess positions.

pip install torch numpy chess zstandard

        python train_nn.py download --count 3000000    # positions from the Lichess database
        python train_nn.py train --epochs 10           # training (GPU if available)
        python train_nn.py play                        # a game against the network
"""
import argparse
import http.client
import json
import os
import time
import urllib.request
from collections import deque
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor

import chess
import numpy as np
import torch
from torch import nn

URL = "https://database.lichess.org/lichess_db_eval.jsonl.zst"
DATA = "positions.npz"
MODEL = "net.pt"
PAD = 768  # 12 piece types * 64 squares; 768 = empty slot


def encode(board):
    """Feature indices from the side to move's point of view (board mirrored for black)."""
    idx = []
    for square, piece in board.piece_map().items():
        if board.turn == chess.BLACK:
            square = chess.square_mirror(square)
        enemy = piece.color != board.turn
        idx.append((6 * enemy + piece.piece_type - 1) * 64 + square)
    return idx + [PAD] * (32 - len(idx))


class Net(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.EmbeddingBag(PAD + 1, 256, mode="sum", padding_idx=PAD)
        nn.init.normal_(self.input.weight, std=0.1)
        with torch.no_grad():
            self.input.weight[PAD].zero_()
        self.rest = nn.Sequential(nn.ReLU(), nn.Linear(256, 32), nn.ReLU(), nn.Linear(32, 1))

    def forward(self, x):
        return self.rest(self.input(x)).squeeze(1)  # output * 400 = centipawns


CHUNK = 1 << 21  # 2 MB per request


class ParallelDownload:
    """Downloads a file over several connections at once and returns the bytes in order (like a file)."""

    def __init__(self, url, connections):
        self.url, self.connections = url, connections
        self.received, self.waited = 0, 0.0
        self.data, self.pos, self.next = b"", 0, 0
        first = self.request(0, CHUNK - 1)
        self.single = None
        if first.status == 206:  # the server supports range requests
            self.size = int(first.headers["Content-Range"].split("/")[1])
            self.data = first.read()
            first.close()
            self.received, self.next = len(self.data), CHUNK
            self.pool = ThreadPoolExecutor(connections)
            self.queue = deque()
        else:
            print("The server does not support ranges - using one connection")
            self.single = first

    def request(self, start, end):
        headers = {"User-Agent": "train_nn.py", "Range": f"bytes={start}-{end}"}
        return urllib.request.urlopen(urllib.request.Request(self.url, headers=headers), timeout=60)

    def fetch(self, start):
        end = min(start + CHUNK, self.size) - 1
        for attempt in range(5):
            try:
                with self.request(start, end) as response:
                    data = response.read()
                if response.status == 206 and len(data) == end - start + 1:
                    return data
                error = f"bad server response ({response.status})"
            except (OSError, http.client.HTTPException) as exc:
                error = exc
            time.sleep(2 ** attempt)
        raise OSError(f"Failed to download a chunk: {error}")

    def read(self, size=-1):
        waiting = time.time()
        if self.single:
            data = self.single.read(size)
            self.received += len(data)
        else:
            if self.pos == len(self.data):
                # the queue is bounded, so downloading does not run ahead of processing
                while len(self.queue) < self.connections * 2 and self.next < self.size:
                    self.queue.append(self.pool.submit(self.fetch, self.next))
                    self.next += CHUNK
                if not self.queue:
                    return b""
                self.data, self.pos = self.queue.popleft().result(), 0
                self.received += len(self.data)
            end = len(self.data) if size < 0 else self.pos + size
            data = self.data[self.pos:end]
            self.pos += len(data)
        self.waited += time.time() - waiting
        return data

    def close(self):
        if self.single:
            self.single.close()
        else:
            self.pool.shutdown(wait=False, cancel_futures=True)


def read_blocks(raw):
    """Decompresses the database and yields blocks of whole lines (no decoding - it is faster)."""
    import zstandard
    with zstandard.ZstdDecompressor().stream_reader(raw, read_across_frames=True) as stream:
        rest = b""
        while True:
            data = stream.read(1 << 20)
            if not data:
                break
            block = rest + data
            cut = block.rfind(b"\n") + 1
            rest = block[cut:]
            if cut:
                yield block[:cut]
        if rest:
            yield rest


PIECES = {"p": 1, "n": 2, "b": 3, "r": 4, "q": 5, "k": 6}
VALUES = {1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 0}


def parse_fen(fen):
    """Same as encode(), but straight from the FEN text - much faster than chess.Board."""
    placement, turn = fen.split(" ", 2)[:2]
    black = turn == "b"
    idx, material = [], 0
    rank, file = 7, 0
    for char in placement:
        if char == "/":
            rank, file = rank - 1, 0
        elif char.isdigit():
            file += int(char)
        else:
            white = char.isupper()
            kind = PIECES[char.lower()]
            square = rank * 8 + file
            if black:
                square ^= 56  # flip the board vertically
            idx.append((6 * (white == black) + kind - 1) * 64 + square)
            material += VALUES[kind] if white else -VALUES[kind]
            file += 1
    return idx, black, material


def parse_chunk(block):
    """Processes a block of database lines (runs in a separate process)."""
    lines = block.splitlines()
    x = np.full((len(lines), 32), PAD, dtype=np.int16)
    cp = np.empty(len(lines), dtype=np.float32)
    black = np.empty(len(lines), dtype=bool)
    material = np.empty(len(lines), dtype=np.float32)
    n = 0
    for line in lines:
        row = json.loads(line)
        best = max(row["evals"], key=lambda e: e["depth"])["pvs"][0]
        score = best["cp"] if "cp" in best else (2000 if best["mate"] > 0 else -2000)
        idx, is_black, mat = parse_fen(row["fen"])
        if len(idx) > 32:
            continue
        x[n, :len(idx)] = idx
        cp[n] = max(-2000, min(2000, score))
        black[n] = is_black
        material[n] = mat
        n += 1
    return x[:n], cp[:n], black[:n], material[:n]


def parsed_chunks(raw, workers):
    """The main process downloads, the others parse. The queue is bounded (RAM)."""
    blocks = read_blocks(raw)
    with ProcessPoolExecutor(workers) as pool:
        queue = deque()
        try:
            while True:
                while len(queue) < workers * 2:
                    block = next(blocks, None)
                    if block is None:
                        break
                    queue.append(pool.submit(parse_chunk, block))
                if not queue:
                    return
                yield queue.popleft().result()
        finally:
            for job in queue:
                job.cancel()


def download(count, source, workers, connections):
    x = np.empty((count, 32), dtype=np.int16)
    cp = np.empty(count, dtype=np.float32)
    black = np.empty(count, dtype=bool)
    material = np.empty(count, dtype=np.float32)
    n, report, start = 0, 100_000, time.time()
    if source.startswith("http"):
        raw = ParallelDownload(source, connections)
        print(f"Connections: {connections}, workers: {workers}")
    else:
        raw = open(source, "rb")
        print(f"Processing with {workers} workers")
    for part in parsed_chunks(raw, workers):
        take = min(len(part[1]), count - n)
        for array, values in zip((x, cp, black, material), part):
            array[n:n + take] = values[:take]
        n += take
        if n >= report:
            seconds = time.time() - start
            info = f"{n}/{count}  ({seconds:.0f} s, {n / seconds:.0f} pos/s"
            if isinstance(raw, ParallelDownload):
                info += (f", {raw.received * 8 / 1e6 / seconds:.0f} Mb/s, "
                                  f"waiting for network {100 * raw.waited / seconds:.0f}%")
            print(info + ")", flush=True)
            report = n - n % 100_000 + 100_000
        if n == count:
            break
    raw.close()
    x, cp, black, material = x[:n], cp[:n], black[:n], material[:n]

    # Is the score in the database from white's point of view or the side to move's?
    # Check on black-to-move positions by comparing it with white's material.
    if np.sum(cp[black] * material[black]) > 0:
        cp[black] = -cp[black]  # it was from white's view -> convert to side to move
    np.savez(DATA, x=x, cp=cp)
    print(f"Saved {n} positions to {DATA} in {time.time() - start:.0f} s")


def q_pressed():
    """Was q pressed? (works in the Windows console, no Enter needed)"""
    try:
        import msvcrt
    except ImportError:
        return False  # outside Windows: Ctrl+C
    while msvcrt.kbhit():
        if msvcrt.getwch().lower() == "q":
            return True
    return False


def parse_plan(text):
    """"32:256,128:32000" = batch 256 up to epoch 32, then batch 32000 up to epoch 128."""
    plan, last = [], 0
    for part in text.split(","):
        try:
            end, batch = (int(v) for v in part.split(":"))
        except ValueError:
            raise SystemExit(f"Bad stage '{part}', expected EPOCH:BATCH, e.g. 32:256")
        if end <= last or batch < 1:
            raise SystemExit("Each stage must end later than the previous one, batch from 1")
        plan.append((end, batch))
        last = end
    return plan


def train(epochs, batch, plan=None, output=MODEL):
    if plan:
        epochs = plan[-1][0]
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", torch.cuda.get_device_name(0) if device == "cuda" else "CPU (no CUDA)")
    data = np.load(DATA)
    x = torch.from_numpy(data["x"])
    y = torch.sigmoid(torch.from_numpy(data["cp"]) / 400)  # win probability 0..1
    val = max(len(x) // 20, 1)  # 5% held out for validation
    x_val, y_val = x[:val], y[:val]
    x, y = x[val:], y[val:]
    val_batch = 8192

    net = Net().to(device)
    opt = torch.optim.Adam(net.parameters(), lr=1e-3)
    if epochs > 0:
        schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    else:  # endless: lower the learning rate when "val" stops decreasing
        schedule = torch.optim.lr_scheduler.ReduceLROnPlateau(opt, factor=0.5, patience=5,
                                                              min_lr=1e-5)
        print("Endless training. Press q to finish (or Ctrl+C).")
    best = float("inf")

    def loss_of(xb, yb):
        return ((torch.sigmoid(net(xb.to(device).long())) - yb.to(device)) ** 2).mean()

    epoch, stop = 0, False
    while not stop and (epochs <= 0 or epoch < epochs):
        epoch += 1
        if plan:  # batch size of the stage this epoch belongs to
            batch = next(size for end, size in plan if epoch <= end)
        size = min(batch, len(x))
        net.train()
        order = torch.randperm(len(x))
        total, steps, start = 0.0, 0, time.time()
        for i in range(0, len(x) - size + 1, size):
            if q_pressed():
                stop = True
                break
            ids = order[i:i + size]
            loss = loss_of(x[ids], y[ids])
            opt.zero_grad()
            loss.backward()
            opt.step()
            total += loss.item()
            steps += 1
        if not steps:
            break
        net.eval()
        with torch.no_grad():
            parts = [loss_of(x_val[i:i + val_batch], y_val[i:i + val_batch]).item()
                     * len(y_val[i:i + val_batch]) for i in range(0, val, val_batch)]
        v = sum(parts) / val
        if epochs > 0:
            schedule.step()
        else:
            schedule.step(v)
        note = ""
        if v < best:
            best, note = v, "  <- saved"
            torch.save(net.state_dict(), output)
        print(f"epoch {epoch}: train {total / steps:.5f}, val {v:.5f}, "
              f"batch {size}, {time.time() - start:.0f} s{note}")
    print(f"Done. The best network (val {best:.5f}) is in {output}")
    return best


def parse_networks(text):
    """"small:32:256,big:40:8192" = name:epochs:batch for each network."""
    networks = []
    for part in text.split(","):
        try:
            name, epochs, batch = part.split(":")
            epochs, batch = int(epochs), int(batch)
        except ValueError:
            raise SystemExit(f"Bad network '{part}', expected NAME:EPOCHS:BATCH")
        if not name or epochs < 1 or batch < 1:
            raise SystemExit(f"Bad network '{part}': epochs and batch from 1")
        networks.append((name, epochs, batch))
    return networks


def train_many(networks):
    """Trains separate networks one after another, each from scratch. q ends the current one and moves on."""
    results = []
    for number, (name, epochs, batch) in enumerate(networks, 1):
        print(f"\n=== Network {number}/{len(networks)}: {name} (epochs {epochs}, batch {batch}) ===")
        best = train(epochs, batch, output=f"{name}.pt")
        results.append((name, epochs, batch, best))
    print("\nSummary (lower val = better):")
    for name, epochs, batch, best in sorted(results, key=lambda r: r[3]):
        print(f"  {name + '.pt':<20} epochs {epochs:<4} batch {batch:<6} val {best:.5f}")


MATE = 100_000
ORDER = {None: 0, 1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 10}  # values for move ordering


class Engine:
    """Alpha-beta with the network as evaluation. Runs on CPU (numpy - much faster than torch)."""

    def __init__(self, path=MODEL):
        state = torch.load(path, map_location="cpu", weights_only=True)
        w = {name: value.numpy() for name, value in state.items()}
        self.w0 = w["input.weight"]
        self.w1, self.b1 = w["rest.1.weight"], w["rest.1.bias"]
        self.w2, self.b2 = w["rest.3.weight"][0], float(w["rest.3.bias"][0])
        self.nodes = 0

    def evaluate(self, board):
        """Evaluation in centipawns for the side to move."""
        flip = 0 if board.turn else 56
        idx = []
        for enemy, color in enumerate((board.turn, not board.turn)):
            own = board.occupied_co[color]
            for kind, bb in enumerate((board.pawns, board.knights, board.bishops,
                                       board.rooks, board.queens, board.kings)):
                base = (6 * enemy + kind) * 64
                idx += [base + (sq ^ flip) for sq in chess.scan_forward(bb & own)]
        acc = np.maximum(self.w0[idx].sum(0), 0)
        hidden = np.maximum(self.w1 @ acc + self.b1, 0)
        return float(self.w2 @ hidden + self.b2) * 400

    def order(self, board, moves, first, ply):
        """First the remembered move, then good captures, then moves that caused cutoffs before."""
        killers = self.killers.get(ply, ())

        def key(move):
            if move == first:
                return 1_000_000
            if board.is_capture(move):
                victim = board.piece_type_at(move.to_square) or chess.PAWN
                return 100_000 + 100 * ORDER[victim] - ORDER[board.piece_type_at(move.from_square)]
            if move.promotion:
                return 90_000 + move.promotion
            if move in killers:
                return 80_000
            return self.history.get((move.from_square, move.to_square), 0)

        return sorted(moves, key=key, reverse=True)

    def quiesce(self, board, alpha, beta, ply):
        """Resolves captures. In check it tries ALL evasions and "doing nothing" is not allowed."""
        self.nodes += 1
        in_check = board.is_check()
        moves = list(board.legal_moves)
        if not moves:
            return -MATE + ply if in_check else 0
        if ply >= 30:
            return self.evaluate(board)
        if in_check:
            best = -MATE + ply
        else:
            best = self.evaluate(board)
            if best >= beta:
                return best
            alpha = max(alpha, best)
            moves = [m for m in moves if board.is_capture(m) or m.promotion == chess.QUEEN]
        for move in self.order(board, moves, None, ply):
            board.push(move)
            score = -self.quiesce(board, -beta, -alpha, ply + 1)
            board.pop()
            if score > best:
                best = score
                if score >= beta:
                    break
                alpha = max(alpha, score)
        return best

    def search(self, board, depth, alpha, beta, ply):
        if ply and (board.halfmove_clock >= 100 or board.is_insufficient_material()
                    or board.is_repetition(2)):
            if not board.is_checkmate():
                return 0
        in_check = board.is_check()
        if in_check and ply < 2 * self.max_depth:
            depth += 1  # check: search one ply deeper
        if depth <= 0:
            return self.quiesce(board, alpha, beta, ply)
        self.nodes += 1

        # position cache (transposition table)
        key = board._transposition_key()
        entry = self.table.get(key)
        first = None
        if entry:
            stored_depth, score, flag, first = entry
            if score > MATE - 1000:  # mates are stored relative to this position
                score -= ply
            elif score < -MATE + 1000:
                score += ply
            if ply and stored_depth >= depth and (
                    flag == 0 or (flag > 0 and score >= beta) or (flag < 0 and score <= alpha)):
                return score

        moves = list(board.legal_moves)
        if not moves:
            return -MATE + ply if in_check else 0
        original_alpha, best, best_move = alpha, -float("inf"), None
        for move in self.order(board, moves, first, ply):
            quiet = not board.is_capture(move)
            board.push(move)
            score = -self.search(board, depth - 1, -beta, -alpha, ply + 1)
            board.pop()
            if score > best:
                best, best_move = score, move
                alpha = max(alpha, score)
                if score >= beta:
                    if quiet:
                        self.killers[ply] = (move,) + self.killers.get(ply, ())[:1]
                        pair = (move.from_square, move.to_square)
                        self.history[pair] = min(self.history.get(pair, 0) + depth * depth, 70_000)
                    break

        flag = 1 if best >= beta else -1 if best <= original_alpha else 0
        stored = best
        if stored > MATE - 1000:
            stored += ply
        elif stored < -MATE + 1000:
            stored -= ply
        self.table[key] = (depth, stored, flag, best_move)
        if ply == 0:
            self.root_move = best_move
        return best

    def best_move(self, board, depth):
        board = board.copy()
        self.table, self.killers, self.history = {}, {}, {}
        self.root_move = None
        for d in range(1, depth + 1):  # iterative deepening: improves move ordering
            self.max_depth = d
            self.search(board, d, -float("inf"), float("inf"), 0)
        return self.root_move


def play(depth):
    engine, board = Engine(), chess.Board()
    print("You play white. Moves like e4, Nf3, e2e4. q = quit.")
    while not board.is_game_over(claim_draw=True):
        print("\n" + str(board))
        text = input("Your move: ").strip()
        if text == "q":
            return
        try:
            try:
                board.push_san(text)
            except ValueError:
                board.push_uci(text)
        except ValueError:
            print("Illegal move.")
            continue
        if board.is_game_over(claim_draw=True):
            break
        move = engine.best_move(board, depth)
        print("Network plays:", board.san(move))
        board.push(move)
    print(board, "\nResult:", board.result(claim_draw=True))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("download")
    d.add_argument("--count", type=int, default=3_000_000)
    d.add_argument("--source", default=URL, help="URL or a downloaded .zst file")
    d.add_argument("--workers", type=int, default=max((os.cpu_count() or 2) - 1, 1))
    d.add_argument("--connections", type=int, default=8, help="parallel connections")
    t = sub.add_parser("train")
    t.add_argument("--epochs", type=int, default=10, help="0 = endless, q finishes")
    t.add_argument("--batch", type=int, default=4096)
    t.add_argument("--plan", help="stages EPOCH:BATCH, e.g. 32:256,128:32000 (instead of --epochs and --batch)")
    t.add_argument("--nets", help="several separate networks: NAME:EPOCHS:BATCH,NAME:EPOCHS:BATCH")
    g = sub.add_parser("play")
    g.add_argument("--depth", type=int, default=3)
    a = p.parse_args()
    if a.cmd == "download":
        download(a.count, a.source, a.workers, a.connections)
    elif a.cmd == "train":
        try:
            if a.nets:
                train_many(parse_networks(a.nets))
            else:
                train(a.epochs, a.batch, parse_plan(a.plan) if a.plan else None)
        except KeyboardInterrupt:
            print("\nInterrupted. The best network was saved earlier.")
    else:
        play(a.depth)
