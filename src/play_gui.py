#!/usr/bin/env python3
"""Play chess against your own network (net.pt).

pip install torch numpy chess
python play_gui.py
"""
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox

import chess
import numpy as np
import torch

MODEL = Path(__file__).resolve().parent / "net.pt"
CELL = 68
BG, FG = "#3c3f41", "#eeeeee"


MATE = 100_000
ORDER = {None: 0, 1: 1, 2: 3, 3: 3, 4: 5, 5: 9, 6: 10}


class Engine:
    """Alpha-beta with the network as evaluation. Runs on CPU (numpy - much faster than torch)."""

    def __init__(self, path):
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


class App:
    def __init__(self, root, engine):
        self.root, self.engine = root, engine
        root.title("Chess vs your own network")
        root.configure(bg=BG)
        root.resizable(False, False)
        self.color = tk.StringVar(value="w")
        self.depth = tk.StringVar(value="3")
        self.human = chess.WHITE
        self.game = 0  # changes after undo/new game, to discard a stale result

        bar = tk.Frame(root, bg=BG)
        bar.pack(fill="x", padx=10, pady=8)
        for text, command in (("New game", self.new_game), ("Undo", self.undo)):
            self.button(bar, text, command).pack(side="left", padx=(0, 6))
        for text, value in (("white", "w"), ("black", "b")):
            tk.Radiobutton(bar, text=text, value=value, variable=self.color, command=self.new_game,
                           bg=BG, fg=FG, selectcolor=BG, activebackground=BG,
                           activeforeground=FG).pack(side="left")
        tk.Label(bar, text="Depth:", bg=BG, fg=FG).pack(side="left", padx=(12, 4))
        tk.Spinbox(bar, from_=1, to=5, width=3, textvariable=self.depth).pack(side="left")

        self.canvas = tk.Canvas(root, width=8 * CELL, height=8 * CELL, highlightthickness=0, bg=BG)
        self.canvas.pack(padx=10)
        self.canvas.bind("<Button-1>", self.click)
        self.status = tk.Label(root, bg=BG, fg=FG, font=("Segoe UI", 12))
        self.status.pack(pady=8)
        self.new_game()

    def button(self, parent, text, command):
        return tk.Button(parent, text=text, command=command, bg="#55595c", fg=FG, relief="flat",
                         activebackground="#6a6e71", activeforeground=FG, padx=10)

    def reset_state(self):
        self.game += 1
        self.selected = None
        self.thinking = False

    def new_game(self):
        self.reset_state()
        self.board = chess.Board()
        self.human = self.color.get() == "w"
        self.next_turn()

    def undo(self):
        if not self.board.move_stack:
            return
        self.reset_state()
        self.board.pop()
        # undo until it is the player's turn again
        if self.board.turn != self.human and self.board.move_stack:
            self.board.pop()
        self.next_turn()

    def next_turn(self):
        self.draw()
        if self.board.is_game_over(claim_draw=True):
            result = self.board.result(claim_draw=True)
            if result == "1/2-1/2":
                text = "Draw"
            else:
                text = "You won!" if (result == "1-0") == self.human else "The network won"
            self.status.config(text=f"Game over: {text} ({result})")
        elif self.board.turn == self.human:
            self.status.config(text="Check! Your move." if self.board.is_check() else "Your move.")
        else:
            self.think()

    def think(self):
        try:
            depth = min(max(int(self.depth.get()), 1), 5)
        except ValueError:
            depth = 3
        self.thinking = True
        self.status.config(text="The network is thinking...")
        game, board, result = self.game, self.board.copy(), {}

        def work():
            try:
                result["move"] = self.engine.best_move(board, depth)
            except Exception as exc:
                result["error"] = str(exc)

        thread = threading.Thread(target=work, daemon=True)
        thread.start()

        def check():
            if game != self.game:
                return
            if thread.is_alive():
                return self.root.after(50, check)
            self.thinking = False
            if "error" in result:
                return self.status.config(text="Error: " + result["error"])
            self.board.push(result["move"])
            self.next_turn()

        check()

    def square_at(self, x, y):
        col, row = x // CELL, y // CELL
        if not (0 <= col < 8 and 0 <= row < 8):
            return None
        return chess.square(col, 7 - row) if self.human else chess.square(7 - col, row)

    def click(self, event):
        square = self.square_at(event.x, event.y)
        if square is None or self.thinking or self.board.turn != self.human \
                or self.board.is_game_over(claim_draw=True):
            return
        moves = [m for m in self.board.legal_moves
                 if m.from_square == self.selected and m.to_square == square]
        if moves:
            move = moves[0]
            if move.promotion:
                move.promotion = self.ask_promotion()
            self.board.push(move)
            self.selected = None
            return self.next_turn()
        piece = self.board.piece_at(square)
        self.selected = square if piece and piece.color == self.human else None
        self.draw()

    def ask_promotion(self):
        win = tk.Toplevel(self.root, bg=BG)
        win.title("Promotion")
        choice = tk.IntVar(value=chess.QUEEN)
        for name, kind in (("Queen", chess.QUEEN), ("Rook", chess.ROOK),
                           ("Bishop", chess.BISHOP), ("Knight", chess.KNIGHT)):
            self.button(win, name, lambda k=kind: (choice.set(k), win.destroy())).pack(
                side="left", padx=4, pady=10)
        win.transient(self.root)
        win.grab_set()
        self.root.wait_window(win)
        return choice.get()

    def draw(self):
        self.canvas.delete("all")
        last = self.board.peek() if self.board.move_stack else None
        targets = {m.to_square for m in self.board.legal_moves if m.from_square == self.selected}
        for square in chess.SQUARES:
            f, r = chess.square_file(square), chess.square_rank(square)
            col, row = (f, 7 - r) if self.human else (7 - f, r)
            x, y = col * CELL, row * CELL
            fill = "#c8c8c8" if (f + r) % 2 else "#8a8a8a"
            if last and square in (last.from_square, last.to_square):
                fill = "#b9b36a"
            if square == self.selected:
                fill = "#6fa86f"
            self.canvas.create_rectangle(x, y, x + CELL, y + CELL, fill=fill, width=0)
            piece = self.board.piece_at(square)
            if piece:
                self.canvas.create_text(x + CELL // 2, y + CELL // 2,
                                        text=chess.UNICODE_PIECE_SYMBOLS[piece.symbol().lower()],
                                        font=("Segoe UI Symbol", 38),
                                        fill="white" if piece.color else "black")
            if square in targets:
                self.canvas.create_oval(x + 26, y + 26, x + CELL - 26, y + CELL - 26,
                                        fill="#2e7d32", width=0)


def main():
    root = tk.Tk()
    path = Path(sys.argv[1]).resolve() if len(sys.argv) > 1 else MODEL
    if not path.exists():
        path = filedialog.askopenfilename(title="Select a network file", filetypes=[("Network", "*.pt")])
        if not path:
            return
    try:
        engine = Engine(path)
    except Exception as exc:
        messagebox.showerror("Cannot load the network", str(exc))
        return
    App(root, engine)
    root.title(f"Chess - net {Path(path).stem}")
    root.mainloop()


if __name__ == "__main__":
    main()
