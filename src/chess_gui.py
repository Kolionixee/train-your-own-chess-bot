#!/usr/bin/env python3
"""GUI for position analysis.

pip install mss opencv-python numpy chess pynput
B key = analyze (works even when another window is active).
"""
import base64
import ctypes
import json
import os
import shutil
import sys
import threading
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

# Windows: without this, display scaling (125%, 150%) shifts the selection
if sys.platform == "win32":
    try:
        ctypes.windll.shcore.SetProcessDpiAwareness(2)
    except Exception:
        ctypes.windll.user32.SetProcessDPIAware()

import chess
import chess.engine
import cv2
import mss
import numpy as np
from pynput import keyboard

import recognition
from recognition import recognize


HERE = Path(__file__).resolve().parent
CALIB = HERE / "chess_calib.npz"
CONFIG = HERE / "chess_gui.json"
BG, FG = "#3c3f41", "#eeeeee"
CELL = 52


def screenshot(region=None):
    with mss.mss() as sct:
        img = np.array(sct.grab(region or sct.monitors[1]))
    return cv2.cvtColor(img, cv2.COLOR_BGRA2BGR)


def set_castling(board):
    """A guess: king and rook on their starting squares = castling is possible."""
    rights = ""
    for king, rook, flag in (("e1", "h1", "K"), ("e1", "a1", "Q"),
                             ("e8", "h8", "k"), ("e8", "a8", "q")):
        color = chess.WHITE if flag.isupper() else chess.BLACK
        if (board.piece_at(chess.parse_square(king)) == chess.Piece(chess.KING, color)
                and board.piece_at(chess.parse_square(rook)) == chess.Piece(chess.ROOK, color)):
            rights += flag
    board.set_castling_fen(rights or "-")


def monitors():
    with mss.mss() as sct:
        return [dict(m) for m in sct.monitors[1:]]  # [0] is all of them at once


class App:
    def __init__(self, root):
        self.root = root
        root.title("Chess analysis")
        root.configure(bg=BG)
        root.resizable(False, False)

        try:
            cfg = json.loads(CONFIG.read_text())
        except (OSError, ValueError):
            cfg = {}
        self.engine_path = tk.StringVar(value=cfg.get("engine") or shutil.which("stockfish") or "")
        self.turn = tk.StringVar(value="w")
        self.flipped = tk.BooleanVar(value=False)

        top = self.frame()
        self.label(top, "Screen:").pack(side="left")
        self.mon_box = ttk.Combobox(top, state="readonly", width=34)
        self.mon_box.pack(side="left", padx=6)
        self.button(top, "Calibrate", self.calibrate).pack(side="left")
        self.refresh_monitors()

        row = self.frame()
        self.button(row, "Choose Stockfish", self.pick_engine).pack(side="left")
        self.label(row, textvariable=self.engine_path, wraplength=300).pack(side="left", padx=6)

        row = self.frame()
        self.label(row, "To move:").pack(side="left")
        for text, value in (("white", "w"), ("black", "b")):
            tk.Radiobutton(row, text=text, value=value, variable=self.turn, bg=BG, fg=FG,
                           selectcolor=BG, activebackground=BG, activeforeground=FG).pack(side="left")
        tk.Checkbutton(row, text="black at bottom", variable=self.flipped, bg=BG, fg=FG,
                       selectcolor=BG, activebackground=BG, activeforeground=FG).pack(side="left", padx=8)

        cores = os.cpu_count() or 1
        self.threads = tk.StringVar(value=str(max(cores - 1, 1)))
        row = self.frame()
        self.label(row, "Threads:").pack(side="left", padx=(10, 0))
        tk.Spinbox(row, from_=1, to=cores, width=4, textvariable=self.threads).pack(side="left", padx=4)
        self.hotkey_on = tk.BooleanVar(value=True)
        tk.Checkbutton(row, text="B hotkey", variable=self.hotkey_on, bg=BG, fg=FG, selectcolor=BG,
                       activebackground=BG, activeforeground=FG).pack(side="left", padx=10)

        self.analyze_btn = self.button(root, "Analyze (B)", self.analyze)
        self.analyze_btn.pack(fill="x", padx=10, pady=(6, 2))
        self.button(root, "Stop", self.stop_button).pack(fill="x", padx=10, pady=(0, 6))
        self.job = None  # analysis in progress

        self.canvas = tk.Canvas(root, width=8 * CELL, height=8 * CELL, bg=BG, highlightthickness=0)
        self.canvas.pack(padx=10)
        self.status = self.label(root, "Set up the starting position and click Calibrate.",
                                 wraplength=8 * CELL, font=("Segoe UI", 12))
        self.status.pack(pady=10)
        if CALIB.exists():
            self.status.config(text="Ready to analyze.")
        self.draw(chess.Board(), False)

        # the listener runs in a separate thread, so it only sets a flag for tkinter
        self.hotkey = threading.Event()
        self.key_down = False
        keyboard.Listener(on_press=self.on_press, on_release=self.on_release, daemon=True).start()
        self.poll_hotkey()

    def on_press(self, key):
        if str(getattr(key, "char", "")).lower() == "b" and not self.key_down:
            self.key_down = True  # holding the key counts once
            self.hotkey.set()

    def on_release(self, key):
        if str(getattr(key, "char", "")).lower() == "b":
            self.key_down = False

    def poll_hotkey(self):
        if self.hotkey.is_set():
            self.hotkey.clear()
            # not while computing or calibrating
            if (self.hotkey_on.get() and str(self.analyze_btn["state"]) == "normal"
                    and self.root.state() != "withdrawn"):
                self.analyze()
        self.root.after(100, self.poll_hotkey)

    # --- widget helpers ---
    def frame(self):
        f = tk.Frame(self.root, bg=BG)
        f.pack(fill="x", padx=10, pady=4)
        return f

    def label(self, parent, text="", **kw):
        return tk.Label(parent, text=text, bg=BG, fg=FG, **kw)

    def button(self, parent, text, command):
        return tk.Button(parent, text=text, command=command, bg="#55595c", fg=FG,
                         activebackground="#6a6e71", activeforeground=FG, relief="flat", padx=10)

    def refresh_monitors(self):
        self.mons = monitors()
        current = max(self.mon_box.current(), 0)
        self.mon_box["values"] = [
            f"{i + 1}: {m['width']}x{m['height']} (x={m['left']}, y={m['top']})"
            for i, m in enumerate(self.mons)]
        self.mon_box.current(min(current, len(self.mons) - 1))

    def pick_engine(self):
        path = filedialog.askopenfilename(title="Select the Stockfish file")
        if path:
            self.engine_path.set(path)
            CONFIG.write_text(json.dumps({"engine": path}))

    # --- calibration ---
    def calibrate(self):
        self.stop()
        self.refresh_monitors()
        mon = self.mons[self.mon_box.current()]
        self.root.withdraw()  # hide the GUI so it does not cover the board
        self.root.after(700, lambda: self.select_area(mon))

    def select_area(self, mon):
        img = screenshot(mon)
        png = base64.b64encode(cv2.imencode(".png", img)[1].tobytes())
        win = tk.Toplevel(self.root)
        win.overrideredirect(True)
        win.geometry(f"{mon['width']}x{mon['height']}+{mon['left']}+{mon['top']}")
        win.attributes("-topmost", True)
        canvas = tk.Canvas(win, highlightthickness=0, cursor="crosshair")
        canvas.pack(fill="both", expand=True)
        photo = tk.PhotoImage(data=png)
        canvas.create_image(0, 0, image=photo, anchor="nw")
        canvas.image = photo
        canvas.create_text(mon["width"] // 2, 20, fill="red", font=("Segoe UI", 14, "bold"),
                           text="Drag from corner to corner of the board (Esc = cancel)")
        rect = canvas.create_rectangle(0, 0, 0, 0, outline="red", width=2)
        start = [0, 0]

        def close(message):
            win.destroy()
            self.root.deiconify()
            self.status.config(text=message)

        def press(e):
            start[:] = e.x, e.y

        def drag(e):
            canvas.coords(rect, *start, e.x, e.y)

        def release(e):
            x, y = min(start[0], e.x), min(start[1], e.y)
            w, h = abs(e.x - start[0]), abs(e.y - start[1])
            if w < 160 or h < 160:
                return
            try:
                self.save_calibration(img[y:y + h, x:x + w], [mon["left"] + x, mon["top"] + y, w, h])
            except ValueError as exc:
                return close(f"Calibration failed. {exc}")
            close("Calibration saved.")

        canvas.bind("<ButtonPress-1>", press)
        canvas.bind("<B1-Motion>", drag)
        canvas.bind("<ButtonRelease-1>", release)
        win.bind("<Escape>", lambda e: close("Cancelled."))
        win.focus_force()

    def save_calibration(self, board_img, region):
        symbols, templates = recognition.calibrate(board_img, self.flipped.get())
        np.savez(CALIB, region=region, symbols=symbols, templates=templates,
                     version=recognition.VERSION)

    # --- analysis ---
    def analyze(self):
        if not CALIB.exists():
            return messagebox.showinfo("Not calibrated", "Click Calibrate first.")
        if not self.engine_path.get():
            return messagebox.showinfo("No engine", "Select the Stockfish file.")
        try:
            threads = int(self.threads.get())
        except ValueError:
            return self.status.config(text="Threads must be a number.")
        threads = min(max(threads, 1), os.cpu_count() or 1)
        self.stop()  # pressing B again = new screenshot and a fresh analysis
        data = np.load(CALIB)
        if "version" not in data:
            return self.status.config(text="Old calibration. Click Calibrate again.")
        x, y, w, h = (int(v) for v in data["region"])
        flipped = self.flipped.get()
        img = screenshot({"left": x, "top": y, "width": w, "height": h})
        board = recognize(img, data["symbols"], data["templates"], flipped)
        board.turn = self.turn.get() == "w"
        set_castling(board)
        self.draw(board, flipped)
        if not board.is_valid():
            return self.status.config(text="Illegal position: bad recognition or wrong side to move.")
        if board.is_game_over():
            return self.status.config(text=f"Game over: {board.result()}")
        self.status.config(text="Thinking...")
        job = self.job = {"engine": None, "info": None, "done": False}
        path = self.engine_path.get()

        def work():
            try:
                with chess.engine.SimpleEngine.popen_uci(path) as engine:
                    job["engine"] = engine
                    if self.job is not job:
                        return
                    engine.configure({"Threads": threads, "Hash": 256})
                    with engine.analysis(board, None) as analysis:
                        for info in analysis:
                            if self.job is not job:
                                break
                            if ("pv" in info and "score" in info
                                    and not info.get("lowerbound") and not info.get("upperbound")):
                                job["info"] = dict(info)
            except Exception as exc:
                job["error"] = str(exc) or type(exc).__name__
            finally:
                job["done"] = True

        threading.Thread(target=work, daemon=True).start()
        shown = None

        def check():
            nonlocal shown
            if self.job is not job:  # stopped or replaced by a new one
                return
            done = job["done"]
            info = job["info"]
            if info is not shown:
                shown = info
                self.show(board, flipped, info)
            if not done:
                return self.root.after(100, check)
            if "error" in job:
                self.status.config(text=f"Engine error: {job['error']}")

        check()

    def show(self, board, flipped, info):
        score = info["score"].white()
        text = f"mate in {abs(score.mate())}" if score.is_mate() else f"{score.score() / 100:+.2f}"
        line = board.variation_san(info["pv"][:6]) if len(info["pv"]) > 1 else ""
        self.status.config(text=f"Best move: {board.san(info['pv'][0])}\n"
                                                        f"eval (white): {text}, depth {info.get('depth')}\n{line}")
        self.draw(board, flipped, info["pv"][0])

    def stop(self):
        job, self.job = self.job, None
        if job and job["engine"]:
            job["engine"].close()  # kills the engine process, so it takes effect immediately

    def stop_button(self):
        if self.job:
            self.stop()
            self.status.config(text=self.status.cget("text").replace("Thinking...", "") + "\n(stopped)")

    def draw(self, board, flipped, move=None):
        self.canvas.delete("all")

        def pos(square):
            f, r = chess.square_file(square), chess.square_rank(square)
            col, row = (7 - f, r) if flipped else (f, 7 - r)
            return col * CELL, row * CELL

        for square in chess.SQUARES:
            x, y = pos(square)
            light = (chess.square_file(square) + chess.square_rank(square)) % 2
            self.canvas.create_rectangle(x, y, x + CELL, y + CELL, width=0,
                                         fill="#c8c8c8" if light else "#8a8a8a")
            piece = board.piece_at(square)
            if piece:
                # filled glyphs for both sides, told apart by color
                glyph = chess.UNICODE_PIECE_SYMBOLS[piece.symbol().lower()]
                self.canvas.create_text(x + CELL // 2, y + CELL // 2, text=glyph,
                                        font=("Segoe UI Symbol", 30),
                                        fill="white" if piece.color else "black")
        if move:
            (x1, y1), (x2, y2) = pos(move.from_square), pos(move.to_square)
            half = CELL // 2
            self.canvas.create_line(x1 + half, y1 + half, x2 + half, y2 + half, fill="#3cb043",
                                    width=6, arrow="last", arrowshape=(16, 20, 8))


if __name__ == "__main__":
    root = tk.Tk()
    app = App(root)
    root.mainloop()
    app.stop()
