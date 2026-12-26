#!/usr/bin/env python3
"""Control panel for the chess project. Run: python panel.py"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

HERE = Path(__file__).resolve().parent
CONFIG = HERE / "panel.json"
WINDOWS = sys.platform == "win32"
EXE = "engine.exe" if WINDOWS else "engine"
PYTHON = sys.executable.replace("pythonw.exe", "python.exe")
# theme
BG, CARD, FIELD = "#14161c", "#1e212b", "#2a2e3b"
FG, MUTED = "#eceef4", "#8b90a3"
GREEN, BLUE, ORANGE, PURPLE, RED = "#4ade80", "#60a5fa", "#fbbf24", "#c084fc", "#f87171"
FONT = "Segoe UI" if WINDOWS else "DejaVu Sans"
MONO = "Consolas" if WINDOWS else "DejaVu Sans Mono"

DEFAULTS = {"stockfish": "", "count": "10000000",
                        "elo": "1800", "games": "50", "cpp": True, "pair_games": "20",
                        "connections": "16", "workers": str(max((os.cpu_count() or 2) - 1, 1))}


class Panel:
    def __init__(self, root):
        self.root = root
        root.title("Chess - panel")
        root.configure(bg=BG)
        root.resizable(False, False)

        try:
            saved = json.loads(CONFIG.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        values = {**DEFAULTS, **saved}
        if not values["stockfish"]:
            values["stockfish"] = shutil.which("stockfish") or ""
        self.cpp = tk.BooleanVar(value=values.pop("cpp"))
        networks = values.pop("nets", None) or [["net1", "32", "256"], ["net2", "40", "8192"]]
        self.v = {name: tk.StringVar(value=str(value)) for name, value in values.items()}

        self.style()
        self.header()
        body = tk.Frame(root, bg=BG)
        body.pack(fill="both", padx=14)
        left, right = tk.Frame(body, bg=BG), tk.Frame(body, bg=BG)
        left.pack(side="left", fill="both", padx=(0, 7))
        right.pack(side="left", fill="both", padx=(7, 0))

        # left column: training
        row = self.section(left, "1", "Network training", GREEN)
        self.field(row, "Positions", "count", 11)
        self.button(row, "⬇  Download data", self.download)
        row = self.line(row.master)
        self.field(row, "Connections", "connections", 4)
        self.field(row, "Workers", "workers", 4)
        tk.Frame(row.master, bg=FIELD, height=1).pack(fill="x", pady=8)
        row = self.line(row.master)
        self.count = tk.StringVar(value=str(len(networks)))
        self.label(row, "Networks").pack(side="left")
        ttk.Spinbox(row, from_=1, to=8, width=3, textvariable=self.count, state="readonly",
                    command=self.show_networks).pack(side="left", padx=(6, 10))
        self.net_box = tk.Frame(row.master, bg=CARD)
        self.net_box.pack(fill="x", pady=(2, 8))
        self.networks = [[tk.StringVar(value=v) for v in net] for net in networks]
        self.show_networks()
        self.button(self.line(row.master), "▶  Train one by one", self.train, GREEN, wide=True)

        row = self.section(left, "★", "Arena: every net vs every net", PURPLE)
        self.field(row, "Games per pair", "pair_games", 5)
        self.button(row, "⚔  Start arena", self.arena, PURPLE)

        # right column: the selected network and what to do with it
        row = self.section(right, "●", "Active network (steps 2, 3 and 4)", ORANGE)
        self.net = tk.StringVar(value=values.get("net", "net.pt"))
        self.v.pop("net", None)
        self.net_list = ttk.Combobox(row, textvariable=self.net, state="readonly")
        self.net_list.configure(postcommand=self.list_networks)
        self.net_list.pack(side="left", fill="x", expand=True)
        self.list_networks()

        row = self.section(right, "2", "C++ engine", BLUE)
        self.button(row, "Export network", self.export)
        self.button(row, "Compile (g++)", self.compile)

        row = self.section(right, "3", "Match vs Stockfish", RED)
        self.button(row, "Choose Stockfish", self.pick_stockfish)
        tk.Label(row.master, textvariable=self.v["stockfish"], bg=CARD, fg=MUTED, wraplength=340,
                 justify="left", font=(FONT, 8)).pack(anchor="w")
        row = self.line(row.master)
        self.field(row, "ELO", "elo", 6)
        self.field(row, "Games", "games", 5)
        ttk.Checkbutton(row, text="C++ engine", variable=self.cpp).pack(side="left")
        self.button(self.line(row.master), "♞  Play match", self.match, RED, wide=True)

        row = self.section(right, "4", "Usage", BLUE)
        self.button(row, "♟  Play against the network", self.play, BLUE, wide=True)
        row = self.line(row.master)
        self.button(row, "Analysis: my network", self.analyze)
        self.button(row, "Analysis: Stockfish", lambda: self.run_script("chess_gui.py"))

        # bottom bar
        footer = tk.Frame(root, bg=CARD, padx=14, pady=8)
        footer.pack(fill="x", side="bottom", pady=(10, 0))
        self.files = tk.Frame(footer, bg=CARD)
        self.files.pack(side="left")
        self.status = tk.Label(footer, bg=CARD, fg=GREEN, wraplength=360, justify="right",
                               font=(FONT, 9))
        self.status.pack(side="right")
        root.protocol("WM_DELETE_WINDOW", self.close)
        self.refresh()

    # --- appearance ---
    def style(self):
        st = ttk.Style(self.root)
        st.theme_use("clam")
        for name in ("TEntry", "TSpinbox", "TCombobox"):
            st.configure(name, fieldbackground=FIELD, background=FIELD, foreground=FG,
                         insertcolor=FG, arrowcolor=FG, bordercolor=FIELD,
                         lightcolor=FIELD, darkcolor=FIELD, padding=4)
            st.map(name, fieldbackground=[("readonly", FIELD)], foreground=[("readonly", FG)],
                   selectbackground=[("readonly", FIELD)], selectforeground=[("readonly", FG)],
                   bordercolor=[("focus", BLUE)])
        st.configure("TCheckbutton", background=CARD, foreground=FG, font=(FONT, 10),
                     indicatorbackground=FIELD, indicatorforeground=GREEN)
        st.map("TCheckbutton", background=[("active", CARD)])
        for option, value in (("background", FIELD), ("foreground", FG),
                              ("selectBackground", BLUE), ("selectForeground", BG)):
            self.root.option_add(f"*TCombobox*Listbox.{option}", value)

    def header(self):
        top = tk.Frame(self.root, bg=BG, padx=16, pady=10)
        top.pack(fill="x")
        tk.Label(top, text="♛", bg=BG, fg=ORANGE, font=(FONT, 28)).pack(side="left", padx=(0, 10))
        titles = tk.Frame(top, bg=BG)
        titles.pack(side="left")
        tk.Label(titles, text="Chess AI", bg=BG, fg=FG, font=(FONT, 18, "bold")).pack(anchor="w")
        tk.Label(titles, text="train  •  test  •  play", bg=BG, fg=MUTED,
                 font=(FONT, 9)).pack(anchor="w")

    # --- widgets ---
    def section(self, parent, mark, title, color):
        outer = tk.Frame(parent, bg=color)  # colored strip above the card
        outer.pack(fill="x", pady=5)
        box = tk.Frame(outer, bg=CARD, padx=12, pady=8)
        box.pack(fill="x", pady=(3, 0))
        head = self.line(box)
        tk.Label(head, text=mark, bg=CARD, fg=color, font=(FONT, 12, "bold")).pack(side="left")
        tk.Label(head, text=title, bg=CARD, fg=FG,
                 font=(FONT, 11, "bold")).pack(side="left", padx=8)
        return self.line(box)

    def line(self, parent):
        row = tk.Frame(parent, bg=parent["bg"])
        row.pack(fill="x", pady=3)
        return row

    def label(self, parent, text):
        return tk.Label(parent, text=text, bg=CARD, fg=MUTED, font=(FONT, 9))

    def field(self, row, text, name, width):
        self.label(row, text).pack(side="left")
        ttk.Entry(row, textvariable=self.v[name], width=width).pack(side="left", padx=(6, 12))

    def button(self, row, text, command, color=None, wide=False):
        """color = primary button; no color = regular. Highlights on hover."""
        normal, hover = (color, "#ffffff") if color else (FIELD, "#3a4053")
        b = tk.Button(row, text=text, command=command, bg=normal, fg=BG if color else FG,
                      activebackground=hover, activeforeground=BG if color else FG,
                      relief="flat", bd=0, highlightthickness=0, cursor="hand2",
                      font=(FONT, 10, "bold" if color else "normal"), padx=12, pady=5)
        b.bind("<Enter>", lambda e: b.config(bg=hover))
        b.bind("<Leave>", lambda e: b.config(bg=normal))
        b.pack(side="left", padx=(0, 6), fill="x", expand=wide)

    def show_networks(self):
        """Draws as many rows as there are networks selected; typed values are kept."""
        count = int(self.count.get())
        while len(self.networks) < count:
            _, epochs, batch = self.networks[-1]
            values = (f"net{len(self.networks) + 1}", epochs.get(), batch.get())
            self.networks.append([tk.StringVar(value=v) for v in values])
        for child in self.net_box.winfo_children():
            child.destroy()
        for number, (name, epochs, batch) in enumerate(self.networks[:count], 1):
            row = self.line(self.net_box)
            for text, var, width in ((f"{number}.  name", name, 12), ("epochs", epochs, 6),
                                     ("batch", batch, 8)):
                self.label(row, text).pack(side="left")
                ttk.Entry(row, textvariable=var, width=width).pack(side="left", padx=(4, 8))

    def current_networks(self):
        return [[var.get().strip() for var in net] for net in self.networks[:int(self.count.get())]]

    def list_networks(self):
        self.net_list["values"] = sorted(p.name for p in HERE.glob("*.pt"))

    def chosen(self):
        """Name of the selected network file, or None (with a message)."""
        name = self.net.get()
        return name if name and self.have(name) else None

    def export_chosen(self):
        """Creates a .bin from the selected network if it is missing or older than the .pt."""
        name = self.chosen()
        if not name or not self.have("export.py"):
            return None
        source = HERE / name
        target = source.with_suffix(".bin")
        if not target.exists() or target.stat().st_mtime < source.stat().st_mtime:
            self.status.config(text=f"Exporting {name}...")
            self.root.update()
            done = subprocess.run([PYTHON, "export.py", name], cwd=HERE, capture_output=True,
                                  text=True, errors="replace")
            if done.returncode:
                messagebox.showerror("Export error", done.stderr[-800:])
                return None
            self.status.config(text=f"Done: {target.name}")
        return target.name

    # --- helpers ---
    def refresh(self):
        """Bottom bar: green dot = file exists, red = missing."""
        for child in self.files.winfo_children():
            child.destroy()
        for name in ("positions.npz", self.net.get(), EXE):
            path = HERE / name
            ok = path.exists()
            when = (time.strftime("%d.%m %H:%M", time.localtime(path.stat().st_mtime))
                            if ok else "missing")
            item = tk.Frame(self.files, bg=CARD)
            item.pack(side="left", padx=(0, 16))
            tk.Label(item, text="●", bg=CARD, fg=GREEN if ok else RED).pack(side="left")
            tk.Label(item, text=f"{name}  {when}", bg=CARD, fg=FG,
                     font=(MONO, 9)).pack(side="left")
        self.root.after(2000, self.refresh)

    def save(self):
        data = {name: var.get() for name, var in self.v.items()}
        data["cpp"] = self.cpp.get()
        data["nets"] = self.current_networks()
        data["net"] = self.net.get()
        CONFIG.write_text(json.dumps(data, indent=2), encoding="utf-8")

    def close(self):
        self.save()
        self.root.destroy()

    def number(self, name, minimum):
        text = self.v[name].get().replace(" ", "")
        if not text.isdigit() or int(text) < minimum:
            messagebox.showerror("Invalid value", f"Field '{name}' must be a number, at least {minimum}.")
            return None
        return text

    def have(self, *names):
        missing = [n for n in names if not (HERE / n).exists()]
        if missing:
            messagebox.showerror("Missing files", "Not found in the folder:\n" + "\n".join(missing))
        return not missing

    def launch(self, command, what):
        """Each task gets its own console window, which stays open after it finishes."""
        self.save()
        if WINDOWS:
            line = f'cmd /k "{subprocess.list2cmdline(command)}"'
            subprocess.Popen(line, cwd=HERE, creationflags=subprocess.CREATE_NEW_CONSOLE)
        else:
            subprocess.Popen(command, cwd=HERE)
        self.status.config(text=f"Started: {what}")

    def run_script(self, script, *args, needs=()):
        if self.have(script, *needs):
            self.launch([PYTHON, script, *args], script)

    # --- actions ---
    def download(self):
        count = self.number("count", 1000)
        connections = self.number("connections", 1)
        processes = self.number("workers", 1)
        if count is None or connections is None or processes is None:
            return
        if (HERE / "positions.npz").exists() and not messagebox.askyesno(
                        "Overwrite?", "positions.npz already exists. Download again?"):
            return
        self.run_script("train_nn.py", "download", "--count", count,
                                        "--connections", connections, "--workers", processes)

    def train(self):
        networks = self.current_networks()
        names = [name.lower() for name, _, _ in networks]
        for number, (name, epochs, batch) in enumerate(networks, 1):
            if not re.fullmatch(r"[A-Za-z0-9_-]+", name) or names.count(name.lower()) > 1:
                return messagebox.showerror(
                    "Invalid name", f"Network {number}: use letters, digits, _ or -, with no duplicates.")
            if not (epochs.isdigit() and batch.isdigit() and int(epochs) > 0 and int(batch) > 0):
                return messagebox.showerror("Invalid value", f"Network {number}: epochs and batch from 1.")
        if not self.have("train_nn.py", "positions.npz"):
            return
        old = [HERE / f"{name}.pt" for name, _, _ in networks]
        old = [path for path in old if path.exists()]
        if old:  # training overwrites networks with these names, so back them up first
            (HERE / "backups").mkdir(exist_ok=True)
            for path in old:
                stamp = time.strftime("%Y%m%d_%H%M%S")
                shutil.copy2(path, HERE / "backups" / f"{path.stem}_{stamp}.pt")
        self.run_script("train_nn.py", "train", "--nets",
                        ",".join(":".join(net) for net in networks))

    def arena(self):
        games = self.number("pair_games", 2)
        if games is None:
            return
        if len(list(HERE.glob("*.pt"))) < 2:
            return messagebox.showerror("Not enough networks", "The arena needs at least 2 .pt files.")
        self.run_script("arena.py", "--games", games, needs=[EXE, "export.py"])

    def export(self):
        name = self.chosen()
        if name:
            self.run_script("export.py", name)

    def play(self):
        name = self.chosen()
        if name:
            self.run_script("play_gui.py", name)

    def analyze(self):
        binary = self.export_chosen()
        if binary:
            self.run_script("chess_gui_net.py", binary, needs=[EXE])

    def compile(self):
        if not self.have("engine.cpp"):
            return
        compiler = shutil.which("g++")
        if not compiler:
            return messagebox.showerror("g++ not found", "g++ was not found. Check: g++ --version")
        self.launch([compiler, "-O3", "-march=native", "-ffast-math", "-static", "-std=c++17",
                                  "engine.cpp", "-o", EXE], "compilation (no messages = success)")

    def pick_stockfish(self):
        path = filedialog.askopenfilename(title="Select the Stockfish file")
        if path:
            self.v["stockfish"].set(str(Path(path)))
            self.save()

    def match(self):
        elo, games = self.number("elo", 1320), self.number("games", 1)
        if elo is None or games is None:
            return
        stockfish = self.v["stockfish"].get()
        if not Path(stockfish).is_file():
            return messagebox.showerror("No Stockfish", "Select the Stockfish file first.")
        args = ["--engine", stockfish, "--elo", elo, "--games", games]
        needs = ["train_nn.py"]
        name = self.chosen()
        if not name:
            return
        args += ["--net", name]
        if self.cpp.get():
            if not self.export_chosen():
                return
            args += ["--cpp", EXE]
            needs += [EXE]
        self.run_script("match.py", *args, needs=needs)


if __name__ == "__main__":
    root = tk.Tk()
    Panel(root)
    root.mainloop()
