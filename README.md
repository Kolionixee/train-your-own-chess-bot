[README.md](https://github.com/user-attachments/files/36867059/README.md)
# Chess AI

A small neural network that learns to evaluate chess positions from the Lichess evaluation database, a UCI engine in C++ that uses it, and a few tools around them.

## Quick start

```bash
pip install -r requirements.txt
python panel.py
```

For NVIDIA GPU training, install the CUDA build of PyTorch:

```bash
pip install torch --index-url https://download.pytorch.org/whl/cu126
python -c "import torch; print(torch.cuda.is_available())"
```

Matches need [Stockfish](https://stockfishchess.org/download/), and the C++ engine needs g++.

## Files

| File | Purpose |
|---|---|
| `panel.py` | Control panel for all the steps |
| `train_nn.py` | Data download, training, console game |
| `export.py` | Converts `net.pt` to `net.bin` |
| `engine.cpp` | UCI engine using `net.bin` |
| `play_gui.py` | Play against the network |
| `match.py` | Match series vs Stockfish |
| `arena.py` | Every network vs every other (C++ engine) |
| `chess_gui.py` | Screen board analysis with Stockfish |
| `chess_gui_net.py` | Screen board analysis with your engine |
| `recognition.py` | Piece recognition for the two analysis tools |

## Training

```bash
python train_nn.py download --count 10000000
python train_nn.py train --epochs 30 --batch 8192
python train_nn.py train --nets net1:32:256,net2:40:8192
python train_nn.py play --depth 2
```

- `--workers`: parsing processes (default: CPU threads - 1).
- `--connections`: parallel downloads (default 8; too many may cause HTTP 429).
- `--source`: use a downloaded `.zst` file instead of the URL.
- `--epochs 0`: train until you press `q` (Windows) or Ctrl+C.
- A lower `val` value is better. If you run out of RAM, lower `--count`.
- Training from the console overwrites existing networks with the same name. The panel backs them up to `backups/` first.

## C++ engine

```bash
g++ -O3 -march=native -ffast-math -static -std=c++17 engine.cpp -o engine.exe
python export.py
```

On Linux, name the output `engine` instead of `engine.exe`. `net.bin` must be next to the engine. Re-export after each training run. The engine speaks UCI, so it also works in chess GUIs such as Arena or Cute Chess.

## Testing strength

```bash
python match.py --engine path/to/stockfish --elo 1500 --games 100
python match.py --engine path/to/stockfish --cpp engine.exe --elo 1800 --games 50
python arena.py net1.pt net2.pt --games 50
```

Options for `match.py`: `--elo` (from 1320), `--depth` (Python network, default 3), `--time` (seconds per move, default 0.1), `--workers`, `--net`.

## Screen analysis

1. Set up the board in the starting position.
2. Choose the screen, click **Calibrate** and drag from corner to corner of the board.
3. Choose the side to move, then click **Analyze** or press `B`.

Recalibrate whenever the board's size, position or style changes.

Use this for analysis only. Getting hints while playing against people is cheating and will get you banned.

## You can also use panel.py for gui
Just open panel.py and gui will apper.

## ONE FAQ

  1. Is this made with AI?
    -Indeed, yes, claude made it.
