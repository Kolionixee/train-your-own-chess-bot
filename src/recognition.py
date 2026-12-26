#!/usr/bin/env python3
"""Piece recognition on a board screenshot. Used by chess_gui.py and chess_gui_net.py."""
import chess
import cv2
import numpy as np

SIZE = 64
MARGIN = 4   # crop the square edges (lines, a-h / 1-8 labels)
SHIFT = 3    # how many pixels a piece may be offset from its template
VERSION = 2  # format of the chess_calib.npz file


def features(square):
    """(piece on a gray background, is the square occupied). Square color and highlight do not matter."""
    sq = cv2.resize(square, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    sq = sq[MARGIN:-MARGIN, MARGIN:-MARGIN]
    side = sq.shape[0]
    border = np.concatenate([sq[0], sq[-1], sq[:, 0], sq[:, -1]])
    bg = np.median(border, axis=0)
    diff = np.abs(sq.astype(np.float32) - bg).max(axis=2)
    gray = cv2.cvtColor(sq, cv2.COLOR_BGR2GRAY)
    # piece = color different from the background OR a clear outline (e.g. white piece on a light square)
    mask = ((diff > 25) | (cv2.Canny(gray, 30, 90) > 0)).astype(np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    # legal-move dots and labels are low or small - pieces are not
    pieces = [c for c in contours
              if cv2.contourArea(c) > 0.07 * mask.size and cv2.boundingRect(c)[3] > 0.45 * side]
    filled = np.zeros_like(mask)
    cv2.drawContours(filled, pieces, -1, 1, thickness=-1)
    return np.where(filled == 1, gray, 128).astype(np.float32), bool(pieces)


def squares(board_img):
    h, w = board_img.shape[:2]
    for r in range(8):
        for c in range(8):
            yield r, c, board_img[r * h // 8:(r + 1) * h // 8, c * w // 8:(c + 1) * w // 8]


def square_name(r, c, flipped):
    return chess.square(7 - c, r) if flipped else chess.square(c, 7 - r)


def classify(feat, symbols, templates):
    """The most similar template, allowing for a small shift."""
    errors = [cv2.matchTemplate(feat, t[SHIFT:-SHIFT, SHIFT:-SHIFT], cv2.TM_SQDIFF).min()
              for t in templates]
    return str(symbols[int(np.argmin(errors))])


def recognize(img, symbols, templates, flipped):
    board = chess.Board(None)
    for r, c, sq in squares(img):
        feat, occupied = features(sq)
        if occupied:
            piece = chess.Piece.from_symbol(classify(feat, symbols, templates))
            board.set_piece_at(square_name(r, c, flipped), piece)
    return board


def calibrate(board_img, flipped):
    """Learns what the pieces look like from the starting position. ValueError if the screenshot does not match it."""
    start = chess.Board()
    symbols, templates, wrong = [], [], []
    for r, c, sq in squares(board_img):
        square = square_name(r, c, flipped)
        piece = start.piece_at(square)
        feat, occupied = features(sq)
        if occupied != (piece is not None):
            wrong.append(chess.square_name(square))
        elif piece:
            symbols.append(piece.symbol())
            templates.append(feat)
    if wrong:
        raise ValueError("Wrong squares: " + ", ".join(wrong[:8])
                         + ". Set up the starting position and select exactly the board itself.")
    if recognize(board_img, symbols, templates, flipped).board_fen() != start.board_fen():
        raise ValueError("Pieces get confused with each other. Check the \"black at bottom\" option.")
    return np.array(symbols), np.array(templates)
