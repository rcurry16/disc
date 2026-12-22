"""A player that never makes a mistake, and the search that finds its moves.

The search scores every column exactly, by reading the game to its end. It is not solver.py,
which only loads positions that somebody else solved.

The method is the one Pascal Pons describes at blog.gamesolver.org. The code was written fresh.

Run with: uv run perfect.py
That compares the search with the labels of the Parsenal/c4_v2 test positions.
"""

import json
import os
import random
import sys
from multiprocessing import Pool

import numpy as np
import torch
from numba import njit

import solver
from connect4 import CENTRE_FIRST, COLUMNS, ROWS, Board
from model import FULL
from solver import Positions

# A board is two numbers, laid out as in Board.bits: bit column * 7 + row. The seventh bit of
# each column is always empty, so a line cannot run from the top of one column into the next.
CELLS = ROWS * COLUMNS
FLOOR = sum(1 << (column * 7) for column in range(COLUMNS))  # the bottom square of every column
SQUARES = FLOOR * ((1 << ROWS) - 1)

# What the search has found so far. An entry is the board, then 1 bit that says whether the score
# is a lower or an upper bound, then the score. A board always goes in the same slot, and replaces
# what was there. The size is a prime number, which spreads the boards evenly.
MEMORY = np.zeros(8_388_593, dtype=np.int64)
AT_LEAST, MIDDLE = 64, 32  # the flag for a lower bound, and what is added to keep scores positive
ORDER = np.zeros((CELLS, COLUMNS), dtype=np.int64)  # the columns to try, for each piece count

EARLY, LATER = 500, 4500  # test positions to compare: with 8 or 9 pieces, and with more


@njit("int64(int64)", cache=True)
def _count(squares):
    """How many squares are in the set."""
    total = 0
    while squares:
        squares &= squares - 1
        total += 1
    return total


@njit("int64(int64)", cache=True)
def _completes(pieces):
    """The squares that make four in a row with three of these pieces."""
    found = (pieces << 1) & (pieces << 2) & (pieces << 3)
    for step in (6, 7, 8):  # the two diagonals, and across
        below = (pieces << step) & (pieces << 2 * step)
        above = (pieces >> step) & (pieces >> 2 * step)
        found |= below & ((pieces << 3 * step) | (pieces >> step))
        found |= above & ((pieces >> 3 * step) | (pieces << step))
    return found & SQUARES


@njit("int64(int64, int64, int64, int64, int64, int64[::1], int64[:, ::1])", cache=True)
def _search(mine, theirs, pieces, low, high, memory, order):
    """The score of a board for the player to move, if it is between low and high.

    If the score is low or less, the result is an upper bound for it. If it is high or more, the
    result is a lower bound. The player to move must have no winning move.
    """
    filled = mine | theirs
    playable = (filled + FLOOR) & SQUARES
    threats = _completes(theirs) & ~filled
    must_block = playable & threats
    if must_block:
        playable = must_block
    playable &= ~(threats >> 1)  # never play just below a square where they win
    if not playable or must_block & (must_block - 1):
        return -((CELLS - pieces) // 2)  # they win with their next piece
    if pieces >= CELLS - 2:
        return 0
    low = max(low, -((CELLS - 2 - pieces) // 2))  # they cannot win before their second piece
    high = min(high, (CELLS - 1 - pieces) // 2)  # nor can this player
    if low >= high:
        return low

    board = mine | (filled + FLOOR)
    slot = board % len(memory)
    if memory[slot] >> 7 == board:
        score = (memory[slot] & (AT_LEAST - 1)) - MIDDLE
        if memory[slot] & AT_LEAST:
            low = max(low, score)
        else:
            high = min(high, score)
        if low >= high:
            return score

    # Try the columns that make the most threats first, and the centre first among equals.
    columns = 0
    for column in CENTRE_FIRST:
        square = playable & (((1 << ROWS) - 1) << (column * 7))
        if square:
            made = _count(_completes(mine | square) & ~filled)
            place = columns
            while place and order[pieces, place - 1] >> 3 < made:
                order[pieces, place] = order[pieces, place - 1]
                place -= 1
            order[pieces, place] = made << 3 | column
            columns += 1

    for i in range(columns):
        square = playable & (((1 << ROWS) - 1) << ((order[pieces, i] & 7) * 7))
        score = -_search(theirs, mine | square, pieces + 1, -high, -low, memory, order)
        if score >= high:
            memory[slot] = board << 7 | AT_LEAST | (score + MIDDLE)
            return score
        low = max(low, score)
    memory[slot] = board << 7 | (low + MIDDLE)
    return low


@njit("int64(int64, int64, int64, int64[::1], int64[:, ::1])", cache=True)
def _score(mine, theirs, pieces, memory, order):
    """The exact score of an unfinished or full board for the player to move."""
    if pieces == CELLS:
        return 0
    if _completes(mine) & ((mine | theirs) + FLOOR):
        return (CELLS + 1 - pieces) // 2
    low, high = -((CELLS - pieces) // 2), (CELLS - 1 - pieces) // 2
    while low < high:  # each search asks one question: is the score more than guess?
        if low < 0 < high:
            guess = 0
        elif high == 0:
            guess = -1
        else:
            guess = (low + high) // 2
        score = _search(mine, theirs, pieces, guess, guess + 1, memory, order)
        if score > guess:
            low = score
        else:
            high = score
    return low


@njit("int64[::1](int64, int64, int64[::1], int64[:, ::1])", cache=True)
def _score_columns(mine, theirs, memory, order):
    """The exact score of every column for the player to move. A full column scores FULL."""
    scores = np.full(COLUMNS, FULL, dtype=np.int64)
    filled = mine | theirs
    pieces = _count(filled)
    wins = _completes(mine)
    for column in range(COLUMNS):
        square = (filled + FLOOR) & SQUARES & (((1 << ROWS) - 1) << (column * 7))
        if square & wins:
            scores[column] = (CELLS + 1 - pieces) // 2
        elif square:
            scores[column] = -_score(theirs, mine | square, pieces + 1, memory, order)
    return scores


def column_scores(board: Board) -> dict[int, int]:
    """The exact score of every legal column for the player to move, on the dataset's scale.

    0 is a draw. A win scores 1 if it comes with the winner's last piece, 2 if it comes with the
    one before, and so on. A loss scores the same with a minus sign.
    """
    mover, pieces = len(board.moves) % 2, board.bits()
    scores = _score_columns(pieces[mover], pieces[1 - mover], MEMORY, ORDER)
    return {column: int(scores[column]) for column in board.legal_moves()}


def perfect_player(board: Board, rng: random.Random) -> int:
    """Take the fastest win or the slowest loss, and pick at random among equal columns."""
    scores = column_scores(board)
    return rng.choice([c for c in scores if scores[c] == max(scores.values())])


def _score_squares(squares: list[int]) -> list[int]:
    """The score of every column of a board laid out as in solver.Positions."""
    pieces = [0, 0, 0]
    for square, owner in enumerate(squares):
        row, column = divmod(square, COLUMNS)
        pieces[owner] |= 1 << (column * 7 + row)
    return _score_columns(pieces[1], pieces[2], MEMORY, ORDER).tolist()


def mismatches(positions: Positions, workers: int = 1) -> int:
    """How many columns the search scores differently from the label, full columns included."""
    boards = positions.squares.tolist()
    if workers > 1:
        with Pool(workers) as pool:
            scores = pool.map(_score_squares, boards, chunksize=10)
    else:
        scores = [_score_squares(board) for board in boards]
    return int((torch.tensor(scores) != positions.scores).sum())


def sample(positions: Positions, early: int, later: int, seed: int) -> Positions:
    """Positions picked at random: some with 8 or 9 pieces, and some with 10 or more."""
    pieces = (positions.squares > 0).sum(dim=1)
    generator = torch.Generator().manual_seed(seed)
    rows = []
    for group, count in (((pieces == 8) | (pieces == 9), early), (pieces >= 10, later)):
        choices = group.nonzero().flatten()
        rows.append(choices[torch.randperm(len(choices), generator=generator)[:count]])
    chosen = torch.cat(rows)
    return Positions(positions.squares[chosen], positions.scores[chosen])


def main() -> None:
    """Compare the search with the dataset's labels, and print the result as JSON."""
    positions = sample(solver.load("test"), EARLY, LATER, seed=0)
    wrong = mismatches(positions, workers=os.cpu_count() or 1)
    report = {
        "positions": len(positions.squares),
        "with 8 or 9 pieces": int(((positions.squares > 0).sum(dim=1) < 10).sum()),
        "legal columns": int((positions.scores > FULL).sum()),
        "mismatches": wrong,
    }
    print(json.dumps(report))
    if wrong:
        sys.exit(1)


if __name__ == "__main__":
    main()
