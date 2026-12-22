"""The openings that Disc and the perfect player start from, in openings.json.

Run with: uv run openings.py          to make the list again
          uv run openings.py check    to check every rule on the saved list
"""

import itertools
import json
import os
import random
import sys
from collections.abc import Iterator
from multiprocessing import Pool
from pathlib import Path
from typing import TypedDict

import numpy as np
import torch

import solver
from connect4 import COLUMNS, ROWS, Board, random_move
from perfect import column_scores

OPENINGS = Path(__file__).parent / "openings.json"
PIECES = 8  # the first player is always next
EACH = 250  # openings for each result
SEED = 0


class Opening(TypedDict):
    """moves is the columns played, in order. result is for the player to move: win, draw or loss."""

    moves: str
    result: str


def played(moves: str) -> Board:
    """The board after these moves."""
    board = Board()
    for column in moves:
        board.play(int(column))
    return board


def solve(moves: str) -> str:
    """What the player to move gets with perfect play from both sides: win, draw or loss."""
    best = max(column_scores(played(moves)).values())
    return "win" if best > 0 else "loss" if best < 0 else "draw"


def key(squares: np.ndarray) -> bytes:
    """The same value for a board and its mirror image. squares is a row of solver.Positions."""
    return min(squares.tobytes(), squares.reshape(ROWS, COLUMNS)[:, ::-1].tobytes())


def training_boards() -> torch.Tensor:
    """The boards with PIECES pieces that are in the dataset's training positions."""
    squares = solver.load("train").squares
    return squares[(squares > 0).sum(dim=1) == PIECES]


def candidates(rng: random.Random, trained: set[bytes]) -> Iterator[str]:
    """Random openings that keep every rule, without end. trained holds the key of each board to skip."""
    skip = set(trained)
    while True:
        board = Board()
        while len(board.moves) < PIECES and not board.over:
            board.play(random_move(board, rng))
        if board.over or board.winning_moves(0):
            continue
        squares = np.zeros(ROWS * COLUMNS, dtype=np.int8)
        for (row, column), player in board.cells.items():
            squares[row * COLUMNS + column] = player + 1  # player 0 is next, so 1 is the mover
        if key(squares) not in skip:
            skip.add(key(squares))
            yield "".join(map(str, board.moves))


def make() -> list[Opening]:
    """The first EACH candidates with each result, in the order they were drawn."""
    trained = {key(board) for board in training_boards().numpy()}
    found: dict[str, list[Opening]] = {"win": [], "loss": [], "draw": []}
    drawn = candidates(random.Random(SEED), trained)
    with Pool() as pool:
        while any(len(openings) < EACH for openings in found.values()):
            batch = list(itertools.islice(drawn, 200))
            for moves, result in zip(batch, pool.map(solve, batch, chunksize=1), strict=True):
                if len(found[result]) < EACH:
                    found[result].append({"moves": moves, "result": result})
    return [opening for openings in found.values() for opening in openings]


def problems(openings: list[Opening], trained: torch.Tensor, workers: int = 1) -> list[str]:
    """Every rule that an opening breaks. trained is the boards that Disc was trained on.

    It works the rules out again, and does not use candidates or key, which made the list.
    """
    found, seen, sound = [], set(), []
    for opening in openings:
        moves, board = opening["moves"], played(opening["moves"])
        cells = frozenset(board.cells.items())
        mirrored = frozenset(((row, 6 - column), who) for (row, column), who in cells)
        if len(moves) != PIECES:
            found.append(f"{moves} has {len(moves)} pieces")
        elif board.over:
            found.append(f"{moves} is finished")
        elif board.winning_moves(0):
            found.append(f"{moves} can be won at once")
        elif cells in seen:
            found.append(f"{moves} is in the list twice")
        else:
            sound.append(opening)
        seen |= {cells, mirrored}
    if workers > 1:
        with Pool(workers) as pool:
            results = pool.map(solve, [opening["moves"] for opening in sound], chunksize=1)
    else:
        results = [solve(opening["moves"]) for opening in sound]
    boards = solver.parse(
        [opening["moves"] for opening in sound], np.full(len(sound) * COLUMNS, "0", dtype=object)
    )
    new = {board.tobytes() for board in solver.without(boards, trained).squares.numpy()}
    for opening, result, board in zip(sound, results, boards.squares.numpy(), strict=True):
        if result != opening["result"]:
            found.append(f"{opening['moves']} is a {result}, not a {opening['result']}")
        if board.tobytes() not in new:
            found.append(f"{opening['moves']} is a training position")
    return found


def main() -> None:
    """Make the list and save it, or check the saved one and print the result as JSON."""
    if sys.argv[1:] == ["check"]:
        openings: list[Opening] = json.loads(OPENINGS.read_text())
        trained = training_boards()
        found = problems(openings, trained, workers=os.cpu_count() or 1)
        results = [opening["result"] for opening in openings]
        counts = {result: results.count(result) for result in ("win", "loss", "draw")}
        report = {"openings": counts, "training positions compared": len(trained)}
        print(json.dumps(report | {"problems": found}))
        if found or set(counts.values()) != {EACH}:
            sys.exit(1)
    elif sys.argv[1:]:
        sys.exit("Run it with no argument to make the list, or with: check")
    else:
        lines = ",\n".join(json.dumps(opening) for opening in make())
        OPENINGS.write_text(f"[\n{lines}\n]\n")


if __name__ == "__main__":
    main()
