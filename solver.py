"""Training positions scored by a perfect solver, from the Parsenal/c4_v2 dataset.

The files come from huggingface.co/datasets/Parsenal/c4_v2. The solver only writes the labels.
load downloads them the first time they are needed: 7 MB to grade and 177 MB more to train.
"""

import hashlib
import shutil
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
from torch.nn import functional as F

from connect4 import COLUMNS, ROWS, Board
from model import (
    END,
    FULL,
    BoardModel,
    best_columns,
    compare,
    fit,
    losing_columns,
    losing_loss,
    soft_loss,
)

DATA = Path(__file__).parent / "data" / "parsenal-c4_v2"
# The version of the dataset that Disc was trained and graded on, and the SHA-256 of each file.
SOURCE = (
    "https://huggingface.co/datasets/Parsenal/c4_v2/resolve/"
    "38abb484e6fc3fb4e356364aa24a305c8013b684/data/"
)
FILES = {
    "test-00000-of-00001.parquet": "0917d9209342a6f160fbc876f70280bddda81068abe6293f3b441e51251169ed",
    "train-00000-of-00002.parquet": "2dd15e3244880722fcab10ae71a5448e6c021e819ba9e36791ef880c24d7a1cd",
    "train-00001-of-00002.parquet": "c99333f1b1d21d2e56554e7864794f9909d1d1d95a6514f920856d5ab2b9d03c",
}
OPENING = 8  # positions with fewer pieces than this are rare in the dataset, so they get a quota
# How many of each kind of board are in a training batch: 3,400 in all.
FINISHED, PER_OPENING, OTHERS = 128, 40, 2952


@dataclass
class Positions:
    """Boards as BoardModel.boards lays them out, and a score for every column.

    squares has shape: positions, 42. scores has shape: positions, COLUMNS. A higher score is
    better for the player to move, 0 is a draw, and a column that cannot be played scores FULL.
    """

    squares: torch.Tensor
    scores: torch.Tensor


def parse(states: list[str], negamax: np.ndarray) -> Positions:
    """Read positions as the dataset writes them.

    A state is the columns played so far, or "-" for the empty board. negamax holds seven strings
    for each state. They are scored from the other player's side, so each one is negated here.
    "!" marks a full column.
    """
    squares = np.zeros((len(states), ROWS * COLUMNS), dtype=np.int8)
    for board, state in zip(squares, states, strict=True):
        moves = [] if state == "-" else [int(column) for column in state]
        heights = [0] * COLUMNS
        for i, column in enumerate(moves):
            board[heights[column] * COLUMNS + column] = 1 if i % 2 == len(moves) % 2 else 2
            heights[column] += 1
    scores = -np.where(negamax == "!", str(-FULL), negamax).astype(np.int8)
    return Positions(torch.from_numpy(squares), torch.from_numpy(scores.reshape(-1, COLUMNS)))


def download(split: str) -> None:
    """Fetch the files of the "train" or "test" split that are not in the data folder yet.

    A file is only kept if it is the same, byte for byte, as the one Disc was trained on.
    """
    for name, expected in FILES.items():
        path = DATA / name
        if not name.startswith(split) or path.exists():
            continue
        print(f"Downloading {name} from the Parsenal/c4_v2 dataset.", file=sys.stderr)
        DATA.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        with urllib.request.urlopen(SOURCE + name) as response, part.open("wb") as file:
            shutil.copyfileobj(response, file)
        with part.open("rb") as file:
            found = hashlib.file_digest(file, "sha256").hexdigest()
        if found != expected:
            part.unlink()
            sys.exit(f"{name} is not the file Disc was trained on. Nothing was saved.")
        part.rename(path)


def load(split: str) -> Positions:
    """Every position in the "train" or "test" split. Downloads the split if it is missing."""
    download(split)
    parts = []
    for path in sorted(DATA.glob(f"{split}-*.parquet")):
        table = pq.read_table(path, columns=["state", "negamax"])
        negamax = table["negamax"].combine_chunks().flatten().to_numpy(zero_copy_only=False)
        parts.append(parse(table["state"].to_pylist(), negamax))
    return Positions(
        torch.cat([part.squares for part in parts]), torch.cat([part.scores for part in parts])
    )


def mirror(squares: torch.Tensor) -> torch.Tensor:
    """The same boards, flipped left to right."""
    return squares.unflatten(-1, (ROWS, COLUMNS)).flip(-1).flatten(-2)


def without(positions: Positions, boards: torch.Tensor) -> Positions:
    """The positions, leaving out any that match one of these boards or its mirror image."""
    left_out = {
        board.tobytes() for board in torch.cat([boards, mirror(boards)]).to(torch.int8).numpy()
    }
    kept = torch.tensor(
        [board.tobytes() not in left_out for board in positions.squares.numpy()], dtype=torch.bool
    )
    return Positions(positions.squares[kept], positions.scores[kept])


def train_on_positions(
    model: BoardModel,
    seen: Positions,
    finished: torch.Tensor,
    steps: int = 3000,
    penalty: bool = False,
    device: str = "cpu",
) -> float:
    """Train on solved positions and return the average loss over the last 100 steps.

    Every batch has the same mix: finished boards, whose answer is END, then PER_OPENING positions
    for each number of pieces under OPENING, then OTHERS from the rest. Half are flipped left to
    right, because the dataset leaves out mirror images. penalty adds losing_loss to the loss.
    The model is moved to the device for training and is back on the CPU afterwards.
    """
    pieces = (seen.squares > 0).sum(dim=1)
    groups = [((pieces == count).nonzero().flatten(), PER_OPENING) for count in range(OPENING)]
    groups.append(((pieces >= OPENING).nonzero().flatten(), OTHERS))
    generator = torch.Generator().manual_seed(0)
    no_column = torch.full((FINISHED, COLUMNS), FULL, dtype=torch.int8)
    end = F.one_hot(torch.full((FINISHED,), END), END + 1).float()

    def batch_loss() -> torch.Tensor:
        rows = torch.cat(
            [group[torch.randint(len(group), (n,), generator=generator)] for group, n in groups]
        )
        over = torch.randint(len(finished), (FINISHED,), generator=generator)
        squares = torch.cat([finished[over].to(torch.int8), seen.squares[rows]])
        scores = torch.cat([no_column, seen.scores[rows]])
        flipped = torch.rand(len(squares), generator=generator) < 0.5
        squares[flipped] = mirror(squares[flipped])
        scores[flipped] = scores[flipped].flip(-1)
        labels = F.pad(best_columns(scores), (0, 1))
        labels[:FINISHED] = end
        answers = model.answers(squares.long().to(device))
        loss = soft_loss(answers, labels.to(device))
        if penalty:
            loss = loss + losing_loss(answers, losing_columns(scores).to(device))
        return loss

    model.to(device)
    loss = fit(model, steps, batch_loss)
    model.cpu()
    return loss


def winning_columns(squares: torch.Tensor) -> torch.Tensor:
    """The columns where the player to move makes four in a row. Shape: positions, COLUMNS."""
    wins = torch.zeros(len(squares), COLUMNS, dtype=torch.bool)
    for i, owners in enumerate(squares.tolist()):
        board = Board()
        for square, owner in enumerate(owners):
            if owner:
                board.cells[divmod(square, COLUMNS)] = owner - 1
                board.heights[square % COLUMNS] += 1
        wins[i, board.winning_moves(0)] = True
    return wins


@torch.no_grad()
def grade_positions(model: BoardModel, positions: Positions) -> dict[str, float]:
    """How the model's top legal column compares with the scores of solved positions.

    positions: how many positions were graded.
    top_scoring, keeps_result, avoidable_loss: the measures of model.grade_search.
    random_top_scoring: what top_scoring would be for a legal column picked at random.
    not_lost: how many positions have a column that does not lose.
    keeps_result_not_lost: keeps_result on those positions only. In a lost position every column
        keeps the result, so keeps_result flatters the model.
    win_in_one: how many positions have a column that makes four in a row.
    takes_win: how often it picks such a column, on those positions.
    """
    columns = model.answers(positions.squares.long())[:, :COLUMNS]
    picked = columns.masked_fill(positions.scores == FULL, float("-inf")).argmax(dim=-1)
    scores = positions.scores
    top = scores.max(dim=-1).values
    legal = scores > FULL
    not_lost = top >= 0
    wins = winning_columns(positions.squares)
    win_in_one = wins.any(dim=-1)
    return {
        "positions": len(scores),
        **compare(picked, scores, torch.ones(len(scores), dtype=torch.bool)),
        "random_top_scoring": ((scores == top[:, None]) & legal)
        .sum(-1)
        .div(legal.sum(-1))
        .mean()
        .item(),
        "not_lost": int(not_lost.sum()),
        "keeps_result_not_lost": compare(picked, scores, not_lost)["keeps_result"],
        "win_in_one": int(win_in_one.sum()),
        "takes_win": wins.gather(-1, picked[:, None]).squeeze(-1)[win_in_one].float().mean().item(),
    }
