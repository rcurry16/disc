"""A small transformer that picks the next move of a Connect Four game from the board.

BoardModel is the model, and load reads one back from a weights file. The rest is what trains
and grades it: the losses, the training loop and the comparison with a search.
"""

from collections.abc import Callable
from functools import partial
from multiprocessing import Pool
from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn
from torch.nn import functional as F

from connect4 import COLUMNS, ROWS, Board, look_ahead

END, START = COLUMNS, COLUMNS + 1  # extra tokens: "the game is over" and "the game begins"
FULL = -100  # the search score of a column that cannot be played
LENGTH = ROWS * COLUMNS + 1  # START, then up to 42 moves
HEADS = 4


class Attention(nn.Module):
    """Every item asks a question, and every item can answer."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.query = nn.Linear(width, width, bias=False)
        self.key = nn.Linear(width, width, bias=False)
        self.value = nn.Linear(width, width, bias=False)
        self.out = nn.Linear(width, width)

    def weights(self, x: torch.Tensor) -> torch.Tensor:
        """Share of attention each item gives to each item, for every head."""
        q, k = self._heads(self.query(x)), self._heads(self.key(x))
        scores = q @ k.transpose(-2, -1) / (x.shape[-1] // HEADS) ** 0.5
        return scores.softmax(dim=-1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Mix each item with the items it attends to."""
        mix = self.weights(x) @ self._heads(self.value(x))
        return self.out(mix.transpose(1, 2).reshape(x.shape))

    def _heads(self, x: torch.Tensor) -> torch.Tensor:
        return x.view(x.shape[0], x.shape[1], HEADS, -1).transpose(1, 2)


class Block(nn.Module):
    """Attention, then a feed-forward layer, each added back onto its input."""

    def __init__(self, width: int) -> None:
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.attention = Attention(width)
        self.feed_forward = nn.Sequential(
            nn.Linear(width, 4 * width), nn.GELU(), nn.Linear(4 * width, width)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Run the block on a batch of boards."""
        x = x + self.attention(self.norm1(x))
        return x + self.feed_forward(self.norm2(x))


class BoardModel(nn.Module):
    """Scores the seven columns and END as the next token of a game, by looking at the board.

    It is given lists of moves. Before the transformer runs, plain code lays the pieces
    out as 42 squares, each empty, mine or theirs, as seen by the player about to move.
    One extra item, ASK, sits in front of the squares and collects the answer.
    blocks and width set the size. The defaults are the size of Disc, the finished model.
    """

    def __init__(self, blocks: int = 4, width: int = 128) -> None:
        super().__init__()
        self.square = nn.Embedding(4, width)  # ASK, empty, mine, theirs
        self.place = nn.Embedding(ROWS * COLUMNS + 1, width)
        self.blocks = nn.ModuleList(Block(width) for _ in range(blocks))
        self.norm = nn.LayerNorm(width)
        self.answer = nn.Linear(width, END + 1)

    def boards(self, tokens: torch.Tensor) -> torch.Tensor:
        """The board before each move of each game: 0 empty, 1 mine, 2 theirs.

        Square row * 7 + column counts rows from the bottom. "Mine" is the player about to move.
        """
        moves = tokens[:, 1:]
        played = moves < COLUMNS
        column = moves.clamp(max=COLUMNS - 1)
        dropped = F.one_hot(column, COLUMNS) * played.unsqueeze(-1)
        row = (dropped.cumsum(1) - dropped).gather(2, column.unsqueeze(-1)).squeeze(-1)
        owner = (torch.arange(moves.shape[1]) % 2 + 1) * played
        square = (row * COLUMNS + column) * played  # padding after the game points at square 0
        placed = F.one_hot(square, ROWS * COLUMNS) * owner.unsqueeze(-1)
        before = torch.cat([torch.zeros_like(placed[:, :1]), placed.cumsum(1)], dim=1)
        mover = (torch.arange(before.shape[1]) % 2 + 1).view(1, -1, 1)
        return torch.where(before == 0, 0, torch.where(before == mover, 1, 2))

    def answers(self, squares: torch.Tensor) -> torch.Tensor:
        """Scores for the next token on each board. Shape: boards, 42 squares, as in boards."""
        answers = []
        for chunk in F.pad(squares + 1, (1, 0)).split(4096):
            x = self.square(chunk) + self.place.weight
            for block in self.blocks:
                x = block(x)
            answers.append(self.answer(self.norm(x[:, 0])))
        return torch.cat(answers)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        """Scores for the next token at every position of each game.

        Positions after the end of a game are left as zeros; the loss and the grading ignore them.
        """
        length = (tokens[:, 1:] < COLUMNS).sum(dim=1, keepdim=True)
        wanted = torch.arange(tokens.shape[1]) <= length
        scores = torch.zeros(*tokens.shape, END + 1)
        scores[wanted] = self.answers(self.boards(tokens)[wanted])
        return scores


def load(path: Path | str) -> BoardModel:
    """A model ready to play, from a weights file. Its size is read from the file.

    The file is in the safetensors format if its name ends in .safetensors, and otherwise in
    PyTorch's own format.
    """
    if Path(path).suffix == ".safetensors":
        state = load_file(path)
    else:
        state = torch.load(path, weights_only=True)
    blocks = 1 + max(int(key.split(".")[1]) for key in state if key.startswith("blocks."))
    model = BoardModel(blocks=blocks, width=state["answer.weight"].shape[1])
    model.load_state_dict(state)
    return model.eval()


def encode(games: list[list[int]]) -> torch.Tensor:
    """Turn games into the model's inputs: START, then the moves, then END to fill the row."""
    inputs = torch.full((len(games), LENGTH), END)
    for i, game in enumerate(games):
        inputs[i, : len(game) + 1] = torch.tensor([START, *game])
    return inputs


def full_columns(games: list[list[int]]) -> torch.Tensor:
    """Which columns are full at every position of each game. Shape: games, LENGTH, COLUMNS.

    The model never sees this. It is only used to pick its top legal column.
    """
    full = torch.zeros(len(games), LENGTH, COLUMNS, dtype=torch.bool)
    for i, game in enumerate(games):
        board = Board()
        for position, column in enumerate(game):
            board.play(column)
            full[i, position + 1, board.full_columns()] = True
    return full


def _game_scores(game: list[int], depth: int, exact: int) -> list[list[int]]:
    board, rows = Board(), []
    for column in [*game, None]:
        empty = ROWS * COLUMNS - len(board.moves)
        scores = look_ahead(board, empty if empty <= exact else depth)
        rows.append([scores.get(c, FULL) for c in range(COLUMNS)])
        if column is not None:
            board.play(column)
    return rows


def search_scores(
    games: list[list[int]], depth: int, workers: int = 1, exact: int = 0
) -> torch.Tensor:
    """What look_ahead scores every column, before every move of each game.

    Shape: games, LENGTH, COLUMNS. A column that cannot be played scores FULL. So does every
    column once the game is over. workers is the number of processes to share the search between.
    At positions with exact or fewer empty squares, the search runs to the end of the game and
    not just depth moves ahead. Its scores there are exact, and 0 means a draw.
    """
    score_game = partial(_game_scores, depth=depth, exact=exact)
    if workers > 1:
        with Pool(workers) as pool:
            rows = pool.map(score_game, games, chunksize=20)
    else:
        rows = [score_game(game) for game in games]
    scores = torch.full((len(games), LENGTH, COLUMNS), FULL, dtype=torch.int8)
    for i, game_rows in enumerate(rows):
        scores[i, : len(game_rows)] = torch.tensor(game_rows, dtype=torch.int8)
    return scores


def best_columns(scores: torch.Tensor) -> torch.Tensor:
    """An even share of the answer for each top-scoring column. Zeros where none can be played."""
    best = (scores == scores.max(dim=-1, keepdim=True).values) & (scores > FULL)
    return best / best.sum(dim=-1, keepdim=True).clamp(min=1)


def soft_loss(scores: torch.Tensor, labels: torch.Tensor) -> torch.Tensor:
    """Cross-entropy against targets that spread the answer over several tokens.

    Positions whose labels are all zeros are ignored, as target -1 is in the usual loss.
    """
    return -(labels * scores.log_softmax(dim=-1)).sum() / labels.sum()


def losing_columns(scores: torch.Tensor) -> torch.Tensor:
    """Which columns the search scores as losing, at positions where some other column does not.

    Shape: games, LENGTH, COLUMNS. Positions where every column loses are not marked.
    """
    avoidable = scores.max(dim=-1, keepdim=True).values >= 0
    return (scores < 0) & (scores > FULL) & avoidable


def losing_loss(scores: torch.Tensor, losing: torch.Tensor) -> torch.Tensor:
    """The penalty for probability on losing columns: -log(1 - that probability).

    It is averaged over the positions that have a marked column (see losing_columns).
    """
    kept = scores.masked_fill(F.pad(losing, (0, 1)), float("-inf"))
    penalty = scores.logsumexp(dim=-1) - kept.logsumexp(dim=-1)
    marked = losing.any(dim=-1)
    return (penalty * marked).sum() / marked.sum().clamp(min=1)


def fit(model: nn.Module, steps: int, batch_loss: Callable[[], torch.Tensor]) -> float:
    """Take this many training steps and return the average loss over the last 100.

    batch_loss picks the next batch and returns the model's loss on it.
    """
    optimiser = torch.optim.AdamW(model.parameters(), lr=1e-3)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimiser, 3e-3, total_steps=steps)
    recent = []
    for _ in range(steps):
        loss = batch_loss()
        optimiser.zero_grad()
        loss.backward()
        optimiser.step()
        schedule.step()
        recent = [*recent[-99:], loss.item()]
    return sum(recent) / len(recent)


@torch.no_grad()
def choices(model: nn.Module, games: list[list[int]]) -> torch.Tensor:
    """The legal column the model rates highest at every position. This is what the page plays."""
    scores = model(encode(games))[..., :COLUMNS]
    return scores.masked_fill(full_columns(games), float("-inf")).argmax(dim=-1)


def grade_search(
    model: nn.Module,
    games: list[list[int]],
    scores: torch.Tensor,
    where: torch.Tensor | None = None,
) -> dict[str, float]:
    """How the model's top legal column compares with the search scores (see search_scores).

    top_scoring: how often it is one of the columns the search scores highest.
    keeps_result: how often its score has the same sign as the highest score. With exact scores
        this means a won position stays won and a drawn one is not lost.
    avoidable_loss: how often the search scores it as losing, at positions where the search
        scores some column as losing and some other column as not losing.
    where, if given, picks the positions to grade. Shape: games, LENGTH.
    """
    graded = (scores > FULL).any(dim=-1)
    if where is not None:
        graded = graded & where
    return compare(choices(model, games), scores, graded)


def compare(picked: torch.Tensor, scores: torch.Tensor, graded: torch.Tensor) -> dict[str, float]:
    """The three measures of grade_search, for the picked columns at the graded positions."""
    chosen = scores.gather(-1, picked.unsqueeze(-1)).squeeze(-1)
    top = scores.max(dim=-1).values
    avoidable = graded & (top >= 0) & ((scores < 0) & (scores > FULL)).any(dim=-1)
    return {
        "top_scoring": (chosen == top)[graded].float().mean().item(),
        "keeps_result": (chosen.sign() == top.sign())[graded].float().mean().item(),
        "avoidable_loss": (chosen < 0)[avoidable].float().mean().item(),
    }
