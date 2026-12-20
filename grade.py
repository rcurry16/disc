"""Grade a saved model: against the solver, against an exact search, and over whole games.

Run with: uv run grade.py [weights file]
"""

import hashlib
import json
import os
import random
import sys
from pathlib import Path

import torch
from torch import nn

import solver
from connect4 import Board, Player, looks_ahead, play_game, play_games, win_or_block
from model import FULL, LENGTH, BoardModel, grade_search, load, search_scores
from play import DISC, respond

LABELS = Path(__file__).parent / "labels"
DEPTH = 6  # how many moves ahead the search looks
EXACT = 16  # with this many empty squares or fewer, the search runs to the end of the game

Tally = dict[str, int]


def exact_scores(games: list[list[int]]) -> torch.Tensor:
    """model.search_scores for these games, exact once EXACT or fewer squares are empty.

    They are kept in the labels folder, so they are only worked out once.
    """
    name = hashlib.sha1(json.dumps([DEPTH, EXACT, games]).encode()).hexdigest()[:16]
    path = LABELS / f"{name}.pt"
    if not path.exists():
        LABELS.mkdir(exist_ok=True)
        scores = search_scores(games, DEPTH, workers=os.cpu_count() or 1, exact=EXACT)
        torch.save(scores, path)
    return torch.load(path, weights_only=True)


def positions(games: list[list[int]]) -> list[list[tuple[int, int]]]:
    """The board before every move of each game, as Board.bits."""
    boards = []
    for game in games:
        board, before = Board(), []
        for column in game:
            before.append(board.bits())
            board.play(column)
        boards.append(before)
    return boards


def careful_games() -> tuple[list[list[int]], list[list[int]], torch.Tensor]:
    """Games where both players take a win or block one: 18,000 to train on, 2,000 held back.

    Training only uses the finished boards of the 18,000. The third value marks the positions
    of the held-back games that are in none of the 18,000. Shape: 2,000, LENGTH.
    """
    games = play_games(20_000, choose=win_or_block)
    seen, unseen = games[:18_000], games[18_000:]
    trained_on = {board for boards in positions(seen) for board in boards}
    fresh = torch.zeros(len(unseen), LENGTH, dtype=torch.bool)
    for i, boards in enumerate(positions(unseen)):
        fresh[i, : len(boards)] = torch.tensor([board not in trained_on for board in boards])
    return seen, unseen, fresh


def model_player(model: nn.Module) -> Player:
    """A player that plays the legal column the model rates highest, as the page does."""

    def choose(board: Board, rng: random.Random) -> int:
        choice = respond(model, board.moves)["choice"]
        assert isinstance(choice, int)
        return choice

    return choose


def tally(first: Player, second: Player, games: int, seed: int = 1) -> Tally:
    """Play games between two players. Returns the wins, draws and losses of the one moving first."""
    rng = random.Random(seed)
    results = {"win": 0, "draw": 0, "loss": 0}
    for _ in range(games):
        board = Board()
        for column in play_game(rng, first, second):
            board.play(column)
        results["draw" if board.winner is None else "win" if board.winner == 0 else "loss"] += 1
    return results


def match(player: Player, opponent: Player, games: int = 1000, seed: int = 1) -> dict[str, Tally]:
    """Play half the games with the player moving first and half with it moving second.

    Both halves use the same seed.
    Returns the player's wins, draws and losses for each half, under "first" and "second".
    """
    moving_second = tally(opponent, player, games // 2, seed)
    return {
        "first": tally(player, opponent, games // 2, seed),
        "second": {
            "win": moving_second["loss"],
            "draw": moving_second["draw"],
            "loss": moving_second["win"],
        },
    }


def win_rate(halves: dict[str, Tally]) -> float:
    """The share of all games in a match that the player won."""
    played = sum(sum(tally.values()) for tally in halves.values())
    return sum(tally["win"] for tally in halves.values()) / played


def grade(net: BoardModel) -> dict[str, object]:
    """Every measure of a model, for its top legal column.

    win rate: the share of 2,000 games it wins against a player that takes a win or blocks one,
        and against a search DEPTH moves ahead. Half the games it moves first.
    wins, draws and losses: the same games, counted for each half.
    the search against itself: 500 games between two copies of that search, to show how hard
        an opponent it is. This one does not depend on the model. The wins, draws and losses
        are those of the copy moving first.
    against exact scores: model.grade_search on the late positions of the held-back games (see
        careful_games) that training never saw, scored by exact_scores.
    against the solver: solver.grade_positions on the solver's test positions.
    """
    solved = solver.load("test")  # first, so a failed download stops the run before the games
    _, unseen, fresh = careful_games()
    scores = exact_scores(unseen)
    going = (scores > FULL).any(dim=-1)
    late = fresh & (torch.arange(LENGTH) >= 42 - EXACT)
    search = looks_ahead(DEPTH)
    matches = {
        opponent.__name__: match(model_player(net), opponent, 2000)
        for opponent in (win_or_block, search)
    }
    return {
        "win rate": {name: win_rate(halves) for name, halves in matches.items()},
        "wins, draws and losses": matches,
        "the search against itself": {"moving first": tally(search, search, 500)},
        "against exact scores, late careful positions not trained on": {
            "positions": int((going & late).sum()),
            **grade_search(net, unseen, scores, late),
        },
        "against the solver, its test positions": solver.grade_positions(net, solved),
    }


def main() -> None:
    """Grade a weights file, Disc's unless another is named, and print the result as JSON."""
    net = load(sys.argv[1] if len(sys.argv) > 1 else DISC)
    parameters = sum(p.numel() for p in net.parameters())
    print(json.dumps({"parameters": parameters, **grade(net)}))


if __name__ == "__main__":
    main()
