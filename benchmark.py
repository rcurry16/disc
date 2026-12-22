"""Play Disc against a perfect player, from openings that Disc can still win or draw.

Run with: uv run benchmark.py [weights file, or search, or perfect]
search puts the 6-move search in Disc's place, and perfect puts the perfect player there.
"""

import json
import os
import random
import sys
from functools import cache
from multiprocessing import Pool
from pathlib import Path

import torch

from connect4 import Player, looks_ahead, play_game
from grade import DEPTH, model_player
from model import load
from openings import OPENINGS, Opening, played
from perfect import perfect_player
from play import DISC

# For each group of games: the opening's result for the player to move, whether that player is
# Disc, and the result that Disc should keep.
GROUPS = {
    "won, Disc moves next": ("win", True, "win"),
    "won, the perfect player moves next": ("loss", False, "win"),
    "drawn, Disc moves next": ("draw", True, "draw"),
    "drawn, the perfect player moves next": ("draw", False, "draw"),
}


@cache
def player_named(name: str) -> Player:
    """The player to put in Disc's place: search, perfect, or the model in a weights file."""
    if name == "search":
        return looks_ahead(DEPTH)
    if name == "perfect":
        return perfect_player
    return model_player(load(name))


def disc_result(disc: Player, moves: str, moves_next: bool, rng: random.Random) -> str:
    """Play one game from an opening. Returns win, draw or loss for the player in Disc's place."""
    side = len(moves) % 2 if moves_next else 1 - len(moves) % 2
    players = (disc, perfect_player) if side == 0 else (perfect_player, disc)
    game = play_game(rng, *players, opening=[int(column) for column in moves])
    winner = played("".join(map(str, game))).winner
    return "draw" if winner is None else "win" if winner == side else "loss"


def _play(game: tuple[str, str, bool, int]) -> str:
    """disc_result for the player with this name. The last value is the seed."""
    name, moves, moves_next, seed = game
    return disc_result(player_named(name), moves, moves_next, random.Random(seed))


def play_groups(name: str, openings: list[Opening], workers: int = 1) -> dict[str, list[str]]:
    """One game from each opening of each group, as the results for the player in Disc's place.

    Each game has its own seed, so the number of processes does not change the results.
    """
    games = [
        (group, opening["moves"], moves_next)
        for group, (result, moves_next, _) in GROUPS.items()
        for opening in openings
        if opening["result"] == result
    ]
    tasks = [(name, moves, moves_next, seed) for seed, (_, moves, moves_next) in enumerate(games)]
    if workers > 1:
        # Every process plays its own game, so each needs only one thread.
        with Pool(workers, initializer=torch.set_num_threads, initargs=(1,)) as pool:
            results = pool.map(_play, tasks, chunksize=1)
    else:
        results = [_play(task) for task in tasks]
    groups: dict[str, list[str]] = {group: [] for group in GROUPS}
    for (group, _, _), result in zip(games, results, strict=True):
        groups[group].append(result)
    return groups


def summary(groups: dict[str, list[str]]) -> dict[str, dict[str, float]]:
    """Wins, draws, losses and the share of games that kept the opening's result."""
    report: dict[str, dict[str, float]] = {}
    kept = 0
    for group, results in groups.items():
        keeps = results.count(GROUPS[group][2])
        kept += keeps
        report[group] = _counts(results) | {"kept": keeps / len(results)}
    everything = [result for results in groups.values() for result in results]
    return report | {"all games": _counts(everything) | {"kept": kept / len(everything)}}


def _counts(results: list[str]) -> dict[str, float]:
    return {result: results.count(result) for result in ("win", "draw", "loss")}


def main() -> None:
    """Play every game with Disc, or with the player named, and print the results as JSON."""
    name = sys.argv[1] if len(sys.argv) > 1 else str(DISC)
    player_named(name)  # first, so a missing file stops the run at once
    openings: list[Opening] = json.loads(OPENINGS.read_text())
    groups = play_groups(name, openings, workers=os.cpu_count() or 1)
    print(json.dumps({"player": Path(name).name, **summary(groups)}))


if __name__ == "__main__":
    main()
