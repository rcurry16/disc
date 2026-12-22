"""Checks the perfect player: its scores, the columns it picks and the check against the labels."""

import random

import numpy as np
import pytest
import torch

from connect4 import Board, look_ahead, play_games, win_or_block
from model import FULL
from perfect import column_scores, mismatches, perfect_player, sample
from solver import Positions, parse

# Rows copied from the dataset. The scores are from the other player's side. "!" is a full column.
WIN = ("353332330220", ["-4", "-4", "-4", "!", "-4", "-4", "-1"])
DRAW = ("33420133446535422013", ["0", "1", "11", "!", "2", "11", "0"])
LOSS = ("24224232233041164440", ["2", "11", "!", "10", "!", "2", "2"])


def play(moves: str) -> Board:
    board = Board()
    for column in moves:
        board.play(int(column))
    return board


def read(*rows: tuple[str, list[str]]) -> Positions:
    """The rows as solver.load would return them."""
    return parse([state for state, _ in rows], np.array([s for _, n in rows for s in n], object))


@pytest.mark.parametrize(
    ("moves", "scores"),
    [
        (WIN[0], {0: 4, 1: 4, 2: 4, 4: 4, 5: 4, 6: 1}),
        (DRAW[0], {0: 0, 1: -1, 2: -11, 4: -2, 5: -11, 6: 0}),
        (LOSS[0], {0: -2, 1: -11, 3: -10, 5: -2, 6: -2}),
    ],
)
def test_column_scores_match_known_answers(moves: str, scores: dict[int, int]) -> None:
    assert column_scores(play(moves)) == scores


def test_column_scores_see_a_win_in_one_move_and_a_win_that_must_be_blocked() -> None:
    # Each player has three up. The most a win can score is 18: the winner has 18 pieces left.
    scores = column_scores(play("010101"))
    assert scores.pop(0) == 18
    assert scores.pop(1) > -18
    assert scores == {c: -18 for c in range(2, 7)}


def test_column_scores_agree_with_a_search_to_the_end_of_the_game() -> None:
    checked = 0
    for game in play_games(200, seed=6, choose=win_or_block):
        for cut in range(30, len(game)):
            board = play("".join(map(str, game[:cut])))
            to_the_end = look_ahead(board, 42 - cut)
            # look_ahead counts every move of a win or loss. The solver counts the winner's own.
            expected = {c: (abs(s) + 1) // 2 * (1 if s > 0 else -1) for c, s in to_the_end.items()}
            assert column_scores(board) == expected
            checked += 1
    assert checked > 200


def test_a_finished_game_has_no_columns_to_score() -> None:
    assert column_scores(play("0101010")) == {}


def test_perfect_player_picks_at_random_among_only_the_top_columns() -> None:
    for moves, top in ((WIN[0], {0, 1, 2, 4, 5}), (DRAW[0], {0, 6}), (LOSS[0], {0, 5, 6})):
        board = play(moves)
        rng = random.Random(0)
        picks = [perfect_player(board, rng) for _ in range(100)]
        assert set(picks) == top
        rng = random.Random(0)
        assert picks == [perfect_player(board, rng) for _ in range(100)]


def test_mismatches_counts_every_column_that_differs_from_its_label() -> None:
    positions = read(WIN, DRAW, LOSS)
    assert mismatches(positions) == 0
    positions.scores[0, 6] = 2  # one move out
    positions.scores[1, 0] = 1  # a draw marked as a win
    positions.scores[2, 2] = -5  # a full column marked as playable
    assert mismatches(positions) == 3


def test_sample_takes_a_fixed_number_of_early_positions_and_none_with_fewer_than_8_pieces() -> None:
    squares = torch.zeros(300, 42, dtype=torch.int8)
    for i in range(300):
        squares[i, : i % 30] = 1
    positions = Positions(squares, torch.arange(300)[:, None].expand(300, 7) % 100)
    chosen = sample(positions, early=5, later=20, seed=0)
    pieces = (chosen.squares > 0).sum(dim=1)
    assert ((pieces == 8) | (pieces == 9)).sum() == 5
    assert (pieces >= 10).sum() == 20
    assert len(pieces) == 25
    assert torch.equal(chosen.scores, sample(positions, early=5, later=20, seed=0).scores)
    assert not torch.equal(chosen.scores, sample(positions, early=5, later=20, seed=1).scores)
    assert (chosen.scores > FULL).all()
