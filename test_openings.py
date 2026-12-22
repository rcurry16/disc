"""Checks the openings: how they are drawn, and that the check on the list finds broken rules."""

import itertools
import json
import random

import pytest
import torch

from connect4 import Board
from openings import OPENINGS, Opening, candidates, key, problems

# Three openings from the saved list, one for each result.
WON, DRAWN, LOST = "20240345", "63663441", "44230463"


def squares(moves: str) -> torch.Tensor:
    """The board after these moves, laid out as in solver.Positions. Shape: 1, 42."""
    board = Board()
    for column in moves:
        board.play(int(column))
    laid_out = torch.zeros(1, 42, dtype=torch.int8)
    for (row, column), player in board.cells.items():
        laid_out[0, row * 7 + column] = 1 if player == len(moves) % 2 else 2
    return laid_out


def flipped(moves: str) -> str:
    return "".join(str(6 - int(column)) for column in moves)


NOTHING = torch.zeros(0, 42, dtype=torch.int8)
GOOD: list[Opening] = [
    {"moves": WON, "result": "win"},
    {"moves": DRAWN, "result": "draw"},
    {"moves": LOST, "result": "loss"},
]


def test_problems_finds_nothing_wrong_with_good_openings() -> None:
    assert problems(GOOD, NOTHING) == []


@pytest.mark.parametrize(
    ("moves", "result", "problem"),
    [
        (WON[:7], "win", "has 7 pieces"),
        ("01010161", "win", "is finished"),
        ("01010162", "win", "can be won at once"),
        (WON, "win", "is in the list twice"),
        (flipped(WON), "win", "is in the list twice"),
    ],
)
def test_problems_names_each_broken_rule(moves: str, result: str, problem: str) -> None:
    listed: list[Opening] = [*GOOD, {"moves": moves, "result": result}]
    assert problems(listed, NOTHING) == [f"{moves} {problem}"]


def test_problems_can_report_a_list_with_no_good_openings() -> None:
    assert problems([{"moves": WON[:7], "result": "win"}], NOTHING) == [f"{WON[:7]} has 7 pieces"]


def test_problems_finds_a_wrong_result() -> None:
    assert problems([{"moves": WON, "result": "draw"}], NOTHING) == [f"{WON} is a win, not a draw"]


@pytest.mark.parametrize("trained", [WON, flipped(WON)])
def test_problems_finds_an_opening_that_disc_was_trained_on(trained: str) -> None:
    assert problems(GOOD, squares(trained)) == [f"{WON} is a training position"]


def test_key_is_the_same_for_a_board_its_mirror_image_and_another_order_of_moves() -> None:
    same = {key(squares(moves)[0].numpy()) for moves in ("0123", "2103", "6543", "4563")}
    assert len(same) == 1
    assert key(squares("0132")[0].numpy()) not in same


def test_candidates_keep_every_rule_and_leave_out_training_positions() -> None:
    drawn = list(itertools.islice(candidates(random.Random(0), set()), 300))
    assert drawn == list(itertools.islice(candidates(random.Random(0), set()), 300))
    boards = [squares(moves)[0].numpy() for moves in drawn]
    assert len({key(board) for board in boards}) == 300
    for moves in drawn:
        board = Board()
        for column in moves:
            board.play(int(column))
        assert len(moves) == 8 and not board.over and not board.winning_moves(0)
    trained = {key(board) for board in boards[:10]}
    assert list(itertools.islice(candidates(random.Random(0), trained), 290)) == drawn[10:]


def test_the_saved_list_has_250_openings_for_each_result() -> None:
    listed = json.loads(OPENINGS.read_text())
    results = [opening["result"] for opening in listed]
    assert {result: results.count(result) for result in results} == {
        "win": 250,
        "loss": 250,
        "draw": 250,
    }
