"""Checks the grading: who is counted as the winner, what a model plays and what it is shown."""

import random

from connect4 import Board, play_game
from grade import match, model_player, positions, tally, win_rate
from test_play import favouring


def column_0(board: Board, rng: random.Random) -> int:
    return 0


def column_1(board: Board, rng: random.Random) -> int:
    return 1


def test_play_game_gives_the_first_move_to_the_first_player() -> None:
    # Each player stacks its own column, so whoever moves first makes four up first.
    assert play_game(random.Random(0), column_0, column_1) == [0, 1, 0, 1, 0, 1, 0]
    assert play_game(random.Random(0), column_1, column_0) == [1, 0, 1, 0, 1, 0, 1]


def test_play_game_carries_on_from_an_opening() -> None:
    # After two moves the first player is next. After three, the second player is.
    assert play_game(random.Random(0), column_0, column_1, [6, 5]) == [6, 5, 0, 1, 0, 1, 0, 1, 0]
    game = play_game(random.Random(0), column_0, column_1, [6, 5, 6])
    assert game == [6, 5, 6, 1, 0, 1, 0, 1, 0, 1]


def test_match_counts_results_for_the_player_on_each_side() -> None:
    halves = match(column_0, column_1, games=10)
    assert halves == {
        "first": {"win": 5, "draw": 0, "loss": 0},
        "second": {"win": 0, "draw": 0, "loss": 5},
    }
    assert win_rate(halves) == 0.5


def test_tally_counts_results_for_the_player_moving_first() -> None:
    assert tally(column_0, column_1, games=3) == {"win": 3, "draw": 0, "loss": 0}


def test_match_counts_a_full_board_as_a_draw() -> None:
    # Columns 0, 1, 4 and 5 stack as X O X O X O; columns 2, 3 and 6 as O X O X O X.
    draw = [c for a, b in ((0, 2), (1, 3), (4, 6)) for c in [a, b, b, a] * 3] + [5] * 6

    def scripted(board: Board, rng: random.Random) -> int:
        return draw[len(board.moves)]

    assert match(scripted, scripted, games=2) == {
        "first": {"win": 0, "draw": 1, "loss": 0},
        "second": {"win": 0, "draw": 1, "loss": 0},
    }


def test_model_player_plays_the_legal_column_the_model_rates_highest() -> None:
    board = Board()
    for column in [0] * 6:
        board.play(column)
    assert model_player(favouring(6, first=0, second=4))(board, random.Random(0)) == 4


def test_positions_are_the_boards_before_each_move() -> None:
    # Player 0 plays the bottom of column 0 (bit 0), then player 1 plays on top of it (bit 1).
    assert positions([[0, 0, 6], []]) == [[(0, 0), (1, 0), (1, 2)], []]
