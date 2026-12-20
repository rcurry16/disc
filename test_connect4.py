"""Checks the Connect Four rules and the random games."""

import random

import pytest

from connect4 import (
    COLUMNS,
    ROWS,
    Board,
    look_ahead,
    looks_ahead,
    play_game,
    play_games,
    win_or_block,
)

# Player 1 has three across on the second row, in columns 0 to 2. Column 3 is empty.
# If player 0 plays column 3, player 1 can play on top of it and win.
GIFT = [0, 2, 1, 0, 6, 1, 6, 2]


def play(moves: list[int]) -> Board:
    board = Board()
    for column in moves:
        board.play(column)
    return board


@pytest.mark.parametrize(
    ("moves", "winner", "line"),
    [
        ([0, 6, 1, 6, 2, 6, 3], 0, "across"),  # the bottom row
        ([0, 3, 1, 3, 2, 3, 6, 3], 1, "up"),  # column 3
        ([0, 1, 1, 2, 2, 3, 2, 3, 3, 6, 3], 0, "diagonal"),  # rising to the right
        ([3, 2, 2, 1, 1, 0, 1, 0, 0, 6, 0], 0, "diagonal"),  # rising to the left
    ],
)
def test_four_in_a_row_wins_in_every_direction(moves: list[int], winner: int, line: str) -> None:
    assert play(moves[:-1]).winner is None
    board = play(moves)
    assert board.winner == winner
    assert board.lines == {line}
    assert board.over
    assert board.legal_moves() == []


def test_three_in_a_row_does_not_win() -> None:
    board = play([0, 6, 1, 6, 2])
    assert board.winner is None
    assert board.legal_moves() == list(range(COLUMNS))


def test_a_full_column_cannot_be_played() -> None:
    board = play([0, 0, 0, 0, 0, 0])
    assert board.full_columns() == [0]
    assert board.legal_moves() == [1, 2, 3, 4, 5, 6]
    with pytest.raises(ValueError, match="column 0 is not a legal move"):
        board.play(0)


def test_a_full_board_with_no_winner_is_a_draw() -> None:
    # Columns 0, 1, 4 and 5 stack as X O X O X O; columns 2, 3 and 6 as O X O X O X.
    moves = [c for a, b in ((0, 2), (1, 3), (4, 6)) for c in [a, b, b, a] * 3] + [5] * 6
    board = play(moves)
    assert len(board.moves) == ROWS * COLUMNS
    assert board.winner is None
    assert board.over


def test_random_games_follow_the_rules_and_end_when_the_game_does() -> None:
    rng = random.Random(1)
    for _ in range(200):
        game = play_game(rng)
        assert play(game).over
        assert not play(game[:-1]).over


def test_random_games_are_distinct_and_repeatable() -> None:
    games = play_games(500, seed=3)
    assert len({tuple(game) for game in games}) == 500
    assert games == play_games(500, seed=3)


def test_winning_moves_finds_every_column_that_makes_four() -> None:
    board = play([1, 6, 2, 6, 3, 6])  # player 0 has three across, open at both ends
    assert board.winning_moves(0) == [0, 4]
    assert board.winning_moves(1) == [6]


def test_win_or_block_takes_a_win_before_it_blocks() -> None:
    rng = random.Random(0)
    both_can_win = play([1, 6, 2, 6, 3, 6, 5])
    assert both_can_win.winning_moves(0) == [0, 4]
    assert {win_or_block(both_can_win, rng) for _ in range(20)} == {6}


def test_win_or_block_blocks_when_it_cannot_win() -> None:
    rng = random.Random(0)
    must_block = play([0, 6, 1, 5, 2])  # player 0 threatens column 3; player 1 has no win
    assert {win_or_block(must_block, rng) for _ in range(20)} == {3}


def test_gives_win_finds_the_column_that_hands_over_a_win() -> None:
    board = play(GIFT)
    assert board.winning_moves(0) == board.winning_moves(1) == []
    assert [c for c in range(COLUMNS) if board.gives_win(c)] == [3]


def test_gives_win_is_false_for_the_top_of_a_column() -> None:
    board = play([3, 3, 3, 3, 3])
    assert not board.gives_win(3)


def test_careful_games_never_miss_a_win() -> None:
    rng = random.Random(2)
    for _ in range(100):
        game = play_game(rng, win_or_block)
        for cut in range(len(game)):
            wins = play(game[:cut]).winning_moves(cut % 2)
            assert not wins or game[cut] in wins


def slow_look_ahead(moves: list[int], depth: int) -> dict[int, int]:
    """look_ahead written the plain way: replay every line of play on a Board, with no shortcuts."""

    def best(moves: list[int], depth: int) -> int:
        board = play(moves)
        if not board.legal_moves():
            return 0
        if board.winning_moves(len(moves) % 2):
            return depth
        if depth == 1:
            return 0
        return max(-best([*moves, c], depth - 1) for c in board.legal_moves())

    board = play(moves)
    wins = board.winning_moves(len(moves) % 2)
    return {
        c: depth if c in wins else 0 if depth == 1 else -best([*moves, c], depth - 1)
        for c in board.legal_moves()
    }


def test_look_ahead_agrees_with_a_plain_search_of_every_line() -> None:
    rng, checked = random.Random(4), 0
    for game in play_games(12, seed=4, choose=win_or_block):
        for cut in rng.sample(range(len(game)), 3):
            assert look_ahead(play(game[:cut]), 4) == slow_look_ahead(game[:cut], 4)
            checked += 1
    assert checked == 36


def test_look_ahead_one_and_two_moves_match_the_simple_rules() -> None:
    for game in play_games(30, seed=5, choose=win_or_block):
        for cut in range(len(game)):
            board, mover = play(game[:cut]), cut % 2
            one, two = look_ahead(board, 1), look_ahead(board, 2)
            assert [c for c in one if one[c] == 1] == board.winning_moves(mover)
            if not board.winning_moves(mover) and not board.winning_moves(1 - mover):
                assert [c for c in two if two[c] < 0] == [
                    c for c in board.legal_moves() if board.gives_win(c)
                ]


def test_look_ahead_sees_the_mistakes_from_four_games_ryan_won() -> None:
    files = "ABCDEFG"

    def scores(moves: str, depth: int) -> dict[str, int]:
        board = play([files.index(move) for move in moves])
        return {files[c]: score for c, score in look_ahead(board, depth).items()}

    # Game 1: B lets the other player make three across with both ends open.
    setup = scores("DCAEFGDADDC", 4)
    assert setup["B"] == setup["C"] == -1
    assert setup["E"] == 0
    assert set(scores("DCAEFGDADDC", 2).values()) == {0}
    # Game 2: the model had a win in C and did not take it.
    assert scores("BBGDCBDDCDFEEFFEG", 2) == {
        "A": 0,
        "B": 0,
        "C": 2,
        "D": 0,
        "E": 0,
        "F": 0,
        "G": 0,
    }
    # Games 3 and 4: E hands over a win on top of it.
    assert [c for c, s in scores("ABDGBDDDEDCFCDBCBBACAAFBGFEFGGF", 2).items() if s < 0] == ["E"]
    assert [c for c, s in scores("GBBECCBDDBCBD", 2).items() if s < 0] == ["E"]


def test_looks_ahead_plays_only_top_scoring_columns() -> None:
    rng, board = random.Random(0), play(GIFT)
    assert {looks_ahead(2)(board, rng) for _ in range(200)} == {0, 1, 2, 4, 5, 6}
    must_block = play([0, 6, 1, 5, 2])
    assert {looks_ahead(2)(must_block, rng) for _ in range(20)} == {3}


def test_bits_puts_each_player_s_pieces_in_their_own_number() -> None:
    assert play([0, 0, 6]).bits() == (1 | 1 << 42, 2)
