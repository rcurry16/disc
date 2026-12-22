"""Checks the games against the perfect player: who plays which side, and what counts as kept."""

import random

import pytest

import benchmark
from benchmark import GROUPS, disc_result, play_groups, player_named, summary
from connect4 import Board
from openings import Opening
from perfect import column_scores, perfect_player

# Late positions from the dataset, so the games are quick. An even number of moves has been played.
WIN = "353332330220"
DRAW = "33420133446535422013"
LOSS = "24224232233041164440"


def worst_player(board: Board, rng: random.Random) -> int:
    """Play the column with the lowest score."""
    scores = column_scores(board)
    return min(scores, key=lambda column: scores[column])


@pytest.mark.parametrize(
    ("moves", "moves_next", "kept", "thrown_away"),
    [
        (WIN, True, "win", "loss"),
        (LOSS, False, "win", "loss"),
        (DRAW, True, "draw", "loss"),
        (DRAW, False, "draw", "loss"),
    ],
)
def test_a_result_is_counted_for_disc_on_each_side(
    moves: str, moves_next: bool, kept: str, thrown_away: str
) -> None:
    rng = random.Random(0)
    assert disc_result(perfect_player, moves, moves_next, rng) == kept
    assert disc_result(worst_player, moves, moves_next, rng) == thrown_away


def test_the_perfect_player_plays_the_side_that_disc_does_not() -> None:
    turns = []

    def notes_its_turns(board: Board, rng: random.Random) -> int:
        turns.append(len(board.moves))
        return perfect_player(board, rng)

    disc_result(notes_its_turns, DRAW, True, random.Random(0))
    assert turns == list(range(20, 42, 2))
    turns.clear()
    disc_result(notes_its_turns, DRAW, False, random.Random(0))
    assert turns == list(range(21, 42, 2))


def test_groups_give_disc_the_openings_it_can_still_keep(monkeypatch: pytest.MonkeyPatch) -> None:
    openings: list[Opening] = [
        {"moves": WIN, "result": "win"},
        {"moves": DRAW, "result": "draw"},
        {"moves": LOSS, "result": "loss"},
    ]
    kept = play_groups("perfect", openings)
    assert [kept[group] for group in GROUPS] == [["win"], ["win"], ["draw"], ["draw"]]
    monkeypatch.setattr(benchmark, "player_named", lambda name: worst_player)
    thrown_away = play_groups("worst", openings)
    assert [thrown_away[group] for group in GROUPS] == [["loss"]] * 4


def test_summary_counts_a_draw_as_kept_only_from_a_drawn_opening() -> None:
    won_next, won_second, drawn_next, drawn_second = GROUPS
    report = summary(
        {
            won_next: ["win", "win", "win", "draw"],
            won_second: ["win", "draw", "draw", "loss"],
            drawn_next: ["draw", "draw", "loss", "loss"],
            drawn_second: ["loss", "loss", "loss", "loss"],
        }
    )
    assert report == {
        won_next: {"win": 3, "draw": 1, "loss": 0, "kept": 0.75},
        won_second: {"win": 1, "draw": 2, "loss": 1, "kept": 0.25},
        drawn_next: {"win": 0, "draw": 2, "loss": 2, "kept": 0.5},
        drawn_second: {"win": 0, "draw": 0, "loss": 4, "kept": 0.0},
        "all games": {"win": 4, "draw": 5, "loss": 7, "kept": 0.375},
    }


def test_player_named_gives_the_search_and_the_perfect_player() -> None:
    assert getattr(player_named("search"), "__name__", None) == "looks_ahead(6)"
    assert player_named("perfect") is perfect_player
    with pytest.raises(FileNotFoundError):
        player_named("no-such-file.pt")
