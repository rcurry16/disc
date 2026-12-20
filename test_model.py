"""Checks the model: its inputs, its size, its losses and how its choices are graded."""

import math
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file
from torch import nn
from torch.nn import functional as F

from connect4 import COLUMNS, Board, look_ahead, play_games, win_or_block
from model import (
    END,
    FULL,
    LENGTH,
    START,
    BoardModel,
    best_columns,
    choices,
    encode,
    full_columns,
    grade_search,
    load,
    losing_columns,
    losing_loss,
    search_scores,
    soft_loss,
)

WIN = [0, 6, 1, 6, 2, 6, 3]  # player 0 wins across the bottom row
FILL = [0, 0, 0, 0, 0, 0, 1]  # column 0 fills up, then one more move


def parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def test_encode_adds_start_and_fills_the_rest_with_end() -> None:
    inputs = encode([WIN])
    assert inputs.shape == (1, LENGTH)
    assert inputs[0, :8].tolist() == [START, *WIN]
    assert set(inputs[0, 8:].tolist()) == {END}


def test_full_columns_are_marked_from_the_move_that_fills_them() -> None:
    full = full_columns([FILL, WIN])
    assert full.shape == (2, LENGTH, COLUMNS)
    assert not full[0, :6].any()
    assert full[0, 6].tolist() == [True] + [False] * (COLUMNS - 1)
    assert full[0, 7].tolist() == [True] + [False] * (COLUMNS - 1)
    assert not full[1].any()


def test_the_model_is_the_size_it_is_asked_to_be() -> None:
    assert parameters(BoardModel(blocks=2, width=64)) == 103240
    assert parameters(BoardModel(blocks=4, width=128)) == 798856
    assert parameters(BoardModel()) == 798856  # the defaults are Disc's size


def test_board_model_sees_the_board_from_the_side_about_to_move() -> None:
    boards = BoardModel().boards(encode([[3, 3, 4]]))[0]
    assert boards.shape == (LENGTH, 42)
    assert not boards[0].any()
    # Before move 2, player 0 is about to move: its piece is in square 3, the other in square 10.
    assert {i: v for i, v in enumerate(boards[2].tolist()) if v} == {3: 1, 10: 2}
    # Before move 3, player 1 is about to move, so the same pieces swap sides.
    assert {i: v for i, v in enumerate(boards[3].tolist()) if v} == {3: 2, 10: 1, 4: 2}


def test_board_model_ignores_the_order_of_the_moves() -> None:
    torch.manual_seed(0)
    one, other = encode([[0, 1, 2, 3], [2, 1, 0, 3]]), encode([[2, 3, 0, 1]])
    board = BoardModel(blocks=2, width=64)
    assert torch.allclose(board(one)[0, 4], board(one)[1, 4], atol=1e-6)
    assert torch.allclose(board(one)[0, 4], board(other)[0, 4], atol=1e-6)
    assert not torch.allclose(board(one)[0, 4], board(one)[0, 3], atol=1e-3)


def test_board_model_handles_a_game_that_fills_the_last_column() -> None:
    boards = BoardModel().boards(encode([[6, 6, 6, 6, 6, 6, 0]]))[0]
    assert boards[7].nonzero().flatten().tolist() == [0, 6, 13, 20, 27, 34, 41]
    assert torch.equal(boards[7], boards[41])  # no more pieces arrive, and both are player 1's view


def test_board_model_cannot_see_later_moves() -> None:
    torch.manual_seed(0)
    model = BoardModel(blocks=2, width=64)
    inputs = encode([WIN])
    changed = inputs.clone()
    changed[0, 5:8] = 4
    assert torch.equal(model(inputs)[0, :5], model(changed)[0, :5])
    assert not torch.equal(model(inputs)[0, 5], model(changed)[0, 5])


@pytest.mark.parametrize(("blocks", "width", "size"), [(3, 64, 153032), (2, 128, 403080)])
def test_load_rebuilds_a_saved_model_at_the_size_its_file_holds(
    tmp_path: Path, blocks: int, width: int, size: int
) -> None:
    torch.manual_seed(0)
    saved = BoardModel(blocks=blocks, width=width)
    torch.save(saved.state_dict(), tmp_path / "saved.pt")
    loaded = load(tmp_path / "saved.pt")
    assert parameters(loaded) == size
    assert not loaded.training
    inputs = encode([[3, 3]])
    with torch.no_grad():
        assert torch.equal(loaded(inputs), saved.eval()(inputs))
        assert not torch.equal(loaded(inputs), BoardModel(blocks=blocks, width=width)(inputs))


def test_load_reads_the_safetensors_format_as_it_reads_pytorch_s(tmp_path: Path) -> None:
    torch.manual_seed(0)
    saved = BoardModel(blocks=2, width=32)
    torch.save(saved.state_dict(), tmp_path / "saved.pt")
    save_file(saved.state_dict(), tmp_path / "saved.safetensors")
    inputs = encode([[3, 3, 2]])
    with torch.no_grad():
        answers = load(tmp_path / "saved.safetensors")(inputs)
        assert torch.equal(answers, load(tmp_path / "saved.pt")(inputs))
        assert torch.equal(answers, saved.eval()(inputs))


def test_load_refuses_a_file_that_is_not_this_model_s_weights(tmp_path: Path) -> None:
    state = BoardModel(blocks=1, width=8).state_dict()
    del state["place.weight"]
    torch.save(state, tmp_path / "other.pt")
    with pytest.raises(RuntimeError, match="place.weight"):
        load(tmp_path / "other.pt")


class FixedModel(nn.Module):
    """Stands in for a trained model by returning scores chosen in the test."""

    def __init__(self, scores: torch.Tensor) -> None:
        super().__init__()
        self.scores = scores

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.scores


BLOCK = [0, 6, 1, 5, 2, 3, 6]  # player 1 must block column 3, then player 0 must block column 4


def test_search_scores_cover_every_position_and_stop_when_the_game_does() -> None:
    scores = search_scores([WIN, FILL], depth=2)
    assert scores.shape == (2, LENGTH, COLUMNS)
    # Player 0 wins in column 3. Player 1 has three up in column 6, so any other column but 6 loses.
    assert scores[0, 6].tolist() == [-1, -1, -1, 2, -1, -1, 0]
    assert scores[0, 5].tolist() == [-1, -1, -1, 0, -1, -1, -1]  # player 1 must block it
    assert (scores[0, 7:] == FULL).all()
    assert scores[1, 6].tolist() == [FULL, 0, 0, 0, 0, 0, 0]  # column 0 is full
    assert torch.equal(scores, search_scores([WIN, FILL], depth=2, workers=2))


def test_best_columns_share_the_answer_between_the_top_columns() -> None:
    best = best_columns(search_scores([WIN, FILL], depth=2))
    assert best.shape == (2, LENGTH, COLUMNS)
    assert best[0, 0].tolist() == pytest.approx([1 / 7] * 7)
    assert best[0, 5].tolist() == [0, 0, 0, 1, 0, 0, 0]
    assert not best[0, 7:].any()  # the game is over, so no column can be played
    assert best[1, 6].tolist() == pytest.approx([0] + [1 / 6] * 6)


def test_soft_loss_matches_the_usual_loss_when_each_label_is_one_token() -> None:
    torch.manual_seed(0)
    targets = torch.randint(END + 1, (2, 8))
    targets[1, 5:] = -1  # ignored
    scores = torch.randn(2, 8, END + 1)
    labels = F.one_hot(targets.clamp(min=0), END + 1) * (targets >= 0).unsqueeze(-1)
    usual = F.cross_entropy(scores.flatten(0, 1), targets.flatten(), ignore_index=-1)
    assert soft_loss(scores, labels.float()).item() == pytest.approx(usual.item(), abs=1e-6)
    assert labels.sum().item() == 13


def test_losing_columns_are_marked_only_where_another_column_does_not_lose() -> None:
    losing = losing_columns(search_scores([WIN], depth=2))
    assert losing.shape == (1, LENGTH, COLUMNS)
    assert losing[0, 6].nonzero().flatten().tolist() == [0, 1, 2, 4, 5]
    assert losing[0, 5].nonzero().flatten().tolist() == [0, 1, 2, 4, 5, 6]  # only 3 blocks
    assert losing.sum().item() == 11  # nothing loses earlier, and the game is over after
    every_column_loses = torch.tensor([[[-1, -3, FULL, -1, -1, -1, -1]]])
    assert not losing_columns(every_column_loses).any()


def test_losing_loss_is_the_cost_of_the_probability_on_losing_columns() -> None:
    losing = torch.zeros(1, 3, COLUMNS, dtype=torch.bool)
    losing[0, 0, [0, 1]] = losing[0, 1, 2] = True
    scores = torch.zeros(1, 3, END + 1)
    # Even scores put 2/8 on losing columns at the first position and 1/8 at the second. The third
    # has none marked, so it is left out of the average.
    expected = -(math.log(6 / 8) + math.log(7 / 8)) / 2
    assert losing_loss(scores, losing).item() == pytest.approx(expected, abs=1e-6)
    scores[0, 0, [0, 1]] = scores[0, 1, 2] = -1000.0
    assert losing_loss(scores, losing).item() == 0.0
    assert losing_loss(scores, torch.zeros_like(losing)).item() == 0.0


def test_choices_and_their_grades_follow_the_top_legal_column() -> None:
    scores = torch.zeros(1, LENGTH, END + 1)
    scores[0, 5, 3] = scores[0, 6, 0] = 1000.0  # blocks at move 5, plays column 0 at move 6
    model = FixedModel(scores)
    assert choices(model, [BLOCK])[0, 5:7].tolist() == [3, 0]
    searched = search_scores([BLOCK], depth=2)
    graded = grade_search(model, [BLOCK], searched)
    # Eight positions, as the game is not over after its seven moves. With even scores the top
    # choice is column 0, which is top-scoring at the first five. At move 5 it blocks, which is
    # right. At move 6 it fails to block, and at move 7 it misses a win in column 4.
    assert graded["top_scoring"] == 0.75
    assert graded["keeps_result"] == 0.75
    assert graded["avoidable_loss"] == 0.5
    only_last = torch.zeros(1, LENGTH, dtype=torch.bool)
    only_last[0, 6] = True
    assert grade_search(model, [BLOCK], searched, only_last) == {
        "top_scoring": 0.0,
        "keeps_result": 0.0,
        "avoidable_loss": 1.0,
    }


def test_choices_never_pick_a_full_column() -> None:
    scores = torch.zeros(1, LENGTH, END + 1)
    scores[0, 6, 0], scores[0, 6, 4] = 3.0, 2.0  # column 0 is full by then
    assert choices(FixedModel(scores), [FILL])[0, 6].item() == 4


def test_search_scores_are_exact_once_few_enough_squares_are_empty() -> None:
    games = [game for game in play_games(60, seed=6, choose=win_or_block) if len(game) > 36]
    shallow = search_scores(games, depth=2)
    exact = search_scores(games, depth=2, exact=8)
    assert len(games) == 5
    assert torch.equal(shallow[:, :34], exact[:, :34])  # more than 8 squares are empty
    assert not torch.equal(shallow[:, 34:], exact[:, 34:])
    for i, game in enumerate(games):
        board = Board()
        for column in game[:35]:
            board.play(column)
        to_the_end = look_ahead(board, 7)  # seven squares are empty
        assert exact[i, 35].tolist() == [to_the_end.get(c, FULL) for c in range(COLUMNS)]
