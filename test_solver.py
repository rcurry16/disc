"""Checks the solved positions: how they are read, and how the model trains on them."""

import hashlib
import io
from pathlib import Path

import numpy as np
import pytest
import torch

import solver
from connect4 import COLUMNS, Board, look_ahead, play_games
from model import END, FULL, BoardModel, encode, load, losing_columns, search_scores
from solver import (
    Positions,
    grade_positions,
    mirror,
    parse,
    train_on_positions,
    winning_columns,
    without,
)

# Three rows copied from the dataset. The scores are from the other player's side.
EMPTY = ("-", ["2", "1", "0", "-1", "0", "1", "2"])
EARLY = ("353332330220", ["-4", "-4", "-4", "!", "-4", "-4", "-1"])
LATE = ("42122432310355362311132464465646610000", ["0", "!", "!", "!", "!", "2", "!"])


def read(*rows: tuple[str, list[str]]) -> Positions:
    """The rows as load would return them."""
    return parse([state for state, _ in rows], np.array([s for _, n in rows for s in n], object))


def from_games(games: list[list[int]]) -> tuple[Positions, torch.Tensor]:
    """Every position of these games, scored by a search two moves ahead, and the final boards."""
    boards = BoardModel().boards(encode(games))
    scores = search_scores(games, depth=2)
    going = (scores > FULL).any(dim=-1)
    ends = torch.tensor([len(game) for game in games])
    final = boards[torch.arange(len(games)), ends]
    return Positions(boards[going].to(torch.int8), scores[going]), final


def test_parse_turns_the_scores_to_the_side_of_the_player_to_move() -> None:
    scores = read(EMPTY, EARLY, LATE).scores
    assert scores[0].tolist() == [-2, -1, 0, 1, 0, -1, -2]  # only the centre wins
    assert scores[1].tolist() == [4, 4, 4, FULL, 4, 4, 1]
    board = Board()
    for column in LATE[0]:
        board.play(int(column))
    to_the_end = look_ahead(board, 4)  # four squares are empty
    assert to_the_end[0] == 0 and to_the_end[5] < 0
    assert scores[2].tolist() == [0, FULL, FULL, FULL, FULL, -2, FULL]


def test_parse_lays_out_the_board_as_the_model_does() -> None:
    squares = read(EMPTY, EARLY, LATE).squares
    assert not squares[0].any()
    for row, (state, _) in zip(squares[1:], (EARLY, LATE), strict=True):
        moves = [int(column) for column in state]
        assert torch.equal(row.long(), BoardModel().boards(encode([moves]))[0, len(moves)])


def test_the_model_answers_the_same_from_squares_as_from_moves() -> None:
    torch.manual_seed(0)
    model = BoardModel(blocks=2, width=64)
    moves = [int(column) for column in EARLY[0]]
    from_squares = model.answers(read(EARLY).squares.long())[0]
    assert torch.allclose(from_squares, model(encode([moves]))[0, len(moves)], atol=1e-6)


def test_mirror_flips_every_row() -> None:
    flipped = parse(["".join(str(6 - int(c)) for c in EARLY[0])], np.array(EARLY[1], object))
    assert torch.equal(mirror(read(EARLY).squares), flipped.squares)
    assert not torch.equal(read(EARLY).squares, flipped.squares)


def test_without_leaves_out_a_board_and_its_mirror_image() -> None:
    positions = read(EMPTY, EARLY, LATE)
    for board in (positions.squares[1:2], mirror(positions.squares[1:2])):
        left = without(positions, board.long())
        assert torch.equal(left.squares, positions.squares[[0, 2]])
        assert torch.equal(left.scores, positions.scores[[0, 2]])


@pytest.fixture
def source(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Stand in for the dataset's site, with one test file and one train file to fetch.

    The data folder is temporary and starts empty. Returns each address fetched, in order.
    """
    fetched = []

    def urlopen(url: str) -> io.BytesIO:
        fetched.append(url)
        return io.BytesIO(b"the " + url.rsplit("/", 1)[1].encode())

    files = {
        "test-0.parquet": hashlib.sha256(b"the test-0.parquet").hexdigest(),
        "train-0.parquet": hashlib.sha256(b"not the train-0.parquet").hexdigest(),
    }
    monkeypatch.setattr(solver, "DATA", tmp_path / "data")
    monkeypatch.setattr(solver, "SOURCE", "https://example.test/")
    monkeypatch.setattr(solver, "FILES", files)
    monkeypatch.setattr(solver.urllib.request, "urlopen", urlopen)
    return fetched


def test_download_fetches_the_missing_files_of_one_split_only_once(
    tmp_path: Path, source: list[str]
) -> None:
    solver.download("test")
    solver.download("test")
    assert source == ["https://example.test/test-0.parquet"]
    assert [path.name for path in (tmp_path / "data").iterdir()] == ["test-0.parquet"]
    assert (tmp_path / "data" / "test-0.parquet").read_bytes() == b"the test-0.parquet"


def test_download_keeps_nothing_if_a_file_is_not_the_one_expected(
    tmp_path: Path, source: list[str]
) -> None:
    with pytest.raises(SystemExit, match="train-0.parquet is not the file Disc was trained on"):
        solver.download("train")
    assert source == ["https://example.test/train-0.parquet"]
    assert list((tmp_path / "data").iterdir()) == []


def squares_after(moves: list[int]) -> torch.Tensor:
    """The board after these moves, as the player to move sees it. Shape: 42."""
    return BoardModel().boards(encode([moves]))[0, len(moves)]


def test_winning_columns_are_where_the_player_to_move_makes_four() -> None:
    across = [0, 0, 1, 1, 2, 2]  # the mover has the bottom of columns 0 to 2
    up = [6, 5, 6, 5, 6, 5]  # the mover has three in column 6, the other player three in column 5
    diagonal = [0, 1, 1, 2, 3, 2, 2, 3, 6, 3]  # the mover has (0, 0), (1, 1) and (2, 2)
    theirs = [0, 0, 1, 1, 2, 2, 6]  # the same three across, but the other player is to move
    full = [0, 1] * 3 + [1, 0] * 3  # two full columns and no line
    wins = winning_columns(
        torch.stack([squares_after(m) for m in (across, up, diagonal, theirs, full, [])])
    )
    assert [row.nonzero().flatten().tolist() for row in wins] == [[3], [6], [3], [], [], []]


def test_grade_positions_counts_each_measure() -> None:
    class Picks(BoardModel):
        """Always rates column 3 highest on the first board, 2 on the second and 0 on the rest."""

        def answers(self, squares: torch.Tensor) -> torch.Tensor:
            return torch.nn.functional.one_hot(torch.tensor([3, 2, 0, 0]), END + 1).float()

    positions = Positions(
        torch.stack(
            [
                squares_after([0, 0, 1, 1, 2, 2]),  # a win in column 3, taken
                squares_after([]),  # a draw, thrown away
                squares_after([]),  # lost whatever it plays
                squares_after([6, 5, 6, 5, 6, 5]),  # a win in column 6, missed for a slower win
            ]
        ).to(torch.int8),
        torch.tensor(
            [
                [-1, -1, -1, 18, 0, 0, 0],
                [0, 0, -2, -2, -2, -2, -2],
                [-5, -3, -3, -3, -3, -3, -3],
                [1, 1, 1, 1, 1, 1, 18],
            ],
            dtype=torch.int8,
        ),
    )
    assert grade_positions(Picks(blocks=1, width=8), positions) == {
        "positions": 4,
        "top_scoring": 1 / 4,
        "keeps_result": 3 / 4,
        "avoidable_loss": 1 / 2,
        "random_top_scoring": pytest.approx(5 / 14),
        "not_lost": 3,
        "keeps_result_not_lost": pytest.approx(2 / 3),
        "win_in_one": 2,
        "takes_win": 1 / 2,
    }


def test_training_learns_the_best_columns_and_the_end_and_the_penalty_avoids_losses() -> None:
    games = play_games(1500)
    positions, finished = from_games(games[:1350])
    held_back, held_back_ends = from_games(games[1350:])
    torch.manual_seed(0)
    before = grade_positions(BoardModel(blocks=2, width=64), held_back)
    losing = losing_columns(held_back.scores)
    on_losing = []
    for penalty in (False, True):
        torch.manual_seed(0)
        model = BoardModel(blocks=2, width=64)
        train_on_positions(model, positions, finished, steps=40, penalty=penalty)
        after = grade_positions(model, held_back)
        assert after["top_scoring"] > before["top_scoring"] + 0.02
        assert after["avoidable_loss"] < before["avoidable_loss"] - 0.05
        with torch.no_grad():
            going = model.answers(held_back.squares.long()).softmax(dim=-1)
            over = model.answers(held_back_ends).softmax(dim=-1)
        on_losing.append((going[:, :COLUMNS] * losing).sum(-1)[losing.any(-1)].mean().item())
        if not penalty:
            assert over[:, END].mean() > 2 * going[:, END].mean()  # only finished boards teach END
    without_penalty, with_penalty = on_losing
    assert with_penalty < without_penalty - 0.02


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple's GPU")
def test_the_gpu_trains_as_the_cpu_does_and_the_page_can_load_the_result(tmp_path) -> None:
    positions, finished = from_games(play_games(300)[:270])
    losses, models = [], []
    for device in ("cpu", "mps"):
        torch.manual_seed(0)
        model = BoardModel(blocks=2, width=64)
        losses.append(
            train_on_positions(model, positions, finished, steps=3, penalty=True, device=device)
        )
        models.append(model)
    assert losses[0] == pytest.approx(losses[1], rel=1e-3)
    assert all(weights.device.type == "cpu" for weights in models[1].parameters())
    torch.save(models[1].state_dict(), tmp_path / "gpu.pt")
    loaded = load(tmp_path / "gpu.pt")
    squares = positions.squares[:20].long()
    with torch.no_grad():
        assert torch.equal(loaded(encode([[3, 3]])), models[1](encode([[3, 3]])))
        assert torch.allclose(models[0].answers(squares), models[1].answers(squares), atol=0.02)
    assert positions.scores.shape[1] == COLUMNS
