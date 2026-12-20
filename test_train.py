"""Checks the training command: where it trains, what it saves and what it never replaces."""

import json
import sys
from pathlib import Path

import pytest
import torch

import model
import solver
import train
from model import BoardModel

TRAIN = train.train  # the real one. The fixture below puts a stand-in in its place.


@pytest.fixture(autouse=True)
def devices(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Stand in for training and grading, and save results in a temporary folder.

    Returns the device of each training run, in order.
    """
    used = []

    def stand_in(seed: int, device: str) -> tuple[BoardModel, int, float]:
        used.append(device)
        return BoardModel(blocks=1, width=8), 5, 0.5

    results = tmp_path / "results"
    results.mkdir()
    monkeypatch.setattr(train, "RESULTS", results)
    monkeypatch.setattr(train, "train", stand_in)
    monkeypatch.setattr(train, "grade", lambda net: {"win rate": 0.25})
    monkeypatch.setattr(sys, "argv", ["train.py", "1"])
    return used


def test_training_stops_before_it_starts_if_the_file_to_save_in_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, devices: list[str]
) -> None:
    saved = tmp_path / "saved.pt"
    saved.write_bytes(b"weights")
    monkeypatch.setattr(sys, "argv", ["train.py", "1", "1", str(saved)])
    with pytest.raises(SystemExit, match="saved.pt already exists"):
        train.main()
    assert devices == []
    assert saved.read_bytes() == b"weights"


def test_training_stops_before_it_starts_if_the_folder_to_save_in_is_missing(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, devices: list[str]
) -> None:
    saved = tmp_path / "missing" / "saved.pt"
    monkeypatch.setattr(sys, "argv", ["train.py", "1", "1", str(saved)])
    with pytest.raises(SystemExit, match="The folder .*missing does not exist"):
        train.main()
    assert devices == []


def test_training_stops_before_it_starts_if_the_seed_has_a_results_file(
    tmp_path: Path, devices: list[str]
) -> None:
    result = tmp_path / "results" / "board-solver-wide-long-seed1.json"
    result.write_bytes(b"an earlier result")
    with pytest.raises(
        SystemExit, match="results/board-solver-wide-long-seed1.json already exists"
    ):
        train.main()
    assert devices == []
    assert result.read_bytes() == b"an earlier result"


def test_the_results_file_holds_the_line_that_was_printed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    train.main()
    printed = capsys.readouterr().out
    parameters = sum(p.numel() for p in BoardModel(blocks=1, width=8).parameters())
    assert json.loads(printed) == {
        "seed": 1,
        "parameters": parameters,
        "positions learned from": 5,
        "win rate": 0.25,
    }
    result = tmp_path / "results" / "board-solver-wide-long-seed1.json"
    assert result.read_text() == printed
    assert printed.count("\n") == 1


@pytest.mark.parametrize(("arguments", "threads"), [(["2"], 4), (["2", "6"], 6)])
def test_training_uses_4_cpu_threads_unless_told_otherwise(
    arguments: list[str], threads: int, monkeypatch: pytest.MonkeyPatch
) -> None:
    used = []
    monkeypatch.setattr(torch, "set_num_threads", used.append)
    monkeypatch.setattr(sys, "argv", ["train.py", *arguments])
    train.main()
    assert used == [threads]


@pytest.mark.parametrize(
    ("available", "device", "message"),
    [(True, "mps", ""), (False, "cpu", "No Apple GPU found. Training on the CPU.\n")],
)
def test_training_uses_the_apple_gpu_if_there_is_one_and_otherwise_says_it_is_on_the_cpu(
    available: bool,
    device: str,
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    devices: list[str],
) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: available)
    train.main()
    assert devices == [device]
    assert capsys.readouterr().err == message


def test_training_loads_its_positions_before_it_plays_the_careful_games(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    def no_data(split: str) -> solver.Positions:
        raise RuntimeError(f"no {split} data")

    def too_early() -> None:
        raise AssertionError("the careful games were played before the positions were loaded")

    monkeypatch.setattr(solver, "load", no_data)
    monkeypatch.setattr(train, "careful_games", too_early)
    with pytest.raises(RuntimeError, match="no train data"):
        TRAIN(1)


def test_training_saves_the_model_in_both_formats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    net = BoardModel(blocks=1, width=8)
    monkeypatch.setattr(train, "train", lambda seed, device: (net, 5, 0.5))
    monkeypatch.setattr(sys, "argv", ["train.py", "1", "1", str(tmp_path / "saved.pt")])
    train.main()
    for name in ("saved.pt", "saved.safetensors"):
        state = model.load(tmp_path / name).state_dict()
        assert state.keys() == net.state_dict().keys()
        assert all(torch.equal(state[key], value) for key, value in net.state_dict().items())


def test_training_stops_before_it_starts_if_the_safetensors_file_exists(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, devices: list[str]
) -> None:
    (tmp_path / "saved.safetensors").write_bytes(b"weights")
    monkeypatch.setattr(sys, "argv", ["train.py", "1", "1", str(tmp_path / "saved.pt")])
    with pytest.raises(SystemExit, match="saved.safetensors already exists"):
        train.main()
    assert devices == []
    assert (tmp_path / "saved.safetensors").read_bytes() == b"weights"


def test_training_stops_before_it_starts_if_the_file_to_save_in_is_not_a_pt_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, devices: list[str]
) -> None:
    monkeypatch.setattr(sys, "argv", ["train.py", "1", "1", str(tmp_path / "saved.safetensors")])
    with pytest.raises(SystemExit, match="must end in .pt"):
        train.main()
    assert devices == []
