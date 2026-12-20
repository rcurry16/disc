"""Train Disc on positions scored by a perfect solver, then grade it.

Run with: uv run train.py <seed> [threads] [.pt file to save the model in]
The model is also saved next to that file in the safetensors format.
The grades are printed and saved in the results folder.
"""

import json
import sys
from pathlib import Path

import torch
from safetensors.torch import save_file

import solver
from grade import careful_games, grade
from model import BoardModel, encode

STEPS = 9000
THREADS = 4  # CPU threads, unless the command names another number
RESULTS = Path(__file__).parent / "results"


def train(seed: int, steps: int = STEPS, device: str = "mps") -> tuple[BoardModel, int, float]:
    """Train one model the way Disc was trained.

    It learns from the solver's training positions (see solver.py), on Apple's GPU unless another
    device is named. Positions that match a held-back position of grade.careful_games, or its
    mirror image, are left out. The solver's positions are never finished games, so the finished
    boards of the other careful games teach it END. The loss includes the penalty for losing
    columns.
    The seed sets the starting weights. Every seed sees the same batches in the same order.
    Returns the model, how many positions it learned from, and the average loss over the last
    100 steps.
    """
    positions = solver.load("train")  # first, so a failed download stops the run at once
    seen, unseen, fresh = careful_games()
    torch.manual_seed(seed)
    net = BoardModel(blocks=4, width=128)
    held_back = net.boards(encode(unseen))[fresh]
    solved = solver.without(positions, held_back)
    ends = torch.tensor([len(game) for game in seen])
    finished = net.boards(encode(seen))[torch.arange(len(seen)), ends]
    loss = solver.train_on_positions(
        net, solved, finished, steps=steps, penalty=True, device=device
    )
    return net.eval(), len(solved.squares) + len(finished), loss


def main() -> None:
    """Train one seed, save the model if a file is named, and print and save its grades as JSON.

    The model is saved twice: in the named .pt file, and next to it in the safetensors format.

    It trains on Apple's GPU if there is one, and otherwise on the CPU.
    """
    seed, save = int(sys.argv[1]), sys.argv[3] if len(sys.argv) > 3 else None
    if save and Path(save).suffix != ".pt":
        sys.exit(f"The file to save the model in must end in .pt, and {save} does not.")
    for path in [save, Path(save).with_suffix(".safetensors")] if save else []:
        if Path(path).exists():
            sys.exit(f"{path} already exists. Training never writes over a saved model.")
    if save and not Path(save).parent.is_dir():
        sys.exit(f"The folder {Path(save).parent} does not exist, so the model could not be saved.")
    result = RESULTS / f"board-solver-wide-long-seed{seed}.json"
    if result.exists():
        sys.exit(f"{result} already exists. Training never writes over a saved result.")
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cpu":
        print("No Apple GPU found. Training on the CPU.", file=sys.stderr)
    torch.set_num_threads(int(sys.argv[2]) if len(sys.argv) > 2 else THREADS)
    net, learned, _ = train(seed, device=device)
    if save:
        torch.save(net.state_dict(), save)
        save_file(net.state_dict(), Path(save).with_suffix(".safetensors"))
    parameters = sum(p.numel() for p in net.parameters())
    line = json.dumps(
        {"seed": seed, "parameters": parameters, "positions learned from": learned} | grade(net)
    )
    try:
        RESULTS.mkdir(exist_ok=True)
        result.write_text(line + "\n")
    finally:  # if either the save or the print fails, the other still has the grades
        print(line)


if __name__ == "__main__":
    main()
