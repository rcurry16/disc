"""Checks disc.js, the model in JavaScript, against the model in Python."""

import json
import shutil
import subprocess
from pathlib import Path

import pytest

from connect4 import play_games, win_or_block
from model import load
from play import DISC, respond

HERE = Path(__file__).parent
SAFETENSORS = DISC.with_suffix(".safetensors")
# Reads games from standard input and prints what disc.js answers for each, or its error.
SCRIPT = """
import { readFileSync } from "node:fs";
import { load, respond } from "./disc.js";
const bytes = readFileSync(process.argv[1]);
const model = load(bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength));
const answer = (moves) => {
  try { return respond(model, moves); } catch (error) { return { error: error.message }; }
};
console.log(JSON.stringify(JSON.parse(readFileSync(0, "utf8")).map(answer)));
"""

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="needs Node.js")


def from_javascript(games: list[object]) -> list[dict[str, object]]:
    """What disc.js answers for each game, with Disc's weights."""
    done = subprocess.run(
        ["node", "--input-type=module", "-e", SCRIPT, str(SAFETENSORS)],
        input=json.dumps(games),
        capture_output=True,
        text=True,
        check=True,
        cwd=HERE,
    )
    return json.loads(done.stdout)


def test_disc_js_answers_as_the_python_model_does() -> None:
    games = play_games(5, seed=3, choose=win_or_block)
    positions = [game[:length] for game in games for length in range(len(game) + 1)]
    net = load(DISC)
    answers = from_javascript(list(positions))
    assert len(answers) == len(positions) > 100
    for moves, answer in zip(positions, answers, strict=True):
        expected = respond(net, moves)
        assert answer == {
            "over": expected["over"],
            "winner": expected["winner"],
            "choice": expected["choice"],
            "columns": pytest.approx(expected["columns"], abs=1e-5),
            "end": pytest.approx(expected["end"], abs=1e-5),
        }
    assert sum(1 for answer in answers if answer["over"]) == 5


def test_disc_js_rejects_games_that_break_the_rules() -> None:
    won = [0, 1, 0, 1, 0, 1, 0]
    answers = from_javascript([[7], [-1], [0] * 7, [*won, 2], "33", [1.5], [0] * 43])
    assert [answer.get("error") for answer in answers] == [
        "column 7 is not a legal move",
        "column -1 is not a legal move",
        "column 0 is not a legal move",
        "column 2 is not a legal move",
        "moves must be a list of at most 42 columns",
        "column 1.5 is not a legal move",
        "moves must be a list of at most 42 columns",
    ]
