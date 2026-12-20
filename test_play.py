"""Checks the game server: what the model is asked, what it chooses and what the page gets back."""

import http.client
import json
import threading
import urllib.error
import urllib.request
from collections.abc import Iterator
from http.server import ThreadingHTTPServer

import pytest
import torch

from model import END, LENGTH, BoardModel
from play import DISC, handler, respond, think
from test_model import WIN, FixedModel


def favouring(position: int, first: int, second: int) -> FixedModel:
    """A model that, at one position, rates one column highest and another second."""
    scores = torch.zeros(1, LENGTH, END + 1)
    scores[0, position, first], scores[0, position, second] = 3.0, 2.0
    return FixedModel(scores)


def test_think_reads_the_position_after_the_last_move() -> None:
    probability = think(favouring(2, first=5, second=1), [3, 3])
    assert len(probability) == END + 1
    assert sum(probability) == pytest.approx(1.0, abs=1e-6)
    assert max(range(END + 1), key=lambda token: probability[token]) == 5


def test_respond_chooses_the_columns_the_model_rates_highest() -> None:
    reply = respond(favouring(2, first=5, second=1), [3, 3])
    assert (reply["over"], reply["winner"], reply["choice"]) == (False, None, 5)


def test_respond_never_chooses_a_full_column() -> None:
    reply = respond(favouring(6, first=0, second=4), [0] * 6)
    assert reply["choice"] == 4


def test_respond_reports_a_finished_game() -> None:
    reply = respond(favouring(len(WIN), first=END, second=0), WIN)
    assert (reply["over"], reply["winner"], reply["choice"]) == (True, 0, None)
    assert reply["end"] == pytest.approx(0.600, abs=0.001)  # e^3 / (e^3 + e^2 + 6)


@pytest.mark.parametrize("moves", [[0] * 7, [7], [WIN + [0]][0], "33", [0.5]])
def test_respond_rejects_games_that_break_the_rules(moves: object) -> None:
    with pytest.raises(ValueError):
        respond(favouring(0, first=0, second=1), moves)  # pyright: ignore[reportArgumentType]


@pytest.fixture
def url() -> Iterator[str]:
    models = {"one": favouring(2, first=5, second=1), "other": favouring(2, first=0, second=1)}
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(models))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_port}"
    server.shutdown()
    server.server_close()


def post(url: str, body: bytes) -> tuple[int, bytes]:
    request = urllib.request.Request(url + "/think", data=body, method="POST")
    try:
        with urllib.request.urlopen(request) as reply:
            return reply.status, reply.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


@pytest.mark.parametrize(("model", "choice"), [("one", 5), ("other", 0)])
def test_the_server_answers_with_the_model_that_was_asked_for(
    url: str, model: str, choice: int
) -> None:
    status, body = post(url, json.dumps({"moves": [3, 3], "model": model}).encode())
    assert status == 200
    assert json.loads(body)["choice"] == choice


def test_the_server_lists_its_models_by_name_and_size() -> None:
    models = {"Disc": BoardModel(blocks=2, width=64)}
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler(models))
    threading.Thread(target=server.serve_forever, daemon=True).start()
    with urllib.request.urlopen(f"http://127.0.0.1:{server.server_port}/models") as reply:
        listing = json.loads(reply.read())
    server.shutdown()
    server.server_close()
    assert listing == [{"id": "Disc", "name": "Disc", "parameters": 103240}]


@pytest.mark.parametrize(
    "body",
    [
        b'{"moves": [9], "model": "one"}',
        b'{"moves": [3], "model": "chess"}',
        b'{"moves": [3]}',
        b"{}",
        b"not json",
        b"[1, 2]",
    ],
)
def test_the_server_refuses_a_bad_request(url: str, body: bytes) -> None:
    status, _ = post(url, body)
    assert status == 400


@pytest.mark.parametrize("length", ["10000000", "-1"])
def test_the_server_refuses_a_request_that_claims_a_size_it_could_not_be(
    url: str, length: str
) -> None:
    connection = http.client.HTTPConnection(url.removeprefix("http://"), timeout=2)
    connection.putrequest("POST", "/think")
    connection.putheader("Content-Length", length)
    connection.endheaders()
    connection.send(b'{"moves": [3], "model": "one"}')
    assert connection.getresponse().status == 400
    connection.close()


def test_the_server_serves_the_page(url: str) -> None:
    with urllib.request.urlopen(url + "/") as reply:
        page = reply.read().decode()
    assert reply.status == 200
    assert "<title>Connect Four against a tiny transformer</title>" in page
    assert 'fetch("/think"' in page
    assert '<ol id="history"></ol>' in page
    assert 'fetch("/models")' in page
    assert "<fieldset>" not in page  # the page plays one model, so it has no picker
    assert DISC.name == "disc.pt"
