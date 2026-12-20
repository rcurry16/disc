"""Play Connect Four against Disc, the finished model, in a web page. Run with: uv run play.py"""

import json
import sys
import webbrowser
from collections.abc import Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import torch
from torch import nn

from connect4 import COLUMNS, ROWS, Board
from model import END, encode, load

HERE = Path(__file__).parent
DISC = HERE / "disc.pt"  # the weights file the page plays
LIMIT = 10_000  # the most bytes a request may hold. A full game is under 200


@torch.no_grad()
def think(model: nn.Module, moves: list[int]) -> list[float]:
    """The model's probabilities for the next token: the seven columns, then END."""
    return model(encode([moves]))[0, len(moves)].softmax(dim=-1).tolist()


def respond(model: nn.Module, moves: list[int]) -> dict[str, object]:
    """Check a game so far and say what the model thinks comes next.

    choice is the legal column the model rates highest, or None once the game is over.
    Raises ValueError if the moves are not a legal game.
    """
    if not isinstance(moves, list) or len(moves) > ROWS * COLUMNS:
        raise ValueError("moves must be a list of at most 42 columns")
    board = Board()
    for column in moves:
        board.play(column)
    probability = think(model, moves)
    legal = board.legal_moves()
    return {
        "over": board.over,
        "winner": board.winner,
        "columns": probability[:COLUMNS],
        "end": probability[END],
        "choice": max(legal, key=lambda column: probability[column]) if legal else None,
    }


def handler(models: Mapping[str, nn.Module]) -> type[BaseHTTPRequestHandler]:
    """A request handler that serves the page and answers for these models, keyed by name."""
    listing = [
        {"id": name, "name": name, "parameters": sum(p.numel() for p in model.parameters())}
        for name, model in models.items()
    ]

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/":
                self._send(200, "text/html; charset=utf-8", (HERE / "play.html").read_bytes())
            elif self.path == "/models":
                self._send(200, "application/json", json.dumps(listing).encode())
            else:
                self.send_error(404)

        def do_POST(self) -> None:
            if self.path != "/think":
                self.send_error(404)
                return
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 <= length <= LIMIT:
                    raise ValueError(f"a request must be at most {LIMIT} bytes")
                body = json.loads(self.rfile.read(length))
                reply = respond(models[body["model"]], body["moves"])
            except (ValueError, KeyError, TypeError) as error:
                self._send(400, "text/plain; charset=utf-8", str(error).encode())
                return
            self._send(200, "application/json", json.dumps(reply).encode())

        def _send(self, status: int, kind: str, body: bytes) -> None:
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, format: str, *args: object) -> None:
            pass

    return Handler


def main() -> None:
    """Serve the game on this computer only, and open it in the browser."""
    if not DISC.exists():
        sys.exit(f"No saved model at {DISC.name}. The page needs Disc's weights file.")
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler({"Disc": load(DISC)}))
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"Playing at {url} (press Ctrl+C to stop)", flush=True)
    if "--no-open" not in sys.argv:
        webbrowser.open(url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
