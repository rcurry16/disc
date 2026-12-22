"""Connect Four rules and simple players. A game is stored as its list of column numbers."""

import random
from collections.abc import Callable, Sequence

ROWS, COLUMNS, CONNECT = 6, 7, 4
DIRECTIONS = (("across", 0, 1), ("up", 1, 0), ("diagonal", 1, 1), ("diagonal", 1, -1))
CENTRE_FIRST = (3, 2, 4, 1, 5, 0, 6)  # the search tries columns in this order, to stop early more


class Board:
    """A game in progress. Players 0 and 1 take turns; player 0 moves first."""

    def __init__(self) -> None:
        self.moves: list[int] = []
        self.heights = [0] * COLUMNS
        self.cells: dict[tuple[int, int], int] = {}
        self.winner: int | None = None
        self.lines: set[str] = set()  # kinds of line that won the game

    @property
    def over(self) -> bool:
        """True once a player has four in a row or the board is full."""
        return self.winner is not None or len(self.moves) == ROWS * COLUMNS

    def bits(self) -> tuple[int, int]:
        """Each player's pieces as one number. Bit column * 7 + row is set where they have a piece."""
        pieces = [0, 0]
        for (row, column), player in self.cells.items():
            pieces[player] |= 1 << (column * 7 + row)
        return pieces[0], pieces[1]

    def full_columns(self) -> list[int]:
        """Columns with no space left."""
        return [c for c in range(COLUMNS) if self.heights[c] == ROWS]

    def legal_moves(self) -> list[int]:
        """Columns the next player may choose. Empty once the game is over."""
        if self.over:
            return []
        return [c for c in range(COLUMNS) if self.heights[c] < ROWS]

    def play(self, column: int) -> None:
        """Drop the next player's piece into a column."""
        if column not in self.legal_moves():
            raise ValueError(f"column {column} is not a legal move")
        player, row = len(self.moves) % 2, self.heights[column]
        self.cells[row, column] = player
        self.heights[column] += 1
        self.moves.append(column)
        self.lines = self._lines(row, column, player)
        if self.lines:
            self.winner = player

    def winning_moves(self, player: int) -> list[int]:
        """Columns where a piece from this player would make four in a row."""
        return [c for c in self.legal_moves() if self._lines(self.heights[c], c, player)]

    def gives_win(self, column: int) -> bool:
        """True if a piece here lets the other player win by playing on top of it.

        The space above is the only new one a move opens. So this is the whole check when the
        other player has no winning move already.
        """
        mover, row = len(self.moves) % 2, self.heights[column] + 1
        return row < ROWS and bool(self._lines(row, column, 1 - mover))

    def _lines(self, row: int, column: int, player: int) -> set[str]:
        """Kinds of line of four that this player's piece in this cell is, or would be, part of."""
        lines = set[str]()
        for name, dr, dc in DIRECTIONS:
            length = 1
            for sign in (1, -1):
                r, c = row + sign * dr, column + sign * dc
                while self.cells.get((r, c)) == player:
                    length, r, c = length + 1, r + sign * dr, c + sign * dc
            if length >= CONNECT:
                lines.add(name)
        return lines


Player = Callable[[Board, random.Random], int]


def random_move(board: Board, rng: random.Random) -> int:
    """Choose any legal column at random."""
    return rng.choice(board.legal_moves())


def win_or_block(board: Board, rng: random.Random) -> int:
    """Take a win if there is one, or else block the other player's win, or else move at random."""
    mover = len(board.moves) % 2
    choices = board.winning_moves(mover) or board.winning_moves(1 - mover) or board.legal_moves()
    return rng.choice(choices)


def _four(pieces: int) -> bool:
    """True if these pieces, in the layout of Board.bits, hold four in a row."""
    for step in (1, 7, 6, 8):  # up, across, and the two diagonals
        pairs = pieces & (pieces >> step)
        if pairs & (pairs >> 2 * step):
            return True
    return False


def _search(mine: int, theirs: int, heights: list[int], depth: int, low: int, high: int) -> int:
    """The best score the player to move can reach within depth moves, on the scale of look_ahead.

    low and high are the scores already on offer elsewhere. The search stops once it cannot matter.
    """
    free = [c for c in CENTRE_FIRST if heights[c] < ROWS]
    if not free:
        return 0
    if any(_four(mine | 1 << (c * 7 + heights[c])) for c in free):
        return depth
    if depth == 1:
        return 0
    best = -depth
    for c in free:
        piece = 1 << (c * 7 + heights[c])
        heights[c] += 1
        score = -_search(theirs, mine | piece, heights, depth - 1, -high, -low)
        heights[c] -= 1
        best, low = max(best, score), max(low, score)
        if low >= high:
            break
    return best


def look_ahead(board: Board, depth: int) -> dict[int, int]:
    """Score every legal column for the player to move, by searching depth moves ahead.

    A positive score means the player can force a win within depth moves, and a higher score is
    a quicker win. A negative score means the other player can force one, and a lower score is a
    quicker loss. 0 means nothing was found within depth moves. It does not mean a draw.
    With depth 1 only an immediate win scores. With depth 2 a column that fails to block, or that
    hands over a win, scores -1.
    """
    mover = len(board.moves) % 2
    pieces, heights = board.bits(), list(board.heights)
    mine, theirs = pieces[mover], pieces[1 - mover]
    scores = {}
    for c in board.legal_moves():
        piece = 1 << (c * 7 + heights[c])
        if _four(mine | piece):
            scores[c] = depth
        elif depth == 1:
            scores[c] = 0
        else:
            heights[c] += 1
            scores[c] = -_search(theirs, mine | piece, heights, depth - 1, -depth, depth)
            heights[c] -= 1
    return scores


def looks_ahead(depth: int) -> Player:
    """A player that searches depth moves ahead and picks at random among the top-scoring columns."""

    def choose(board: Board, rng: random.Random) -> int:
        scores = look_ahead(board, depth)
        return rng.choice([c for c in scores if scores[c] == max(scores.values())])

    choose.__name__ = f"looks_ahead({depth})"
    return choose


def play_game(
    rng: random.Random,
    choose: Player = random_move,
    second: Player | None = None,
    opening: Sequence[int] = (),
) -> list[int]:
    """Play one game. Both players choose their moves the same way, unless second is given.

    If second is given, choose moves first and second moves second. opening is the moves already
    played. The game carries on from there, and they are part of the result.
    """
    players = (choose, second or choose)
    board = Board()
    for column in opening:
        board.play(column)
    while not board.over:
        board.play(players[len(board.moves) % 2](board, rng))
    return board.moves


def play_games(count: int, seed: int = 0, choose: Player = random_move) -> list[list[int]]:
    """Distinct games, in a fixed order for a given seed. Both players choose the same way."""
    rng, games = random.Random(seed), dict[tuple[int, ...], None]()
    while len(games) < count:
        games[tuple(play_game(rng, choose))] = None
    return [list(game) for game in games]
