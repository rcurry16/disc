---
license: mit
datasets:
  - Parsenal/c4_v2
tags:
  - connect-four
  - board-games
  - transformer
  - pytorch
  - safetensors
---

# Disc

A 0.8M-parameter transformer that plays Connect Four without search. It makes one forward pass per move, with no lookahead.

It picks a perfect move in 92.0% of 76,145 solved positions it never trained on. It wins 96% of games against a 6-move search. Against a perfect player, it holds on to a won or drawn position in 42.6% of games.

[Play against it in your browser](https://ryancurry.ca/disc/). The model runs on your device.

[Read how it was built](https://ryancurry.ca/disc/how/).

The code is on [GitHub](https://github.com/rcurry16/disc). The weights are also on [Hugging Face](https://huggingface.co/ryanc016/disc).

It was trained from scratch on a MacBook Air (M5, 16 GB) in about 2 hours, on positions scored by a perfect solver from the public [Parsenal/c4_v2](https://huggingface.co/datasets/Parsenal/c4_v2) dataset.

![Disc, in coral, beating me in 18 moves](assets/hero.gif)

A real game from 19 December 2026. Disc is coral and moved second. The percentages are Disc's own, for each column.

Inspired by [pawn](https://github.com/d3xvn/pawn), a chess model under 1M parameters that plays without search.

## Results

Connect Four is solved, so every move can be checked against perfect play.

The same training was run three times from different random starts, called seeds. Disc is seed 1.

| Measure | Disc (0.8M) | Seed 0 | Seed 2 |
| --- | --- | --- | --- |
| Picks a perfect move, 76,145 solved test positions | 92.0% | 92.0% | 92.3% |
| Keeps the solved result, in the 45,422 of those positions that are not already lost | 96.3% | 96.1% | 96.5% |
| Takes a win in one move, 7,417 of the same positions | 97.9% | 98.2% | 98.2% |
| Picks the best column, 5,870 late positions from my own generated games | 86.8% | 87.2% | 85.9% |
| Wins against a 6-move search, 2,000 games, half moving first | 96.05% | 96.5% | 97.0% |
| The same, moving first: won, drew, lost of 1,000 | 966, 9, 25 | 980, 6, 14 | 980, 5, 15 |
| The same, moving second: won, drew, lost of 1,000 | 955, 14, 31 | 950, 11, 39 | 960, 10, 30 |
| Wins against a player that takes a win or blocks one, 2,000 games | 99.6% | 99.6% | 99.85% |

A random legal move is perfect in 42.2% of the test positions. When the 6-move search plays a copy of itself, the side moving first wins 38.6% of 500 games, the side moving second wins 42.6%, and 18.8% are draws.

### Against a perfect player

Disc played 1,000 games against a player that never makes a mistake. Each game starts from an opening of 8 random pieces that Disc can still win or draw. Openings where the next player can win at once are left out. Disc keeps the result if it wins a won opening or draws a drawn one. One wrong move is enough to lose it. A weaker opponent often misses that mistake. A perfect player never does.

Disc keeps the result in 42.6% of the games. The 6-move search, in Disc's place in the same games, keeps it in 3.3%.

| Opening | Moves next | Disc won, drew, lost | Disc keeps the result | The 6-move search keeps it |
| --- | --- | --- | --- | --- |
| Won for Disc | Disc | 148, 22, 80 | 59.2% | 7.6% |
| Won for Disc | The perfect player | 103, 57, 90 | 41.2% | 3.2% |
| Drawn | Disc | 0, 74, 176 | 29.6% | 0.4% |
| Drawn | The perfect player | 0, 101, 149 | 40.4% | 2.0% |
| All 1,000 games | | 251, 254, 495 | 42.6% | 3.3% |

Each group has 250 games by choice. Random openings would give a different mix, so the overall figure is not what Disc would score on them. The two drawn groups use the same 250 openings, once from each side. None of the openings, or their mirror images, are in the training positions.

### How it got there

The main steps, in order. The numbers are from the first training seed of each setting. Only the last row can be rerun from this repository. The earlier rows are from experiments whose code is not included.

| Model | What changed | Parameters | Perfect moves | Wins against the 6-move search |
| --- | --- | --- | --- | --- |
| Reads the move list, copies a win-or-block player | The start | 104K | Not measured | 6.0% |
| Copies a 6-move search | Labels | 104K | Not measured | 16.5% |
| Sees the board | Input | 103K | Not measured | 21.5% |
| 4 blocks | Depth | 203K | 63.2% | 24.2% |
| Learns from a perfect solver | Labels, positions, sampling and device, all at once | 203K | 78.3% | 69.7% |
| Penalty for losing moves | Loss | 203K | 79.8% | 77.4% |
| 8 blocks | Depth, from the penalty row | 402K | 83.5% | 84.7% |
| Width 128 | Width, from the penalty row | 799K | 86.4% | 88.0% |
| Three times the training (final) | 9,000 steps, from 3,000 | 799K | 92.0% | 96.5% |

The released weights are the second seed of the last row. Width 128 has twice the parameters of 8 blocks, so this does not show that width beats depth.

### Caveats

- It is not a perfect player. About 1 move in 12 is not the solver's best, and it still misses a win in one move about 1 time in 50.
- The 6-move search is a weak opponent. Early in a game it finds nothing and picks among equal moves at random.
- Against a perfect player, it throws away a won or drawn opening in more than half of the games.
- The test positions come from the same dataset as the training positions. They are not in the training set, but they are the same kind of position.
- There is no comparison table. The dataset's author has published [c4-33m](https://huggingface.co/Parsenal/c4-33m), a 33M-parameter Connect Four transformer, and [granite-4-in-a-row](https://huggingface.co/Parsenal/granite-4-in-a-row), a 350M-parameter language model trained on the same data. Neither card reports a score against the solver. Disc is about 40 times smaller than c4-33m.
- The test positions are near neighbours of training positions. The dataset shuffles positions from the same games before it splits them. On a separate set, late positions from my own generated games, Disc picks the best column in 86.8%.

## How it is graded

- Every score counts the column Disc would play, not the probability it gives. That is the stricter measure.
- Every setting in the table above was trained twice with different random seeds. Early models differed by up to 11 points on the seed alone. The final setting was trained a third time, after Disc was chosen as the release. The three final seeds are within 2 points on every measure in the results table.
- 2,125 training positions were removed because they matched positions in my own test games, or their mirror images.
- The solver's labels were checked against an exact search on 3,000 late positions, and against a second dataset on 17,794 shared positions. There were no disagreements.
- The saved model files were graded a second time on the solved test positions, separately from training. The scores matched.
- For most experiments, the pass mark was written down before the run. Four experiments failed theirs. They are all in [the experiment log](EXPERIMENTS.md).

Gaps:

- Draws and losses were recorded for the final model only. Earlier rows count wins.
- Disc always plays its top choice, so the variety in a match comes from the opponent. The 1,000 games moving first held 970 distinct games, and the 1,000 moving second held 1,000.
- "Keeps the solved result" means the move's result (win, draw or loss) matches the best move's result. In a position that is already lost, every move counts as keeping it. About 40% of the test positions are already lost, so the results table counts only the positions that are not.
- Some checks were run once, with scripts that are not in this repository: the "up to 11 points" between early seeds, the counts of distinct games, and the two checks of the solver's labels.
- The test positions were also used to choose between model sizes. There is no separate validation set.
- A seed changes the starting weights only. Every run sees the same batches in the same order.
- A "perfect move" is the column with the solver's top score: the fastest win or the slowest loss. A slower win counts as wrong.

## Architecture

An encoder-only transformer over the 42 squares, always seen from the side to move.

- Input: 43 tokens. One answer token, then one token per square (empty, mine or theirs), with learned position embeddings.
- Body: 4 pre-norm blocks, width 128, 4 heads, GELU feed-forward, full attention. No dropout.
- Output: 8 scores read from the answer token. Seven columns and "game over".
- To play: mask the full columns and take the highest-scoring column.
- Size: 798,856 parameters. The file is 3.2 MB.

There is no value head and no special attention. It is close to the plainest transformer that fits the board.

Two things look odd without a reason. The "game over" output is left over from the first version, which predicted the next move in a list of moves. It is trained but never used to play. And attention is written by hand, not with PyTorch's built-in function, so the weights are easy to read.

## Training

- Data: 2,000,000 positions from Parsenal/c4_v2 (Apache 2.0), each with a perfect solver's score for every legal column. I removed 2,125 that matched positions in my own test games.
- Target: an even spread over the columns the solver scores best. When two moves are equally good, the model is not punished for either.
- Penalty: an extra cost for probability on columns that lose when another column does not, `-log(1 - p_losing)`.
- Batches: 3,400 boards a step. Half are mirrored left to right. A small share are opening positions and finished games.
- Optimiser: AdamW with a one-cycle learning rate, peak 3e-3. 9,000 steps, about 15 passes over the data.
- Hardware: a MacBook Air (M5, 16 GB), PyTorch on the Mac's GPU. About 2 hours 10 minutes for one full run, including loading and grading.
- No self-play, no reinforcement learning, no pretrained weights.

## Usage

Requires [uv](https://docs.astral.sh/uv/). Training uses the Apple GPU when there is one, and the CPU otherwise. The 2 hours below is on the GPU of a MacBook Air (M5). A full run on the CPU has not been timed.

    uv run play.py                # play Disc in the browser
    uv run train.py 3 4 out.pt    # train it again, about 2 hours: seed 3, 4 CPU threads, saved to out.pt and out.safetensors
    uv run grade.py               # grade the saved model. Name another weights file to grade that one
    uv run benchmark.py           # play the 1,000 games against the perfect player. Name another weights file to test that one
    uv run benchmark.py search    # the same games, with the 6-move search in Disc's place
    uv run perfect.py             # compare the perfect player's scores with the solver's labels, on 5,000 test positions
    uv run openings.py check      # check the saved openings. With no argument, it makes the list again
    ./check.sh                    # ruff, pyright and the tests

`train.py` prints its result and saves it in `results/board-solver-wide-long-seed<seed>.json`. It saves the model twice: in the `.pt` file you name, and next to it in the safetensors format. It stops before training if the results file or either model file already exists. It also stops if the folder to save the model in does not exist, or the file name does not end in `.pt`.

The example uses seed 3 because results for earlier seeds are already saved, so those seeds would stop.

The solved positions are not in this repository. `grade.py` downloads the test positions (7 MB) from Parsenal/c4_v2 the first time it runs, and `train.py` downloads the training positions (177 MB). `perfect.py` needs the test positions too, and `openings.py` needs the training positions. Each file is checked against the copy Disc was trained on.

`benchmark.py` prints its results. Mine are saved in `results/perfect-player-disc.json` and `results/perfect-player-search.json`. Disc's 1,000 games took about 4 minutes on all 10 cores of the MacBook Air. The openings are in `openings.json`.

## How this was made

Claude wrote all of the code. I chose the aim and the limits, ran every training run, played every model and decided what to try next. The article says more.

## Thanks

Deven Joshi for pawn and its write-up. Parsenal for the solved positions. Christophe Steininger for the [solver](https://github.com/ChristopheSteininger/c4) that scored them. Pascal Pons for [the write-up](http://blog.gamesolver.org/) of the method that the perfect player follows. Claude for the code and the lessons.

## Licence

MIT. See `LICENSE`.
