# Experiment log

How Disc got from a model that copied a simple player to one that picks a perfect move in 92% of solved positions. Every experiment is here, including the ones that did not work.

All of this happened on 18 and 19 December 2026, on a MacBook Air (M5, 16 GB).

## How the experiments were run

- One thing changed at a time, where that was possible. Where several things changed at once, the entry says so.
- Most settings were trained twice with different random seeds. A seed changes the starting weights only.
- From part 2 onwards, most experiments had a pass mark written down before the run. Four failed theirs. They are listed under "The four that failed".
- Only the final setting can be rerun from this repository. The code for the earlier experiments is not included.
- Where a cell shows two numbers, they are seed 0, then seed 1.

The opponents:

- The random player picks any legal column.
- The win-or-block player takes a win if it has one, blocks a win if the other side has one, and otherwise plays at random.
- The 6-move search looks 6 moves ahead and picks among the best columns it finds.

## Part 1: learning the rules from lists of moves

The first model was shown only the list of moves so far, never a board. Its job was to predict the next move, or "game over". The aim at this stage was a small model that was easy to understand, not a strong one.

The measure is how much probability the model gives "game over" once a game really is over. The model has about 104,000 parameters unless a row says otherwise.

| Change | Result |
| --- | --- |
| Train on random games (the start) | 55%. It saw wins up a column far more often than diagonal ones: 82% against 26% |
| More random games, same number of steps | No gain |
| Three times the training steps | About 2 points |
| A third block | No clear gain |
| Twice the width (about 404,000 parameters) | 2 to 5 points |
| Train on games between two win-or-block players | Wins across and on the diagonal up about 15 points. It also learned to block |
| Those games, with twice the width and three times the steps | 3 to 6 points more |
| A teacher with a third rule: never play a column that lets the other side win on top of it | Did not work. The model barely learned the rule, and blocking fell by about 6 points |
| Show the model the board as 42 squares, not the move list | Much better at seeing that a game is over (81% against 48%), and better at blocking. Worse at taking its own wins. The cause was not found |

A rule written before that last run said the board model would replace the move-list model only if it was better at both blocking and winning. It was not better at winning, so it did not replace it at this point.

## Part 2: learning to play

From here the measure is whole games. Each win rate is over 2,000 games, half moving first.

| Change | Wins against the win-or-block player | Pass mark |
| --- | --- | --- |
| Move-list model, copying the win-or-block player (baseline) | 26.5%, 25.4% | None |
| Learn only from games against the random player | 17.1%, 18.2% | Written after the run, so not a test |
| Half of each kind of game | 24.6%, 23.7% | Written after the run, so not a test |
| Labels from the 6-move search, not from the player's own moves | 49.8%, 51.9% | Passed |
| Those labels, on the mixed games | 37%, 42% | Failed |
| Exact labels once 16 or fewer squares are empty | 55%, 57% | Failed |
| 4 blocks and 8 blocks on the move-list model | 8 blocks: 55%, 57% | Failed |
| The board model with the search labels | 57.4%, 46.5% | None |
| The board model with 4 blocks | 66.0%, 69.0% | Passed. Written before the second seed ran |

What these showed:

- The labels mattered most. Copying a player's moves teaches one move for each position. Labels from a search say which columns are good and which lose. Wins about doubled with nothing else changed.
- Size did little for the move-list model. Depth helped the board model: 4 blocks beat 2 blocks by at least 8.6 points on both seeds.
- The two seeds of the 2-block board model differ by 11 points. That is how much the starting weights alone could move a result at this stage.
- The 6-move search was a limited teacher. In 54% of training positions it scored every column the same, so the label taught nothing. Every model here opened with about the same probability on all seven columns.

Against the 6-move search itself, the best of these models, the board model with 4 blocks, won 24.2% and 24.7% of games.

## Part 3: learning from a perfect solver

On 18 December 2026 the aim changed from small and understandable to strong. The limit became 1 million parameters.

Connect Four is solved. The [Parsenal/c4_v2](https://huggingface.co/datasets/Parsenal/c4_v2) dataset holds 2 million positions with a perfect solver's score for every column, and 76,145 test positions. Every model from here was graded on those test positions.

"Hands over a win" is how often the model plays a column that lets the other side win at once, in 4,834 positions where a safe column exists.

| Setting | Parameters | Perfect move | Wins against the 6-move search | Hands over a win | Pass mark |
| --- | --- | --- | --- | --- | --- |
| Board model, 4 blocks, search labels (from part 2) | 203K | 63.2%, 62.5% | 24.2%, 24.7% | 8.5%, 9.7% | |
| The solver's positions and scores | 203K | 78.3%, 78.4% | 69.65%, 68.55% | 7.4%, 6.9% | Passed |
| Add a penalty for probability on losing columns | 203K | 79.8%, 80.6% | 77.35%, 79.2% | 5.2%, 4.2% | Failed |
| 8 blocks, with the penalty | 402K | 83.5%, 83.6% | 84.65%, 83.5% | 3.4%, 3.7% | Passed |
| Width 128, with the penalty | 799K | 86.4%, 86.6% | 88.0%, 89.85% | 2.4%, 2.8% | Passed |
| Width 128, three times the training steps (final) | 799K | 92.0%, 92.0% | 96.5%, 96.05% | 0.5%, 0.5% | Passed |

Notes on each step:

- **The solver's positions.** This was the largest single gain. Four things changed at once: the labels, the positions, how batches were sampled, and training moved from the CPU to the Mac's GPU. The gain belongs to all four together. The model also learned to open in the centre, which a perfect solver says is the only winning first move.
- **The penalty.** It failed its pass mark on one seed by 0.2 points: it had to hand over a win in under 5% of positions, and seed 0 did so in 5.2%. The pass mark was not changed. The penalty was kept anyway, because both seeds beat both plain seeds against the 6-move search by at least 7.7 points. That reason was written after the results, so it is a description and not a test.
- **Taking a win in one move.** A check, with no training. In 7,417 test positions the side to move can win at once. The 4-block models missed that win about a quarter of the time. The solver's labels were right in all 7,417, so the labels were not the cause. Width 128 cut the misses to about 10%, and longer training to about 2%.
- **8 blocks against width 128.** Both passed. The pass mark said to keep whichever picked a perfect move more often on both seeds, and that was width 128. Width 128 has twice the parameters of 8 blocks, so this does not show that width beats depth.
- **Longer training.** 9,000 steps where the earlier runs had 3,000. Every measure improved. The pass mark also said this would be the last experiment before sharing, whatever the result.

The pass mark for the last step said to share the seed that picked a perfect move more often. Seed 1 was ahead by 0.06 points, which is noise, and it became Disc.

A third seed of the final setting was trained afterwards, to check that the result did not depend on the starting weights. It picks a perfect move in 92.3% of the test positions and wins 97.0% against the 6-move search.

## The four that failed

1. **Search labels on mixed games.** The pass mark was more than 31% of wins against the win-or-block player and under 30% of wins handed over. It won enough games but handed over a win in about 35% of positions.
2. **Exact labels for late positions.** The pass mark asked for more than 2 points on keeping the solved result. It gained about 1.
3. **A bigger move-list model.** The pass mark was more than 57% of wins against the win-or-block player. 4 blocks moved every measure by 1 or 2 points. 8 blocks came close without passing.
4. **The penalty for losing columns.** It missed by 0.2 points on one seed, as described above. It is part of the final model.

## What the pattern was

Changing what the model learned from moved the scores by 15 points or more. Changing its size or its training time moved them by about 5, until the labels were good. With the solver's labels, size and training time started to pay: width 128 added about 6 points of perfect moves, and longer training about 5.5 more.

## Limits

- The earlier numbers come from working notes, and their code is not in this repository. They cannot be rerun from here.
- Early results could move by up to 11 points with the seed alone. Small differences in parts 1 and 2 may be noise.
- The test positions were also used to choose between model sizes. There is no separate validation set.
- The 6-move search is a weak opponent. Early in a game it finds nothing and picks among equal moves at random.
- Disc is not a perfect player. In 1,000 games against one, from openings it could still win or draw, it kept the result in 42.6%. The 6-move search kept it in 3.3%.
