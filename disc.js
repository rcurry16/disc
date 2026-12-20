/**
 * Disc in JavaScript: the same sums as BoardModel in model.py, with no libraries.
 *
 * load reads a weights file in the safetensors format. respond answers as respond in play.py does.
 */

const ROWS = 6, COLUMNS = 7, HEADS = 4, END = 7;
const DIRECTIONS = [[0, 1], [1, 0], [1, 1], [1, -1]];

/** A model from the bytes of a safetensors file (an ArrayBuffer). Its size is read from the file. */
export function load(buffer) {
  const size = Number(new DataView(buffer).getBigUint64(0, true));
  const header = JSON.parse(new TextDecoder().decode(new Uint8Array(buffer, 8, size)));
  const weights = {};
  for (const [name, entry] of Object.entries(header)) {
    if (name === "__metadata__") continue;
    if (entry.dtype !== "F32") throw new Error(name + " is not 32-bit floats");
    const [from, to] = entry.data_offsets;
    weights[name] = new Float32Array(buffer.slice(8 + size + from, 8 + size + to));
  }
  const blocks = Object.keys(weights).filter((name) => name.endsWith(".norm1.weight")).length;
  return { weights, blocks, width: weights["norm.weight"].length };
}

/** x holds rows of `from` numbers. Returns rows of `to` numbers: each row times the weights, plus the bias. */
function linear(x, from, to, weight, bias) {
  const rows = x.length / from, out = new Float32Array(rows * to);
  for (let r = 0; r < rows; r++) {
    for (let o = 0; o < to; o++) {
      let sum = bias ? bias[o] : 0;
      for (let i = 0; i < from; i++) sum += x[r * from + i] * weight[o * from + i];
      out[r * to + o] = sum;
    }
  }
  return out;
}

/** Each row shifted and scaled to mean 0 and spread 1, then by the learned gain and bias. */
function normalise(x, width, gain, bias) {
  const out = new Float32Array(x.length);
  for (let start = 0; start < x.length; start += width) {
    let mean = 0, spread = 0;
    for (let i = 0; i < width; i++) mean += x[start + i] / width;
    for (let i = 0; i < width; i++) spread += (x[start + i] - mean) ** 2 / width;
    const scale = 1 / Math.sqrt(spread + 1e-5);
    for (let i = 0; i < width; i++) out[start + i] = (x[start + i] - mean) * scale * gain[i] + bias[i];
  }
  return out;
}

function softmax(scores) {
  const top = Math.max(...scores);
  const raised = Array.from(scores, (score) => Math.exp(score - top));
  const total = raised.reduce((a, b) => a + b, 0);
  return raised.map((value) => value / total);
}

/** The error function, to about 7 decimal places (Abramowitz and Stegun, 7.1.26). */
function erf(x) {
  const t = 1 / (1 + 0.3275911 * Math.abs(x));
  const poly = t * (0.254829592 + t * (-0.284496736 + t * (1.421413741 + t * (-1.453152027 + t * 1.061405429))));
  return Math.sign(x) * (1 - poly * Math.exp(-x * x));
}

/** Every item asks a question, and every item can answer. As Attention.forward in model.py. */
function attention(x, width, weights, name) {
  const items = x.length / width, each = width / HEADS;
  const query = linear(x, width, width, weights[name + ".query.weight"]);
  const key = linear(x, width, width, weights[name + ".key.weight"]);
  const value = linear(x, width, width, weights[name + ".value.weight"]);
  const mix = new Float32Array(x.length);
  for (let head = 0; head < HEADS; head++) {
    const at = head * each;
    for (let i = 0; i < items; i++) {
      const scores = new Float64Array(items);
      for (let j = 0; j < items; j++) {
        for (let e = 0; e < each; e++) scores[j] += query[i * width + at + e] * key[j * width + at + e];
        scores[j] /= Math.sqrt(each);
      }
      softmax(scores).forEach((share, j) => {
        for (let e = 0; e < each; e++) mix[i * width + at + e] += share * value[j * width + at + e];
      });
    }
  }
  return linear(mix, width, width, weights[name + ".out.weight"], weights[name + ".out.bias"]);
}

/** The model's scores for the seven columns and "game over", for a board of 42 squares. */
function answers(model, squares) {
  const { weights, blocks, width } = model;
  let x = new Float32Array(43 * width);
  [-1, ...squares].forEach((square, item) => {
    for (let i = 0; i < width; i++) {
      x[item * width + i] = weights["square.weight"][(square + 1) * width + i] + weights["place.weight"][item * width + i];
    }
  });
  const add = (a, b) => a.map((value, i) => value + b[i]);
  for (let block = 0; block < blocks; block++) {
    const name = "blocks." + block;
    const first = normalise(x, width, weights[name + ".norm1.weight"], weights[name + ".norm1.bias"]);
    x = add(x, attention(first, width, weights, name + ".attention"));
    const second = normalise(x, width, weights[name + ".norm2.weight"], weights[name + ".norm2.bias"]);
    const wide = linear(second, width, 4 * width, weights[name + ".feed_forward.0.weight"], weights[name + ".feed_forward.0.bias"]);
    const gelu = wide.map((value) => 0.5 * value * (1 + erf(value / Math.SQRT2)));
    x = add(x, linear(gelu, 4 * width, width, weights[name + ".feed_forward.2.weight"], weights[name + ".feed_forward.2.bias"]));
  }
  const asked = normalise(x.slice(0, width), width, weights["norm.weight"], weights["norm.bias"]);
  return linear(asked, width, END + 1, weights["answer.weight"], weights["answer.bias"]);
}

/** Play the moves. Returns who owns each square (0, 1 or null), the column heights and the winner. */
function board(moves) {
  const cells = Array(ROWS * COLUMNS).fill(null), heights = Array(COLUMNS).fill(0);
  let winner = null;
  const owner = (row, column) =>
    row >= 0 && row < ROWS && column >= 0 && column < COLUMNS ? cells[row * COLUMNS + column] : undefined;
  moves.forEach((column, i) => {
    const legal = Number.isInteger(column) && column >= 0 && column < COLUMNS && heights[column] < ROWS;
    if (!legal || winner !== null) throw new Error("column " + column + " is not a legal move");
    const player = i % 2, row = heights[column]++;
    cells[row * COLUMNS + column] = player;
    for (const [dr, dc] of DIRECTIONS) {
      let length = 1;
      for (const sign of [1, -1]) {
        for (let k = 1; owner(row + sign * k * dr, column + sign * k * dc) === player; k++) length++;
      }
      if (length >= 4) winner = player;
    }
  });
  return { cells, heights, winner };
}

/**
 * Check a game so far and say what the model thinks comes next. As respond in play.py.
 *
 * columns are its probabilities for the seven columns, and end is its probability for "game over".
 * choice is the legal column it rates highest, or null once the game is over.
 * Throws if the moves are not a legal game.
 */
export function respond(model, moves) {
  if (!Array.isArray(moves) || moves.length > ROWS * COLUMNS) {
    throw new Error("moves must be a list of at most 42 columns");
  }
  const { cells, heights, winner } = board(moves);
  const mover = moves.length % 2;
  const squares = cells.map((cell) => (cell === null ? 0 : cell === mover ? 1 : 2));
  const probability = softmax(answers(model, squares));
  const over = winner !== null || moves.length === ROWS * COLUMNS;
  let choice = null;
  for (let column = 0; column < COLUMNS && !over; column++) {
    if (heights[column] < ROWS && (choice === null || probability[column] > probability[choice])) choice = column;
  }
  return { over, winner, columns: probability.slice(0, COLUMNS), end: probability[END], choice };
}
