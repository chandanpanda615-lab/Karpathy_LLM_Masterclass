# micrograd — Session 1: Overview, Derivatives & the `Value` Box

- **Video:** The spelled-out intro to neural networks and backpropagation: building micrograd (`https://youtu.be/VMj-3S1tku0`)
- **Timestamp range:** `00:00:00 – 00:32:10` (~32 min)
- **Level:** Zero-Base Mode (plain English, no assumed software or calculus background)

---

## 1. The Big Idea: A Neural Network Is Like an Excel Sheet
- Input cells hold **data** (fixed numbers).
- Knob cells hold **weights** (numbers we adjust).
- The final cell is the **loss `L`** (how wrong the guess is — lower is better).
- **`micrograd`** automatically finds how to turn each knob to make `L` smaller.
- **Scalar** = one single number (like `2`, `-3`, or `10`).
- **Tensor** = a grid of many numbers used by real frameworks (PyTorch, JAX) purely for speed. The math idea is identical.
- Entire `micrograd` codebase: ~150 lines of Python (`engine.py` ~100 lines + `nn.py` ~50 lines).

---

## 2. Derivatives / Gradients: The "Nudge Test"
- **Definition:** Nudge **`x` (the input)** up by a tiny bit, and measure how much **`y` (the output)** moves.
  - Math formula: `(f(x + h) - f(x)) / h` as `h` gets very small.
  - **Derivative** (math name), **slope** (picture name), and **gradient** (AI name, usually for many inputs) mean the same core idea here.
- **Example 1 — `y = x²` at `x = 3`:**
  - Derivative = `2x` = `2 × 3` = **`6`**.
  - Nudge `x` up by `+0.001` → `y` goes **up** by roughly `6 × 0.001 = +0.006`.
  - Why a tiny nudge instead of `+1`? On a curve, a big jump from `3` to `4` changes `y` from `9` to `16` (`+7`, not `+6`).
- **Example 2 — Karpathy's parabola `f(x) = 3x² - 4x + 5`:**
  - `f(3.0) = 20`, slope ≈ `14` (analytic: `6x - 4 = 14`).
  - At `x = -3.0`, slope ≈ `-22`.
  - At `x = 2/3`, slope = `0`.
- **Example 3 — 3 inputs `d = a*b + c` (`a=2.0, b=-3.0, c=10.0`, `d=4.0`):**
  - Nudge `a` up slightly → `d` moves down 3× as fast → gradient = **`-3`** (`= b`).
  - Nudge `b` up slightly → `d` moves up 2× as fast → gradient = **`+2`** (`= a`).
  - Nudge `c` up slightly → `d` moves up 1× as fast → gradient = **`+1`**.

---

## 3. Why We Need a `Value` Box
A normal Python number like `2.0` forgets where it came from and cannot store a gradient.
So `micrograd` wraps every number in a smart box called `Value`:

| Attribute | Plain-English Meaning |
| :--- | :--- |
| `data` | The actual number (e.g. `2.0`) |
| `grad` | The gradient (starts at `0.0`, meaning "no effect computed yet") |
| `_prev` | Which earlier boxes made this box ("parents") |
| `_op` | Which math step was used (`'+'` or `'*'`) |
| `label` | A friendly nickname (like `'a'`, `'b'`, `'L'`) |

```python
class Value:
    def __init__(self, data, _children=(), _op='', label=''):
        self.data = data
        self.grad = 0.0
        self._prev = set(_children)
        self._op = _op
        self.label = label

    def __repr__(self):
        return f"Value(data={self.data})"

    def __add__(self, other):
        return Value(self.data + other.data, (self, other), '+')

    def __mul__(self, other):
        return Value(self.data * other.data, (self, other), '*')
```

Plain-English Python words:
- `class Value:` → blueprint for a smart box named `Value`.
- `__init__` → fills in the starting labels when you make a new box.
- `self` → this exact box itself.
- `set(...)` → collection of unique items (no duplicates).
- `__repr__` → prints `Value(data=2.0)` neatly instead of a memory address.
- `__add__` / `__mul__` → teaches Python how to handle `+` and `*` on `Value` boxes.

---

## 4. The 3-Line Bill (Forward Pass vs. Backward Pass)
Instead of a messy diagram, read the graph like 3 simple steps:

- **Step 1:** `e = a × b`  →  `2 × (-3) = -6`
- **Step 2:** `d = e + c`  →  `(-6) + 10 = 4`
- **Step 3:** `L = d × f`  →  `4 × (-2) = -8`

- **Forward pass (Step 1 → Step 2 → Step 3):** Compute down to the final answer `L = -8`.
- **Backward pass (Step 3 → Step 2 → Step 1):** Start at `L = -8` and trace back up to fill in `grad` on every box. (This is **Session 2**.)
- `draw_dot(L)` is a helper drawing tool (Graphviz) that turns those `_prev` links into boxes on screen.

---

## 5. Checkpoint Questions & Answers
1. **The Nudge Test:** In `y = x²` at `x = 3`, the derivative is `6`. If you nudge `x` up by `0.001`, roughly how much does `y` change — and up or down?
   - **Answer:** `y` goes **up** by roughly `6 × 0.001 = 0.006`.
2. **The `Value` Box:** What 5 extra things does a `Value` box remember that a normal number forgets?
   - **Answer:** `data`, `grad`, `_op`, `_prev` (parent boxes), and `label` (nickname).
3. **Forward vs. Backward:** Using the 3-line bill (`Step 1 → Step 2 → Step 3`), which direction gives `L`, and which direction gives the gradients?
   - **Answer:** Forward (`Step 1 → 2 → 3`) gives `L = -8`. Backward (`Step 3 → 2 → 1`) gives each box's `grad`.
