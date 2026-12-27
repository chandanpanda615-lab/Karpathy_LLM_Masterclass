# Session 2 (Part 2): Chain Rule, `def lol()`, 1 Optimization Step, `Value.tanh()` & Neuron Backprop

- **Video:** [The spelled-out intro to neural networks and backpropagation: building micrograd](https://youtu.be/VMj-3S1tku0)
- **Session 2 full range:** `00:32:10 – 01:09:02`
- **Status:** **Done** (paired with [Part 1 notes](02a_multiply_rule_weights_bias_tanh.md))
- **Transcript:** [`micrograd_notes/transcript.md`](transcript.md)

---

## 1. Plain-English Core Story: Dal in the Kitchen

1. **Forward pass (make a guess):** You add 2 spoons of salt.
2. **Error (find the mistake):** You taste it — needed 5 spoons. Gap = **3 spoons**.
3. **Backpropagation (pass the blame backward):** Work from the finished bowl back to each person:
   - **Person C (salt):** big effect → big gradient → big adjustment.
   - **Person B (water):** small effect → small gradient → small adjustment.
   - **Person A (washing):** zero effect → **`0` gradient** → **no adjustment at all (`0.01 × 0 = 0`)**.

**Why backward (End → Start) instead of forward (Start → End)?**
- Testing one knob at a time (like `def lol()`) takes `1,000,000` runs for `1,000,000` knobs.
- Backpropagation walks backward **one time** and gets the exact gradient for **all knobs at once**.

---

## 2. Base Case & `def lol()` (`00:32:14 – 00:34:39`)

- **Base case:** `L.grad = 1.0`. If `L` moves by `h`, `L` itself moves by `h`, so `h / h = 1.0`.
- **`def lol()`:** A temporary "rough-work scratchpad" function. Variables inside stay trapped inside, so testing `+ h` does not overwrite the real variables outside. *(The name `lol` is just a random joke name Karpathy used.)*

---

## 3. Chain Rule & the `+` Node (`00:38:08 – 00:47:07`)

- **Node:** One single calculation box (like `+`, `*`, or `tanh`).
- **Local:** Looking **only** inside your own single box (blind to earlier and later boxes).
- **Why `+` always has local effect `1.0`:**
  - `10 + 5 = 15` → change `10` to `11` → `11 + 5 = 16` (output moved by `+1`).
  - Even if the other side is `500`, adding `+1` to one input adds `+1` to the sum.
- **Chain Rule (Car / Bicycle / Walking Man analogy):**
  - Car is `2×` bicycle speed; bicycle is `4×` walking man speed → car is `2 × 4 = 8×` walking man speed.
  - Multiply step rates together: `dL/dc = dL/dd × dd/dc`.
- **Result on `d = c + e` with `d.grad = -2.0`:**
  - A `+` node simply **copies (routes)** the incoming gradient equally:
  - **`c.grad = -2.0 × 1.0 = -2.0`**
  - **`e.grad = -2.0 × 1.0 = -2.0`**

---

## 4. Back to Inputs (`e = a * b`) & Gradient Check (`00:47:07 – 00:51:10`)

- Starting values: `a = 2.0`, `b = -3.0`, `e = -6.0`, incoming `e.grad = -2.0`.
- Multiply incoming gradient by the **other side**:
  - **`a.grad = e.grad × b = (-2.0) × (-3.0) = +6.0`**
  - **`b.grad = e.grad × a = (-2.0) × 2.0 = -4.0`**
- Verified with `def lol()` by adding `+h` to `a` (`6.0`) and `b` (`-4.0`).

---

## 5. One Optimization Step Preview (`00:51:10 – 00:52:52`)

- Before step: `L = -8.0`. Goal: make `L` go **UP** (less negative).
- Nudge each **value** (`.data`, *not* `.grad`) slightly in the direction of its gradient:

```python
a.data += 0.01 * a.grad
b.data += 0.01 * b.grad
c.data += 0.01 * c.grad
f.data += 0.01 * f.grad
```

- Re-run forward pass: `L.data` moves from **`-8.0`** up to about **`-7.29`** (*"negative seven"* in the lecture).
- `0.01` is the **step size** (learning rate).

---

## 6. Coding `Value.tanh()` in Python (`00:57:25 – 01:00:37`)

A node does **not** have to be tiny. You can wrap a bigger formula in one `Value` method as long as you know its local derivative rule.

```python
def tanh(self):
    x = self.data
    t = (math.exp(2*x) - 1) / (math.exp(2*x) + 1)
    out = Value(t, (self, ), 'tanh')
    return out
```

- `(self, )` is a 1-item tuple recording `n` as the single input.
- With `bias = 8`, `n = 2.0` squashes to `0.96`.
- Karpathy sets `bias = 6.8813735870195432` so `n = 0.88` gives clean `o = 0.71`.

---

## 7. Manual Backprop Through the Neuron (`01:02:19 – 01:09:02`)

1. `o.grad = 1.0` (end base case).
2. **`tanh` local rule:** `do/dn = 1 - o²` → `1 - (0.71)² = 0.5` → **`n.grad = 0.5`**.
3. **Both `+` nodes copy `0.5`:**
   - `b.grad = 0.5`, `x1w1x2w2.grad = 0.5`, `x1w1.grad = 0.5`, `x2w2.grad = 0.5`.
4. **`x2 * w2` (`x2 = 0.0`, `w2 = 1.0`):**
   - `x2.grad = w2 × 0.5 = 0.5`
   - **`w2.grad = x2 × 0.5 = 0.0`** *(matches Person A washing the dal — zero effect, so `w2` does not change!)*
5. **`x1 * w1` (`x1 = 2.0`, `w1 = -3.0`):**
   - `x1.grad = w1 × 0.5 = -1.5`
   - **`w1.grad = x1 × 0.5 = +1.0`** *(move `w1` UP to increase `o`)*

---

## 8. Checkpoint Questions & Answers

1. **In a `+` box (`d = c + e`), if `d.grad = 0.5`, what are `c.grad` and `e.grad`?**  
   Both are **`0.5`**. A `+` node has local derivative `1.0`, so it copies the incoming gradient to both inputs.
2. **Why was `w2.grad = 0.0` in our neuron example?**  
   Because `x2 = 0.0`. Changing `w2` changes `0.0 * w2` by `0`, so `w2` has zero effect on the output `o`.
3. **What is the local derivative formula for `o = tanh(n)`?**  
   **`1 - o²`** (`1 - math.tanh(n)**2`).
