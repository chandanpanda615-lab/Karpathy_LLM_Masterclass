# Session 2 (Part 1): Multiply Rule, Weight vs. Bias & `tanh` Activation

- **Video:** [The spelled-out intro to neural networks and backpropagation: building micrograd](https://youtu.be/VMj-3S1tku0)
- **Session 2 full range:** `00:32:10 – 01:09:02`
- **Status:** In Progress (Part 1 complete — 5 short topics left)
- **Transcript:** [`micrograd_notes/transcript.md`](transcript.md)

---

## 1. Multiply Rule (`L = d * f`) — `00:34:39 – 00:38:08`

For any multiply step, the gradient of one side is simply the **other side**.

**Shopping bill analogy (positive numbers):**
- `d = 4` apples, `f = ₹2` per apple → `L = 4 * 2 = ₹8`.
- Buy 1 extra apple (`d` + 1): total bill `L` rises by **`f` = ₹2** → `d.grad = f`.
- Price per apple rises by ₹1 (`f` + 1): total bill `L` rises by **`d` = 4** → `f.grad = d`.

**Karpathy's exact numbers:**
- `d = 4.0`, `f = -2.0` → `L = -8.0`.
- Nudge `d` up by 1 (`5 * -2 = -10`): `L` changes by `-2` → **`d.grad = -2.0`** (`f`).
- Nudge `f` up by 1 (`4 * -1 = -4`): `L` changes by `+4` → **`f.grad = 4.0`** (`d`).

**Learner mental model (Marginal Costing):**  
A gradient is literally **marginal change** — if one input moves by 1 tiny unit, how much does the final output `L` move?

---

## 2. Weight (`w`) vs. Bias (`b`) — `00:52:52 – 00:55:49`

$$
\text{Total} = (w_1 \times x_1) + (w_2 \times x_2) + b
$$

**Learner mental model (Costing Analogy):**
- **Input (`x`):** Number of units (e.g., 50 units).
- **Weight (`w`):** Variable cost per unit (e.g., ₹50). It **multiplies** its input (`w * x`). If `x = 0`, `w` has **no effect**.
- **Bias (`b`):** Fixed cost (e.g., ₹1,000). It **adds** once regardless of inputs (Karpathy calls this the neuron's *"trigger happiness"*).

**Example:** `(50 × 50) + 1,000 = ₹3,500`.

### Q&A: What about step-fixed cost (fixed cost jumping after 100 units)?
- Inside **one single neuron**, `b` does **not** jump automatically when `x` crosses 100. It is one number during a calculation.
- `b` only changes during **training**, when we nudge it using its gradient to reduce mistakes.
- To create bends, caps, or rule switches across small vs. large inputs, neural networks pass the raw total through an **activation function** (like `tanh`) and stack multiple neurons together.

---

## 3. What Does `n` Mean? — `00:56:21`, `01:01:31`

- **`n` is NOT a change in the input.**
- **`n`** is simply the neuron's **raw total score** *before* we squash it with `tanh`:
  - `n = (x1 * w1) + (x2 * w2) + b`
- In the costing analogy, `n` is the **Total Bill** before any cap.
- Karpathy calls `n` *"the cell body raw activation without the activation function"*.

**Karpathy's exact numbers (`01:01:31`):**
1. `x1 * w1 = 2.0 * -3.0 = -6.0`
2. `x2 * w2 = 0.0 * 1.0 = 0.0`
3. `b = +6.88` (exact value: `6.8813735870195432`)
4. **`n = -6.0 + 0.0 + 6.88 = +0.88`** *(raw total)*
5. **`o = tanh(n) = tanh(0.88) = +0.71`** *(final squashed output)*

---

## 4. `tanh` Activation Function & How It Squashes — `00:54:28 – 00:59:35`

**Why we need `tanh`:**
1. **Keeps numbers controlled:** Without squashing, values across many layers can blow up to huge positive or negative numbers. `tanh` caps every neuron smoothly between **`-1` and `+1`**.
2. **Adds a bend (non-linearity):** Only `+` and `*` give a straight line. `tanh` creates a smooth **S-curve**.

**The squashing formula:**
$$
\tanh(n) = \frac{e^{2n} - 1}{e^{2n} + 1}
$$

Here `e ≈ 2.718`. In Python, `math.exp(2 * n)` computes `e^(2n)`. Call that **`E`**. Because `E` is **always positive (`> 0`)**, the fraction `(E - 1) / (E + 1)` is trapped between **`-1` and `+1`**:

1. **Big positive `n = +5`:** `E = 22,026` → `(22,026 - 1) / (22,026 + 1) = +0.9999` (capped just below **`+1`**).
2. **Middle `n = 0`:** `E = 1` → `(1 - 1) / (1 + 1) = 0`.
3. **Big negative `n = -5`:** `E ≈ 0.00005` → `(0 - 1) / (0 + 1) = -0.9999` (capped just above **`-1`**).

---

## 5. Remaining Topics in Session 2 (Next Chat)

Resume **one small topic at a time**:
1. Chain Rule & the `+` node rule (`d = e + c`, `00:38:08 – 00:47:07`)
2. Back to inputs (`e = a * b`) & `def lol()` gradient check (`00:47:07 – 00:51:10`)
3. 1 optimization step preview (`+= 0.01 * grad`, `00:51:10 – 00:52:52`)
4. Coding `Value.tanh()` in Python (`00:57:25 – 01:00:37`)
5. Manual backprop through the neuron (`1 - o²` and why `w2.grad = 0`, `01:01:31 – 01:09:02`) + **3 checkpoint questions**

*(Note: Interactive `tanh` graph artifact `tanh_visual_explainer.html` was created only in this chat's artifact folder and is not saved in git.)*
