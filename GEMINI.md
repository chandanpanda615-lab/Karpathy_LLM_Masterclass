# Karpathy LLM Masterclass — Project Rules (`GEMINI.md`)

Follow these rules in every session inside this repository.

## 1. Teaching Format & Pacing
- Break every lecture into **30–40 minute sessions**. Never rush through the whole video.
- Teach **one session at a time**, and **inside each session, teach ONE small topic at a time**. Never dump a whole session in one message.
- Stop after each single topic and ask: *"Is this clear? Ready for the next topic?"* Wait for the user's OK before moving on.
- Ground every explanation in the **verbatim timestamped transcript**. Keep exact numbers, analogies, and code from the lecture.
- Structure each session as:
  1. Timestamp range and short goal.
  2. Numbered subsections (delivered **one topic per message**) with plain-English intuition and minimal Python snippets.
  3. Simple numbered steps (avoid messy ASCII graphs).
  4. **3 short checkpoint questions** at the very end of the session (after all topics are done).
- **Learner Level (Zero-Base Mode):** Do NOT assume a software engineering or heavy math background. Explain every Python feature (`class`, `self`, `__init__`, `__add__`, `set`, etc.) and every math term (`scalar`, `derivative`, `slope`, `gradient`) in plain English with everyday analogies before showing code.
- Reply in simple English with active voice and short sentences.

## 2. Transcript Retrieval (Remote VM Workflow)
- Check `command -v yt-dlp`. If missing, run `pip install -q yt-dlp`.
- Use subtitle-only flags first (`--skip-download --write-subs --write-auto-subs --sub-lang en`). Do not download video files.
- **Fallback rule:** If YouTube returns `HTTP 429` or `Sign in to confirm you're not a bot`, stop retrying `yt-dlp`. Never bypass bot checks. Use web search/browse to find the official chapter timestamps and published transcript.

## 3. Active Lecture Tracker: `micrograd`
- **Video:** The spelled-out intro to neural networks and backpropagation: building micrograd (`https://youtu.be/VMj-3S1tku0`, `02:25:52`)
- **Saved local transcript:** [`micrograd_notes/transcript.md`](micrograd_notes/transcript.md) (19,481 words, 22 chapters; TextPurr copy ends at `02:03:57` — fetch the final ~22 min separately for Session 4)
- **Transcript fallback source:** `https://www.textpurr.com/transcript/the-spelled-out-intro-to-neural-networks-and-backpropagation-building-micrograd`

| Session | Time Range | Length | Topics | Status |
| :--- | :--- | :--- | :--- | :--- |
| **Session 1** | `00:00:00 – 00:32:10` | ~32 min | `micrograd` overview, derivatives (1 & 3 inputs), core `Value` class, `draw_dot` graph ([notes](micrograd_notes/01_overview_derivatives_value_box.md)) | **Done** |
| **Session 2** | `00:32:10 – 01:09:02` | ~37 min | Manual backprop #1, Chain Rule intuition, 1 optimization step preview, manual backprop #2 (neuron + `tanh`) ([Part 1](micrograd_notes/02a_multiply_rule_weights_bias_tanh.md), [Part 2](micrograd_notes/02b_chain_rule_opt_step_neuron_backprop.md)) | **Done** |
| **Session 3** | `01:09:02 – 01:43:55` | ~35 min | `_backward` per op, topological sort `.backward()`, multi-use node bug (`+=`), breaking up `tanh`, PyTorch comparison | Pending |
| **Session 4** | `01:43:55 – 02:25:52` | ~42 min | `Neuron`, `Layer`, `MLP`; dataset + loss; parameters; gradient descent loop; GitHub & PyTorch `tanh` walkthrough | Pending |

## 4. Persistence Across Fresh VMs
- Each new remote chat starts on a fresh VM. Never leave progress only in VM scratch files.
- After completing a session, update the **Status** column in the table above.
- Save session notes only when the user says to save. Name files with the **topics** (not just `session_01.md`), e.g. `micrograd_notes/01_overview_derivatives_value_box.md`, and include the **checkpoint questions & answers**.
- Commit and push changes to `origin` when the user approves so future sessions keep state.
