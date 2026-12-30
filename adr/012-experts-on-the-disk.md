# ADR 012 — A model larger than the memory

**Date:** 2026-12-30  
**Status:** Proposed (MLX-299): accepted when its pull request is merged

## Context

A model with experts asks only a few of them for each word: 10 of 512 in each layer, for example. The others wait in memory. When a model is a little too large for a Mac, a part of its experts can stay on the disk, and be read when a word asks them.

ADR 011 cuts such a model between several Macs: this is faster, but needs a second Mac.

### Measures

Mac Studio M5 Ultra (256 GB), models on an external SSD, macOS kept from holding the files in memory: with its cache, the same test was three times faster, and this does not last when the memory is needed. This Mac also ran other programs. The SSD read 4.5 GB/s when rested, and 2.5 GB/s after an hour of tests.

`Qwen3.5-397B-A17B-4bit`, 209 GB:

| Experts in memory | Memory | First answer | Next answers | Reading 5,400 tokens |
|---|---|---|---|---|
| Three quarters | 160 GB | 3 to 4 tokens/s | 8 to 11 | 67 to 84 s, 174 GB at most |
| Half | 109 GB | 3 to 5 | 6 to 7 | |

`Qwen3.8-Flash-Next-4bit-mtp`, 106 GB, or 76 GB with its tables on the disk (MLX-298):

| Experts in memory | Memory | Tokens/s | Reading 5,400 tokens |
|---|---|---|---|
| All | 76 GB | 92 to 100 | |
| Three quarters | 59 GB | 16 to 20, then 24 to 30 | |
| Half | 41 GB | 11 to 18 | 14 to 25 s, 51 GB at most |
| A quarter | 24 GB | 11 to 12 | |

- Even with every expert in memory, this way is limited to about 35 tokens/s with Flash-Next: before each layer, the processor must know which experts are asked, so it waits for the GPU.
- The answers are the same with three quarters, half or a quarter of the experts, for each text compared but one. Compared with the fast programs that need everything in memory, two of three were the same; the third one differs after 249 characters, because the numbers are rounded in another order.
- Through Nadir itself, with 178 GB free: the 397B started in 34 s with 61 GB on the disk. It answered a long text and another request together, right, with 151 GB at most.

## Decision

### 1. Nadir reads the experts itself

A fixed number of experts of each layer is in memory. When a word asks another one, Nadir reads it from the files of the model, in the place of the one not used for the longest time. No copy of the model is needed.

A long text asks nearly all the experts. Those in memory answer first, then the others come some at a time, and the usual ones keep their place.

### 2. At least half of the experts are in memory

The target is **5 tokens per second** after the first answer, about the speed of reading. With half of the experts, the 397B gives 6 to 7. With less, nothing larger was fast enough: Nadir does not offer it, and refuses the model.

The first answer after a start is slower, 3 to 5 tokens per second: the memory does not have the right experts yet.

### 3. The last thing that Nadir tries

In **Automatic**: all in memory; then the sleeping models stop; then the tables go to the disk; then as many experts as needed, and no more; then the model is refused. The page says before the start that the model will be slower. There is no new setting.

A model with all its experts in memory does not use any of this, and keeps its speed.

### 4. Fast generation (MTP) is off with experts on the disk

It guesses several words and checks them together, so it asks more experts. Tests one after the other, with half of the experts of Flash-Next in memory: 11 to 16 tokens per second without it, 8 to 11 with it, and 3 GB more. So Nadir starts the model without it, and keeps the choice of the user for the next start.

## Alternatives

| Option | Rejected because |
|--------|------------------|
| What mlx-vlm offers | Needs a copy of the model on the disk (106 GB for Flash-Next), and gave 3 to 16 tokens/s with the help of the cache of macOS |
| To guess the experts and check later | With half of them in memory, nearly every word misses at least one |
| To remember the usual experts between two starts | The first answer would be faster, but the start longer. To see again if the first answer is a problem |

## Limits

- Only for the models that run with mlx-vlm, and whose files hold the experts in the usual form (`switch_mlp`). Not for DeepSeek V4.1, Inkling, LFM2, gpt-oss, Gemma 4 nor Llama 4.
- Not for a model shared by several Macs.
- The speed depends on the disk. Nadir does not measure it: a disk slower than 2 GB/s will not reach the target.
