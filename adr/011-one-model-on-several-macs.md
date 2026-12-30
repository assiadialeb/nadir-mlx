# ADR 011 — One model on several Macs

**Date:** 2026-12-30  
**Status:** Proposed (MLX-270). To accept after the trial on two real Macs.

## Context

With ADR 010, each Mac runs a whole model. A model that is too large for one Mac runs nowhere, even when two linked Macs have enough memory together.

A model can be cut in two ways:

- **By layers**: each Mac keeps some layers, and the Macs work one after the other for each token. The memory adds up. One request is not faster.
- **Inside each layer**: all the Macs work together. It can be faster, but needs equal parts and a very fast link (RDMA over Thunderbolt 5).

### Trial, 2026-12-30

Two engines on **one** Mac Studio (M5 Ultra), as if they were two Macs: `Qwen3.8-27B-oQ4e-mtp`, 64 layers cut in 46 and 18, temperature 0, no fast generation.

| | Tokens/s | First word (23 tokens) | First word (6,423 tokens) | Memory |
|---|---|---|---|---|
| One engine | 43.7 | 117 ms | 3.24 s | 19 GB |
| Two engines, no encryption | 44.0 | 173 ms | 3.23 s | 14 + 7 GB |
| Two engines, TLS 1.3 | 43.6 | 109 ms | 3.26 s | 14 + 7 GB |
| TLS, slower network added: 0.5 ms each way | 41.6 | 119 ms | 3.25 s | |
| TLS, slower network added: 3 ms each way | 29.1 | 167 ms | 3.32 s | |

- The two answers (200 and 40 tokens) were the same as with one engine, to the last character. The answers with the slower network were not compared.
- When one engine was killed during an answer, the answer ended in less than two seconds and the other engine stopped too, within five seconds. The stream ended without an error message: Nadir must add it.
- **Not tried yet:** two real Macs, a slower second Mac, a removed cable, several requests at once, starting again after a failure.

## Decision

### 1. By layers, with mlx-lm

mlx-lm cuts by layers, accepts unequal parts, and its server can do it. Nadir adds the choice of the parts (`--parts`), because this server only cuts into equal ones. In mlx-lm 0.32.2 this exists for Qwen2, Qwen3, Qwen3-Next, Qwen3.5 to 3.8, DeepSeek V2 to V4.1, GLM-4, Mistral 4, Ministral 3, MiniMax M3, Muse Spark and Ling (Bailing). Not for Qwen4, Gemma 4 nor gpt-oss.

### 2. Nadir chooses the parts

Nadir reads the size of each layer, the free memory of each Mac and its speed. The sum of the times must be the smallest, so:

- a Mac that is not needed is left out: a model that fits on one Mac is never cut;
- the fastest Macs take as much as their memory allows;
- the main Mac always has a part, as it answers the requests.

### 3. The engines only talk through Nadir, with TLS 1.3

The engines send their numbers without protection and without a key. So each one only listens on `127.0.0.1`, and Nadir carries the numbers to the other Mac in TLS 1.3, with the certificates of the link of ADR 010. The trial shows no cost for this.

RDMA goes around this road: nothing could encrypt it. So no cut inside the layers in this version.

### 4. When a Mac stops, the model stops

- The road closes on both sides, so no engine waits. A removed cable closes nothing by itself: the road is given up after about ten seconds of silence.
- The answers in progress end with an error. The model starts again when all its Macs are there.

## Threats

| Threat | What protects |
|---|---|
| Somebody listens to the numbers between two Macs: the text can be found from them | TLS 1.3 |
| Another computer sends numbers to an engine | Certificate of the link, and an engine that only listens on its own Mac |
| A helper is controlled by somebody else | It sees the texts of this model and can change the answers, as in ADR 010 |

## Alternatives

| Option | Rejected because |
|--------|------------------|
| The cluster of mlx-vlm | Starts the other Macs through SSH: a new access to protect |
| Inside each layer, with RDMA | Not encrypted, equal parts, and Thunderbolt 5 on every Mac. To see again if speed becomes the need |
| Engines that listen on the network | No key and no encryption |

## Next tickets, if this is accepted

1. The trial on two real Macs, with the numbers above.
2. The helper starts and stops its part, with an order of ADR 010, and gives its free memory and its speed.
3. The two Macs start, stop and start again together. The answers in progress end with an error.
4. The page: **Share between Macs** on a model that is too large, with the part of each Mac before the start.
5. The files: the helper downloads the model by itself, as for the other models.
