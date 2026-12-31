# ADR 011 — One model on several Macs

**Date:** 2026-12-30  
**Status:** Accepted (MLX-270), after a trial on two real Macs. Decision 6 added on 2026-12-31 (MLX-297)

## Context

With ADR 010, each Mac runs a whole model. A model that is too large for one Mac runs nowhere, even when two linked Macs have enough memory together.

A model can be cut in two ways:

- **By layers**: each Mac keeps some layers, and the Macs work one after the other for each token. The memory adds up. One request is not faster.
- **Inside each layer**: all the Macs work together. It can be faster, but needs equal parts and a very fast link (RDMA over Thunderbolt 5).

### Trial on one Mac, 2026-12-30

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

### Trial on two Macs, 2026-12-30

The same model, on the Mac Studio (M5 Ultra) and a MacBook Pro (M4 Max, 48 GB), TLS 1.3 with certificates made for the trial. The cable was a USB 2 one (about 38 MB/s, 0.7 ms there and back), not Thunderbolt.

| Layers, Studio + MacBook | Link | Tokens/s | 4 requests | First word (6,423 tokens) | Memory |
|---|---|---|---|---|---|
| 64, alone | | 48.7 | | 3.2 s | 19 GB |
| 56 + 8 | cable | 36.5 | 112 | 5.3 s | 16 + 4.5 GB |
| 46 + 18 | cable | 32.8 | 99 to 101 | 9.2 to 9.5 s | 14 + 7 GB |
| 46 + 18 | Wi-Fi | 27.0 | 81 | 11.2 s | 14 + 7 GB |
| 32 + 32 | cable | 26.1 | 79 | 16.4 s | 10 + 10 GB |

- The fastest Mac must take as much as it can: this is the rule of decision 2.
- Quality: token by token, both chips give the same numbers. When they read a block of text, they round in another way. Distance between the probabilities of the words (KL, 84 words): 0.0006 to 0.0007, and 0.0006 for one Mac that reads in blocks or not. So an answer can differ from the one of a single Mac.
- An engine killed on either Mac: the other one stops in less than a second. This needed a fix: mlx can wait for ever for an engine that is gone, so the road now tells Nadir to stop its engine.
- Cable removed during an answer: both engines stopped after 10 seconds.
- **Not tried yet:** a Thunderbolt cable, starting again after a failure.

### Trial with a model too large for one Mac, 2026-12-30

`Qwen3.5-397B-A17B-4bit`: 224 GB, 60 layers. The same two Macs and the same USB 2 cable, with two Nadirs made for the trial. The Mac Studio has 256 GB: Nadir can use 240 GiB of it, but does not count the other programs, and Docker held about 36 GB. So the trial set its limit to 210 GiB.

| 52 + 8 layers | Result |
|---|---|
| Download by the MacBook, alone | 8 files, 37 GB, about 5 minutes on Wi-Fi |
| Start | 80 to 106 s |
| Tokens/s, one request | 42 to 50 |
| Tokens/s, 4 requests | 118 |
| First word (5,698 tokens) | 4.2 to 4.5 s |
| Weights in memory | 180 + 28 GiB |

- The first start failed. macOS stops a GPU program that waits too long, and the MacBook waited with its GPU while the Mac Studio still prepared its weights. Now each Mac prepares its own weights, then they wait for each other without the GPU.
- **Not explained:** with this fix, two clean starts still failed, because the road between the Macs closed during the load. The next eight did not show it: seven answered, and the result of one was not read. The log of the model now gives the reason when a road closes on an error.

### Trial with a direct cable (RDMA), 2026-12-31

A Mac Studio (M5 Ultra) and a MacBook Pro (M4 Max), Thunderbolt cable at 20 Gb/s, trial scripts with mlx-lm. A small exchange takes 0.02 ms with RDMA and 0.10 ms without, at the same rate (17 to 18 Gb/s).

| Tokens/s | gpt-oss-20b | Qwen3.8-27B oQ4e |
|---|---|---|
| Mac Studio alone | 187 | 48.9 |
| MacBook Pro alone | 124 | 27.2 |
| Inside each layer, with RDMA | 157 | 43.5 |
| Inside each layer, without RDMA | 95 | 28.8 |
| By layers, half and half | 103 | 29.8 |

- Inside each layer, RDMA is what makes the difference. By layers, it changes nothing.
- The slowest Mac decides, so this cut is for two Macs of a similar power.
- Reading a text of 4,000 tokens is slower than alone: 11.4 s before the first word, and 1.8 s on the Mac Studio.
- When the program of one Mac was killed during an answer, the engine of the other stayed blocked. This is why decision 6 keeps a road beside the cable.

Then with the code of Nadir, `Qwen3.8-27B-oQ4e-mtp`, on the same two Macs and the same cable:

| | Tokens/s, one request | Tokens/s, 8 requests | First word (5366 tokens) |
|---|---|---|---|
| Inside each layer, with RDMA | 42.2 | 151 | 14.9 s |
| By layers, 32 + 32 | 25.9 | 148 | 13.3 s |
| By layers, 52 + 12 | 36.3 | 212 | 5.0 s |

- With two different chips, RDMA is a little faster for one answer, and clearly slower to read a text or to answer several requests: both Macs wait for the slowest. By layers, the fastest Mac takes more. So decision 6 asks for the same chip.
- The engine of either Mac killed during an answer: the answer ended and both programs stopped in less than half a second.
- The cable removed during an answer: the answer ended and both programs stopped in less than 2.5 seconds.
- **Not tried yet:** two Macs with the same chip, more than two Macs.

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

A helper never calls the main Mac (ADR 010), but the engines form a ring: each one sends to the next. So the main Mac opens both roads of each helper, the one that arrives and the one that leaves (MLX-293):

- To start, the main Mac gives the name of the model, the layers of each Mac, the settings, and the fingerprint of the files of this part. No path, no command and no address. The helper refuses other files, another version of Nadir, a part that is too large, and a model that needs its own Python code.
- The helper then listens on a port of its own, free at that moment, and gives it in its answer. It only accepts the certificate of the main Mac. Without both roads in 60 seconds, the part ends.
- One program holds the engine and its roads, so they end together. The gateway of the helper keeps this program: it ends with the link, and with Nadir.
- The settings that keep the engines in step (requests at once, size of the cache) are those of the main Mac, whatever the memory of each Mac.

RDMA goes around this road, and nothing encrypts it: see decision 6.

### 4. When a Mac stops, the model stops

- The road closes on both sides, and each Nadir then stops its own engine. A removed cable closes nothing by itself: the road is given up after about ten seconds of silence.
- The answers in progress end with an error. The model starts again when all its Macs are there.
- Each Mac has the model in its list. The one of the main Mac says who shares it, and with how many layers each. Its process is the program of its part: to stop it is enough to stop all the Macs (MLX-294).
- It is ready when it has answered a first question, because only an answer needs all the Macs. When a start fails, the main Mac asks each helper to end its part, and the helper says why its engine had stopped. The page can then name the Mac.
- While a Mac is away, nothing is tried: a start would only fail. When it is back, the model has all its tries again.

### 5. Each Mac only downloads the files of its layers

- The main Mac gives the name of the model on Hugging Face, its exact version, and the layers of each Mac. It gives no file name, no address and no key: the helper reads the list of files itself, and downloads with its own key (MLX-296).
- A file often holds more layers than needed. For `Qwen3.8-27B-oQ4e-mtp`, 18 of the 64 layers are in 3 of the 4 files: 12.5 of 17.5 GB.
- The engine does not say when a file is missing: it would answer with wrong numbers. So the helper checks that all the files of its part are there before each start, and the main Mac compares their fingerprint.
- A folder with some of the files has a mark. It is never a model of the helper, for its page or for its apps.
- Another cut can need other files. So Nadir takes the last cut again when it still fits, and shows any new download before it starts.

### 6. Inside each layer, by a direct cable that both Macs allow

RDMA over Thunderbolt cannot be encrypted. It is a cable between two Macs, without any network: only somebody who touches the cable or one of the Macs can listen. The administrator decides if this is enough:

- It is off by default. Each Mac allows it for itself, on its own page, and the page says that it is not encrypted. The main Mac cannot allow it for a helper.
- Then Nadir decides alone. Each Mac announces its RDMA ports that are ready, with their address. Two ports on the same network are the two ends of a cable.
- Nadir cuts inside the layers when this cable is there, both Macs have the same chip, the engine can do it for this model, half of the model fits on each Mac, and the time expected for a word is shorter than by layers. In all the other cases, it cuts by layers as before, also when RDMA is there.
- Two Macs only. Each one needs all the files of the model.
- If the cable is not there at the next start, the same Macs share the model by layers, with the files that they have.
- A model that fits on one Mac is still never cut.

The engines find each other through one TLS road of decision 3, so nothing more listens on the network. This road takes the same cable and stays open: when a Mac stops or the cable is removed, it ends, and each Nadir stops its engine as in decision 4.

macOS turns RDMA on (in recovery mode), and the port needs an address outside of the Thunderbolt bridge. Nadir has not the right to do either: its page says what is missing.

## Threats

| Threat | What protects |
|---|---|
| Somebody listens to the numbers between two Macs: the text can be found from them | TLS 1.3. With the direct cable, only the cable itself, that both administrators accepted |
| Another computer sends numbers to an engine | Certificate of the link, and an engine that only listens on its own Mac |
| The main Mac is controlled by somebody else, and makes a helper download something | Only with the permission of ADR 010, only the files of a model, nothing of it is run as code, and the page of the helper shows them |
| A helper is controlled by somebody else | It sees the texts of this model and can change the answers, as in ADR 010 |

## Alternatives

| Option | Rejected because |
|--------|------------------|
| The cluster of mlx-vlm | Starts the other Macs through SSH: a new access to protect |
| Inside each layer, for every model and every link | Slower than by layers without RDMA, or with Macs of a different power |
| RDMA as soon as it is there, without asking | It is not encrypted: a person must accept it |
| Engines that listen on the network | No key and no encryption |

## Next tickets

1. The helper starts and stops its part, with an order of ADR 010, and gives its free memory and its speed. Done in MLX-293.
2. The two Macs start, stop and start again together. The answers in progress end with an error. Done in MLX-294.
3. The page: **Share between Macs** on a model that is too large, with the part of each Mac before the start. Done in MLX-295.
4. The files: each helper downloads its part by itself. Done in MLX-296, and tried with a model too large for one Mac.
5. The fastest link: the direct cable, when both Macs allow it. MLX-297.
