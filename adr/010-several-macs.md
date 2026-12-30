# ADR 010 — Several Macs: one main Nadir and its helpers

**Date:** 2026-12-25  
**Status:** Accepted (MLX-224), changed by MLX-242: a helper can let the main Mac manage its models, see [10](#10-a-helper-can-let-the-main-mac-manage-its-models)  

## Context

A company starts with one Mac and adds others when it has more requests, or a model that does not fit. The apps must keep one address, one key and the same model names (MLX-208).

A trial was made on 2026-12-25: a Mac Studio sent requests to a MacBook Pro (Nadir v0.7.3, `Qwen3-VL-4B-Instruct-4bit`, streamed answers, one request at a time), directly and through a relay of forty lines.

| Measure (median, largest value in brackets) | Cable (USB network) | Wi-Fi |
|---|---|---|
| Small request, through the relay | 2.0 ms (3.0) | 6.7 ms (91) |
| First word, through the relay | 249 ms (302), and 252 ms without the relay | 320 ms (492) |
| Per word, through the relay | 6.5 ms, the same without the relay | 6.5 ms |
| Longest silence in an answer, through the relay | 13 ms (17) | 90 ms (262) |

| First word of the next question, by cable | Cache kept | Cache lost |
|---|---|---|
| Conversation of 317 tokens | 86 ms | 188 ms |
| Conversation of 9,202 tokens | 354 ms | 9,123 ms |

So a relay costs nothing that a user can see, and moving a long conversation to another Mac costs seconds. "Cache lost" was one conversation, new to the same MacBook: it stands for another Mac of the same speed. Not measured: several requests at once, a large model, and the checks of the real gateway.

## Decision

### 1. One main Nadir, and helpers

- The apps talk to the **main** Nadir only. It checks the key, the models of the group, the budget and the protection rules, chooses the Mac, counts the usage and sends the measures.
- A **helper** runs engines for the main one. It decides what only it knows: wake or refuse a model, its memory, and its queue.
- A helper has one main Nadir. A main Nadir can have several helpers. A helper cannot be the main one of others.
- A helper keeps its own page and its own gateway for local use. Its queue covers both kinds of requests.

### 2. The link carries requests for engines, not for the gateway

The main Nadir prepares the request as for an engine of its own Mac: rules applied, name and instructions added. In the code, an engine of a helper is one more `GatewayTarget`, so chat, voice, images, search and the four API formats keep one path.

- The helper opens one more port, **11382**, only while a link exists. Its gateway keeps it, so the requests of both Macs wait in one queue.
- Through it, the main Nadir can read the state, and use the engines. Nothing else, unless the helper gives the permission of [10](#10-a-helper-can-let-the-main-mac-manage-its-models): no page, no setting, no start of a program. Images and sounds travel inside the request: the helper follows no path and no address.
- The helper never calls the main Nadir after the link is made.

### 3. A code to link, certificates afterwards

**To link:**

1. On the main Mac, a signed-in administrator asks for a code. Nadir listens on port 11382 for five minutes at most.
2. The code has 16 characters (80 random bits). It works once, and five wrong tries cancel it. Only its owner sees it: it is never in a log.
3. On the other Mac, the administrator writes the address and the code. The code is not sent: each side proves that it knows it, with a proof (HMAC-SHA-256) that covers both certificates. A computer in the middle has another certificate, so its proof is wrong.
4. The main Mac shows the name and the address of the other one. **The administrator accepts it.** Before that, it receives nothing.

**Afterwards**, at each connection, both sides present their certificate and accept only the one of the link. An address proves nothing, so it can change.

- Each Nadir makes its own certificate. Its private key is a file that is encrypted; the password of this file is in the Keychain.
- Either side can end the link. The helper closes its port and the connections in progress; the main Nadir forgets the certificate.
- MCP and the helper itself cannot make, accept or end a link of the main Nadir.

### 4. TLS 1.3 for all the traffic of the link

No option turns it off, by cable either. The traffic between the apps and the main Nadir does not change: it is still `http`, see [Threats](#threats).

Tried with the Python of the app: a caller with another certificate or without one is refused, and so is a false helper. On one Mac, encryption added about 0.1 ms to a request, and 21 ms to the first one of a connection, which stays open.

### 5. The data stays on the main Mac, in SQLite

People, keys, groups, prices, budgets, rules and usage exist on the main Mac only. The helper receives none of them, writes no line of usage for these requests, and keeps no text in its logs or monitoring tools.

Only the main Mac writes in it, as today, so **several Macs do not need PostgreSQL**. This changes the first idea of MLX-208, which was PostgreSQL as soon as there are several Macs. It stays possible for those who have it, and becomes necessary with a second main Nadir (MLX-229), which would write in the same database.

### 6. One name, one model

- The helper announces each model: its files, its kind, its engine settings and its state.
- The main Nadir decides the rules, the prices and the groups. A model that only a helper has is closed to all the groups until the administrator opens it.
- The names, instructions and specialized models of a model that only a helper has are written there, with its settings. When both Macs have it, those of the main Mac are used.
- Two Macs share a name only when the model is the same: same configuration, conversation template and weight files (names, sizes and headers), and same settings that change an answer. Otherwise the administrator sees the difference, and the name stays with the Mac that had it first.
- The clients never see which Mac answers, nor the real model (MLX-210).

### 7. Choose the Mac

In this order: a Mac that has the model ready; the one that knows the conversation, if it has a free place; then the shortest expected answer, from the time measured on each Mac with as many requests in progress.

To recognize a conversation, the main Nadir keeps in memory a fingerprint of its beginning, with the caller and the name. No text is kept, and a restart forgets it. When all the places are taken, the requests wait on the main Mac in one queue, with the limit that each helper announces. A short conversation can move freely.

### 8. When a Mac stops

- The main Nadir reads the state of each helper every two seconds. After two failures, or one refused connection, it stops sending requests there. The helper comes back by itself.
- A request without a first word goes once to another Mac that has the model. It is counted once.
- An answer that has started ends with a clear error. It is never continued by another Mac.
- **If the main Mac stops, the service stops.** MLX-229 is for that.

### 9. Two versions of Nadir

The link has its own number, which changes only when its messages change. With the same number, two versions of Nadir work together, so the Macs can be updated one after the other. With another number, the helper is put aside, and the page says which Mac to update.

### 10. A helper can let the main Mac manage its models

A company wants to manage the models of all its Macs from one page (MLX-242). Each helper decides:

- The permission is on the page of the helper, **off by default**. Only an administrator of the helper gives it and takes it back. The main Nadir cannot ask for it, nor MCP. It ends with the link.
- The helper reads the permission at each order. Without it, the answer is 403 and nothing changes.
- The orders are a fixed list: **start, stop, delete, check, set and install a model, replace its specialized names, and run or stop its part of a shared model** ([ADR 011](011-one-model-on-several-macs.md)). The main Nadir names a model by the number that the helper announced, or by its Hugging Face name to install it. It sends no path, no command and no address.
- The helper does the work with the functions of its own page, so with the same checks: settings, memory, disk and names of folders.
- **A model that needs its own Python code** is never allowed from another Mac: this setting is refused in an order. Only the page of the helper can turn it on.
- The same for the direct access from the network, for the folder of an adapter, and for the rules and names of its own apps. A model that speeds up another one must already be on the helper: a name of Hugging Face would start a download.
- The helper downloads by itself, with its own Hugging Face key. The key never travels.
- The helper writes each order in its log.

## Threats

| Threat | What it can reach | What protects |
|---|---|---|
| Somebody reads the code | Nothing alone. With an access to the network, in the five minutes: ask to be a helper | One use, and the administrator accepts the name that they expect |
| A false Mac takes the address of a helper | Nothing: the connection stops before the request | Certificate of the link |
| Somebody listens to the link, or changes it | The size and the time of the requests | TLS 1.3 |
| Somebody finds port 11382 | Nothing: refused before any request. They can try to saturate it | Certificate, firewall, port closed without a link |
| **A helper is controlled by somebody else** | The questions and answers that it handles, false answers, and false counts of tokens. Not the keys, the people, the prices, nor the traffic of the other Macs | Rules that hide values apply before the request leaves the main Mac. Answers are checked like those of a local engine. End the link: it receives nothing more |
| A helper is stolen, switched off | Its models and its files, if the disk is not encrypted | FileVault, and end the link |
| **The main Mac is controlled by somebody else** | Everything: people, usage, texts, and the engines of the helpers. Not the pages nor the other files of the helpers. With the permission of 10: also delete their models, or fill their disk with others | The permission is off by default, and the orders are a fixed list that never runs code of a model. The same protections as today. It is the Mac to protect first |
| An old backup is read | No key: a backup holds no secret of the link | After an import on another Mac, link again |
| Somebody listens between an app and the main Nadir | Keys and texts: this part is `http` today | Not changed here. A proxy with `https` in front of Nadir |

The helper does not apply the rules again. It would need the rules and the values to hide, which is more to steal, and it is trusted with the text anyway. Put a helper in the same place, and under the same responsibility, as the main Mac.

## Alternatives

| Option | Rejected because |
|--------|------------------|
| Equal Nadirs, that agree together | People, budgets and usage would have to agree at each request. Much harder to prove right, for a gain only when the main one stops |
| Send to the gateway of the helper, with a key | Works today, as in the trial, but the text and the key are not encrypted, rules and usage exist twice, and the key opens more than the engines |
| Open the ports of the engines | They have no key and no encryption |
| A code of 6 digits | Somebody in the middle could try them all, unless a special protocol is added |
| Certificates of a public authority | Needs a name on the Internet for each Mac |
| PostgreSQL for several Macs | One more server to install and save, while only one Mac writes |
| One model cut between several Macs | Another need: a model that is too large for one Mac. Not in this version |

## Consequences

- With no helper, no port opens and the path of a request does not change.
- `cryptography` comes with `mlx-vlm` today: it becomes a direct and pinned dependency.
- macOS can ask to accept incoming connections on the helper.
- A cable is advised between the Macs. When a helper has several addresses, the fastest is used: it gives them with its state, and the main Mac measures them when they change or when the helper is lost (MLX-240).
- An image made by a helper travels inside its answer. The main Mac keeps it, and gives the link.
- A long conversation is not summarized when only a helper has the model: the main Mac would need its files.
- A model that has the same files on several Macs has one group of settings (MLX-249). The main Mac sends them, once for each change, with the order of 10. A helper that refuses them, or that was changed on its own page, keeps its settings until the administrator asks again. What depends on the memory of a Mac is never sent.
- Second human review for MLX-225, MLX-226 and MLX-242.
