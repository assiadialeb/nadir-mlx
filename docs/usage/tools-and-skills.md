# Tools and skills

**Tools and Skills**, in the sidebar, holds what a model can use besides its own knowledge. Only an administrator sees this page.

| | What it gives to a model |
| --- | --- |
| **Tools** | Ways to act: read a file, search a site, add an event. They come from Nadir itself, or from MCP servers |
| **Skills** | Instructions, to do a task your way |

Both serve in the [Playground](playground.md), and for the apps that use the API with a [specialized model](specialized-models.md).

## Basic tools

A model guesses badly at some simple things: which day it is, a date in 30 working days, an exact calculation, the number of words of a text, its own cost. Nadir has six small tools for that. They run on the Mac, without the internet, and change nothing. There is nothing to install.

| Tool | What it gives |
| --- | --- |
| `now` | The date, the day, the time and the week, here or in another time zone |
| `date_add` | The date some days, weeks, months, years or working days after or before another one |
| `date_between` | The time between two dates, with the working days |
| `calculate` | An exact result: `0.1 + 0.2` is `0.3`. It says when a result is rounded |
| `count_text` | The words, characters, lines and paragraphs of a text, and how many times a word or a letter is there |
| `usage` | The requests, the tokens and the cost since a moment, for the API key that asks |

Tick **basic-tools** in the options of the [Playground](playground.md#tools), or in a [specialized model](specialized-models.md#add-tools) for your apps. No model has them at first.

- They take about 550 to 800 tokens in each message, depending on the model.
- The model decides when to use them: a small one can forget, and guess. If it does, write in its instructions: "Use your tools for any calculation or date."
- Working days are Monday to Friday. The public holidays are not removed.
- To give only the date, without a tool, use [Give it the date](specialized-models.md#give-the-date).

### What a model used and cost

With `usage`, a model can answer "How much did these answers cost?", or an agent can write its cost in a ticket when its work is done. For example, in its instructions: "When you start, ask for the time with `now`. When you finish, ask for `usage` since that time, and write the tokens and the cost in the ticket."

- **It counts the API key that asks**, and no other one. Two agents that share a key at the same time are counted together: [give a key to each agent](people-and-keys.md). In the Playground, it is what the administrator used, with the apps that have the key of the gateway.
- **Who can ask the model can ask for this number.** Do not tick basic-tools for a name that serves the public, if the usage of its key is not public.
- **What the question in progress uses is given apart**, under `since_this_question`: it still grows. There is no count for each conversation, nor for each answer: the model gives the time of the first message.
- A model needs a [price](prices-and-budgets.md). Without one, the tool gives the tokens, and says that the cost is not known.

## Tools

Open **Tools and Skills**. A server is one of two kinds.

| Kind | What you give |
| --- | --- |
| Web address | An address such as `https://example.com/mcp`, and a key if the server asks for one. When it has a sign-in page, Nadir opens it |
| Program | The command that starts it, such as `npx -y @modelcontextprotocol/server-filesystem ~/Documents`, and its keys |

Nadir connects at once, and only keeps a server that answers.

### Sign in to a cloud service

Many services on the web ask you to sign in rather than to give a key. Add their address, and leave the key empty.

1. Nadir opens the page of the service in your browser. **Tools and Skills** shows the name of the site: check it before you sign in.
2. Sign in, and accept. The page then says that you can go back to Nadir.
3. Nadir connects by itself. Choose the tools.

Do it on the Mac where Nadir runs: the service sends the answer to this Mac only.

- Nadir renews the access by itself. When the service refuses, the server shows **Signed out**: choose **Sign In**. No model can use it in the meantime.
- **Sign Out** removes the access from the Keychain. To also end it at the service, remove Nadir-MLX from the connected apps of your account there.
- Everybody who uses these tools acts with the account that signed in. Use an account with only the rights they need.

Some services do not accept a new app by themselves. Declare Nadir on their site, with the return address that Nadir shows under **The server asks for a client ID**. Then write the client ID, and the secret if there is one.

### Choose the tools

No tool is allowed at first. Open **Tools** under the server, tick those that a model can use, then **Save Tools**. A model never sees the others, and Nadir refuses to run them.

- The tools are in two groups: those that **only read**, and those that **can change something**. This comes from what the server says of itself. A tool without this information is in the second group.
- The page says about how many tokens the allowed tools take in each message: a small model gets lost when there are many.
- **Check Now** asks the server for its tools again, and says what changed. A new tool is off. A tool that only read, and can now change something, is turned off.

Then choose where the server serves:

- **In a conversation**: in the options of the [Playground](playground.md#tools).
- **For your apps**: in a [specialized model](specialized-models.md#add-tools). Nadir then runs the tools itself, without a question. The page says which names use a server, and warns you before you remove it.

### Good to know

- **A program runs with your rights.** It can read, change and send your files. Nadir shows the command, and asks if you trust it.
- A program only runs for the time of an action: it remembers nothing from one action to the next.
- **The keys are in the Keychain of the Mac.** Nadir never shows them again, never writes them in a log and never gives them to a model.
- In the Playground, Nadir asks you before each action of an added server, even those that only read: it cannot check what a server says of itself. If you trust a server, turn on **Do not ask for the tools that only read**.
- An address must start with `https`, except on this Mac or your local network.
- What opens a cloud service is also only in the Keychain. A [backup](backups.md) does not hold it: after an import on another Mac, sign in again.

A server receives what the model sends it, and the model reads its answers: a text written by someone else can try to command it. Only add servers you trust, and read each action.

## Skills

A skill is a set of instructions that teaches a model how to do a task: write in a style, review a text, follow a procedure. It works with any model that chats.

Open **Tools and Skills**, then **Skills**:

- **Write a Skill**: give a name, a description and the instructions.
- **Add a Folder** or **Add a .zip File**: a skill made elsewhere, with its `SKILL.md` file at the top of its folder. `SKILL.md` starts with a `name` and a `description` between two lines of three hyphens; the instructions follow.
- **Read**, **Edit** or **Remove** a skill. With the switch off, nothing uses it, but its text is kept.

Then choose where it serves:

- **In a conversation**: tick it in the options of the [Playground](playground.md#skills).
- **For your apps**: tick it in a [specialized model](specialized-models.md#add-skills). Every request with this name follows it.

Good to know:

- A skill commands the model. Read one that comes from the internet before you use it.
- Only the instructions are kept. Nadir shows the names of the other files, but the model cannot read them, and Nadir never runs a script.
- The page says which specialized models use a skill, and warns you before you remove it.
- They are kept in `data/skills`, with the data of Nadir: an update of the app does not touch them.
