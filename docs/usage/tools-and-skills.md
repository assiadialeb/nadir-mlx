# Tools and skills

**Tools and Skills**, in the sidebar, holds what a model can use besides its own knowledge. Only an administrator sees this page.

| | What it gives to a model |
| --- | --- |
| **Tools** | Ways to act: read a file, search a site, add an event. They come from MCP servers |
| **Skills** | Instructions, to do a task your way |

Both serve in the [Playground](playground.md). A skill can also serve for the apps that use the API.

## Tools

Open **Tools and Skills**. A server is one of two kinds.

| Kind | What you give |
| --- | --- |
| Web address | An address such as `https://example.com/mcp`, and a key if the server asks for one |
| Program | The command that starts it, such as `npx -y @modelcontextprotocol/server-filesystem ~/Documents`, and its keys |

Nadir connects at once, and only keeps a server that answers.

### Choose the tools

No tool is allowed at first. Open **Tools** under the server, tick those that a model can use, then **Save Tools**. A model never sees the others, and Nadir refuses to run them.

- The tools are in two groups: those that **only read**, and those that **can change something**. This comes from what the server says of itself. A tool without this information is in the second group.
- The page says about how many tokens the allowed tools take in each message: a small model gets lost when there are many.
- **Check Now** asks the server for its tools again, and says what changed. A new tool is off. A tool that only read, and can now change something, is turned off.

Then choose the server in the options of the [Playground](playground.md#tools).

### Good to know

- **A program runs with your rights.** It can read, change and send your files. Nadir shows the command, and asks if you trust it.
- A program only runs for the time of an action: it remembers nothing from one action to the next.
- **The keys are in the Keychain of the Mac.** Nadir never shows them again, never writes them in a log and never gives them to a model.
- Nadir asks you before each action of an added server, even those that only read: it cannot check what a server says of itself. If you trust a server, turn on **Do not ask for the tools that only read**.
- An address must start with `https`, except on this Mac or your local network.
- Servers that need a sign-in page do not work: use a key.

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
