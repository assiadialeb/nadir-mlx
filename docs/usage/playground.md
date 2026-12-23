# Playground

Try a model without another app: open **Playground** in the sidebar, choose a model and write a message.

The menu lists the Text, Vision, Images, Voice and Transcription models that are running, and those that are asleep: they wake up at the first message, which takes longer. Search and Ranking models cannot be tried there yet. To use another model, turn it on in **Models** first.

## What you can do

- **Add Picture**, or paste one, with a Vision model. A conversation can hold 8 pictures. They are made smaller before they are sent.
- **Stop** an answer. What is already written stays in the conversation.
- **New Conversation** starts from nothing.
- Change the model during a conversation: the new one reads what was said before. A Text model does not see the pictures.
- **Enter** sends the message, **Shift + Enter** starts a new line.

## Create images

Choose an Images model and describe what you want to see. Each message makes one new image: the model does not know the ones before.

- **Options** gives the size and the quality. A small or fast image comes sooner.
- **Save Image** keeps it on your Mac. Otherwise it is gone when you leave the page.
- **Stop** stops waiting. The model still finishes the image it started, then it is free.
- Under the image: the time it took and its size.

If an image takes more than 5 minutes, Nadir gives up: choose a smaller size, or see the timeouts of the [image runbook](gateway-runbooks/image.md).

## Hear a text

Choose a Voice model, write a text and press **Send**: the sound comes with a player.

- **Options** gives the voice and the speed. Choose a voice that speaks the language of your text.
- **Save Sound** keeps it on your Mac as a WAV file.
- A text can have 5,000 characters.

## Read a sound

Choose a Transcription model, then **Choose Sound File** and **Transcribe**. **Copy Text** copies the result.

- A file can weigh 25 MB. WAV and MP3 always work; other kinds, such as M4A or a video, need `ffmpeg` (`brew install ffmpeg`).
- **Options** gives the language spoken in the file. By itself, a model can be wrong on a short sound.

## Options of the chat

| Option | Meaning |
|---|---|
| Instructions | What the model must know or do in the whole conversation (system prompt) |
| Skills | Instructions kept in Nadir, see below |
| Tools of Nadir | Let the model read and manage your models, see below |
| Temperature | From 0 (steady) to 2 (inventive). Empty: the choice of the model |
| Maximum length | Of one answer, in tokens. The reasoning counts too |

They apply to the next message, and only to this page: the options of the model for your apps do not change.

## Skills

A skill is a set of instructions that teaches a model how to do a task: write in a style, review a text, follow a procedure. It works with any model that chats.

Open **Options**, then **Manage Skills**:

- **Write a Skill**: give a name, a description and the instructions.
- **Add a Folder** or **Add a .zip File**: a skill made elsewhere, with its `SKILL.md` file at the top of its folder. `SKILL.md` starts with a `name` and a `description` between two lines of three hyphens; the instructions follow.
- **Read**, **Edit** or **Remove** a skill. The switch hides it from the playground without removing it.

Then tick the skills of your conversation in **Options**. Above your message, Nadir shows which ones are in use and how much of what the model can read they take. A long skill makes the first answer slower.

Good to know:

- A skill commands the model. Read one that comes from the internet before you use it.
- Only the instructions are kept. Nadir shows the names of the other files, but the model cannot read them, and Nadir never runs a script.
- Skills only apply to the playground. The answers that your apps get do not change.
- They are kept in `data/skills`, with the data of Nadir: an update of the app does not touch them.

## Tools of Nadir

With **Tools of Nadir** on, in **Options**, a model can look at your models and manage them. For example: "Which models are running?" or "Stop the image model and start Whisper".

- The tools are off until you turn them on, in each conversation. They are the [tools of the MCP server](mcp.md#tools), without its key: you do not need to turn it on.
- Nadir asks you before each action that changes something. It shows the action, the model concerned and the values. Actions that only read run at once.
- Each action and its result stay in the conversation: click one to read it.
- **Stop** ends the exchange. An action that has started still ends.
- For one message, a model can do 10 actions. Then it must answer.
- A model cannot stop or restart itself, nor start one that does not fit in the free memory.
- To let it change the options of the models, turn on **Let it change their options** in **Settings > Advanced**.

Only an administrator can use the tools, and only with a model that was taught to call them: for the others, the page says so. A small model can choose the wrong action: read before you allow.

## Under each answer of a chat

- **First token**: the wait before the first word, reasoning included.
- **Tokens/s**: how fast the model writes. Not shown for an answer of a few words.
- **Reused**: the part of the conversation that the model did not have to read again. Shown when the model reports it.

## Privacy

The conversation stays on the page: it is gone when you leave it. Nadir does not write it in its database. The requests appear in **Activity**, with their times and sizes but not their content.
Answers are shown as text: HTML or a script written by a model never runs, and links are not clickable.
