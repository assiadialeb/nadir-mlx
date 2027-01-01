# Playground

Try a model without another app: open **Playground** in the sidebar, choose a model and write a message.

The menu lists the Text, Vision, Images, Voice and Transcription models that are running, and those that are asleep: they wake up at the first message, which takes longer. The menu then shows them as starting, and keeps your choice. If the model you chose does not start, or is turned off, the page asks you to choose another one: it never changes the model by itself. Embedding and Ranking models cannot be tried there yet. To use another model, turn it on in **Models** first.

## What you can do

- **Add Image or PDF**, or paste one, with a Vision model. A conversation can hold 30 images. They are made smaller before they are sent.
- Each page of a PDF becomes an image, so a model reads at most 30 pages. It takes about one second for each page on a recent Mac, longer on an older one. It also uses memory: with Qwen3-VL-4B, 15 scanned pages needed 12 GB in all, and 30 pages 20 GB. On a Mac with little memory, give fewer pages. Click a page to remove it. For a longer file, make a PDF with the pages you need. Your own apps must send pictures: the API does not read PDF files.
- An OCR model, such as GLM-OCR, is made to read one page. The Playground asks for each page alone, then shows the answers under **Page 1**, **Page 2**. The model does not see the other pages, nor the messages before: for a question about the whole document, choose another Vision model. A page that fails is named, and the next ones are still read. You can send the pages without a word: Nadir then asks "Free OCR.", the instruction for plain text. Nadir knows an OCR model by "OCR" in its name or its architecture.
- **Stop** an answer. What is already written stays in the conversation.
- **New Conversation** starts from nothing.
- Change the model during a conversation: the new one reads what was said before. A Text model does not see the images.
- Ask for the date or the time: Nadir adds them to each message you send, in your time zone. The page does not show it. For your own apps, a [specialized model](specialized-models.md#give-the-date) can give the date.
- **Enter** sends the message, **Shift + Enter** starts a new line.

## Translate

Choose a [Translation model](translation-models.md), the two languages under the text, then **Translate**. **Auto** uses the languages of the options of the model.

- Each text is translated alone: the model does not see the ones before.
- With a model that reads images, **Add Image or PDF** translates the text of an image. With several images or pages, each one is translated under **Page 1**, **Page 2**. Send a text or images, not both.
- The page keeps your two languages for the next visit.

## Create images

Choose an Images model and describe what you want to see. Each message makes one new image: the model does not know the ones before.

- **Options** gives the size and the quality. A small or fast image comes sooner.
- **Save Image** keeps it on your Mac. Otherwise it is gone when you leave the page.
- **Stop** stops waiting. The model still finishes the image it started, then it is free.
- Under the image: the time it took and its size.

If an image takes more than 5 minutes, Nadir gives up: choose a smaller size, or see the timeouts of the [image runbook](gateway-runbooks/image.md).

## Hear a text

Choose a Voice model, write a text and press **Send**: the sound comes with a player.

- **Options** gives the voices of the model, and the speed for Kokoro. A Kokoro voice speaks one language: choose one that speaks the language of your text. The voices of Qwen3-TTS speak every language of the model: the language is chosen in the options of the model, in **Models**.
- With [Qwen3-TTS VoiceDesign](voice-models.md#qwen3-tts-voicedesign), **Options** has a **Description of the voice** in place of the list. The page keeps your last description.
- **Save Sound** keeps it on your Mac as a WAV file.
- A text can have 5,000 characters.

## Read a sound

Choose a Transcription model, then **Choose Sound File** and **Transcribe**. **Copy Text** copies the result.

- A file can weigh 25 MB. WAV and MP3 always work; other kinds, such as M4A or a video, need `ffmpeg` (`brew install ffmpeg`).
- **Options** gives the language spoken in the file. By itself, a model can be wrong on a short sound.

## Hear an answer

When a Voice model is on, a small speaker appears under each answer of a chat. Click it to hear the answer, and click again to stop.

- The voice and the speed are those of the Voice model: change them in its options, in **Models**. A Kokoro voice reads well only the language it speaks.
- Only the text is read: not the blocks of code, the web addresses or the reasoning.
- A long answer is read part by part, so the sound starts soon.

## Try a specialized model

The menu also has the [specialized models](specialized-models.md), under the model that they use. The instructions of the Playground come after theirs.

## Options of the chat

| Option | Meaning |
|---|---|
| Instructions | What the model must know or do in the whole conversation (system prompt) |
| Skills | Instructions kept in Nadir, see below |
| Tools | What the model can use to act: Nadir, or your MCP servers, see below |
| Temperature | From 0 (steady) to 2 (inventive). Empty: the options of the server, then the author of the model |
| Longest answer (tokens) | The reasoning counts too. Empty: 2048, or a quarter of the limit of the model when that is less, or the choice of the specialized model |
| Summarize long conversations | Make room by itself when the conversation comes close to the limit of the model, see below |

They apply to the next message, and are kept on this Mac for your next visits. They only concern the Playground: the options of the model for your apps do not change.

## Long conversations

A model can only read a certain number of tokens. A conversation that reaches this limit cannot go on. Nadir can put a summary in place of the former messages, to make room.

- **Summarize**, at the top of the page, does it when you want.
- At 75% of the limit, Nadir does it by itself before your next question, and says so. To turn it off, open **Options** and turn off **Summarize long conversations**.

The model of the conversation writes the summary, in the language of the conversation. Nothing leaves your Mac, and the [protection rules](protection-rules.md) of this model apply. Your instructions, the skills and the last exchanges stay as they are: 4 exchanges, or fewer when they are long.

!!! warning "A summary loses details"
    A small model can forget a fact, or write it wrong. Read the summary, and correct it with **Edit Summary**: the model then reads your text. Even with a good summary, a very small model does not always find the answer in it.

Good to know:

- The former messages stay on the page, under **Summarized messages**. The model no longer reads them, nor their images.
- **Stop** ends the summary. If you stop it, if it fails or if it is not shorter, the conversation does not change and the page says so. Nadir then does not try again by itself in this conversation: use **Summarize**.
- When you stop a summary that Nadir started by itself, your question is not sent. **Try Again** sends it.
- If the messages are too long to be read at once, the longest ones are cut in their middle, and the page says so.
- The first answer after a summary is slower: the model reads the conversation again.
- The limit is the option **Memory for the conversation** of the model, or its own length, the smaller one. If Nadir does not know it, only the button is there.
- A summary is made between two questions, not during the actions of a tool.
- If you choose a high **Longest answer** with a short limit, the model can refuse a question before 75%: use **Summarize**, or a lower number.

## Skills

A [skill](tools-and-skills.md#skills) teaches a model how to do a task. In **Options**, tick those of your conversation. Above your message, Nadir shows which ones are in use and how much of what the model can read they take. A long skill makes the first answer slower.

An administrator adds and changes them in **Tools and Skills**, in the sidebar.

## Tools

In **Options**, choose what a model can use to act: **Nadir**, the [basic tools](tools-and-skills.md#basic-tools), or the [MCP servers](tools-and-skills.md#tools) that you added in **Tools and Skills**. An added server is there once it has an allowed tool. Nothing is chosen at first. Your choice is kept for the next conversations, and a line above your message says which tools are in use.

With **Nadir**, a model can look at your models and manage them. For example: "Which models are running?" or "Stop the image model and start Whisper". These are the [tools of the MCP server](mcp.md#tools): you do not need to turn it on.

- Nadir asks you before each action that changes something. It shows the action, what it is about and the values.
- Each action and its result stay in the conversation: click one to read it.
- **Stop** ends the exchange. An action that has started still ends.
- For one message, a model can do 10 actions. Then it stops: click **Continue** to give it 10 more, or write another message.
- After 3 failures in a row, a tool is off until your next question, and the model is asked to answer without it. **Continue** does not turn it on again.
- A model cannot stop or restart itself with these tools, nor start one that does not fit in the free memory.
- To let it change the options of the models, turn on **Let it change their options** in **Settings > Advanced**.

Only an administrator can use the tools, and only with a model that was taught to call them: for the others, the page says so. A small model can choose the wrong action: read before you allow.

## Under each answer of a chat

- **First token**: the wait before the first word, reasoning included.
- **Tokens/s**: how fast the model writes. Not shown for an answer of a few words.
- **Reused**: the part of the conversation that the model did not have to read again. Shown when the model reports it.
- **Cost**: when the model has a [price](prices-and-budgets.md).

## Privacy

The conversation stays on the page: it is gone when you leave it. Nadir does not write it in its database. The requests appear in **Activity**, with their times and sizes but not their content.
Answers are shown as text: HTML or a script written by a model never runs, and links are not clickable.
