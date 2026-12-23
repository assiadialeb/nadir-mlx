# Playground

Try a model without another app: open **Playground** in the sidebar, choose a model and write a message.

The menu lists the Text and Vision models that are running, and those that are asleep: they wake up at the first message, which takes longer. To use another model, turn it on in **Models** first.

## What you can do

- **Add Picture**, or paste one, with a Vision model. A conversation can hold 8 pictures. They are made smaller before they are sent.
- **Stop** an answer. What is already written stays in the conversation.
- **New Conversation** starts from nothing.
- Change the model during a conversation: the new one reads what was said before. A Text model does not see the pictures.
- **Enter** sends the message, **Shift + Enter** starts a new line.

## Options

| Option | Meaning |
|---|---|
| Instructions | What the model must know or do in the whole conversation (system prompt) |
| Temperature | From 0 (steady) to 2 (inventive). Empty: the choice of the model |
| Maximum length | Of one answer, in tokens. The reasoning counts too |

They apply to the next message, and only to this page: the options of the model for your apps do not change.

## Under each answer

- **First token**: the wait before the first word, reasoning included.
- **Tokens/s**: how fast the model writes. Not shown for an answer of a few words.
- **Reused**: the part of the conversation that the model did not have to read again. Shown when the model reports it.

## Privacy

The conversation stays on the page: it is gone when you leave it. Nadir does not write it in its database. The requests appear in **Activity**, with their times and sizes but not their content.
Answers are shown as text: HTML or a script written by a model never runs, and links are not clickable.
