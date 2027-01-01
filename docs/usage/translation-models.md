# Translation models

A model such as **TranslateGemma** is made for one task: it translates. It does not chat, and it refuses instructions. Nadir recognizes it, and shows it under its own kind, **Translation**.

Any chat model can translate too, with the right instructions: see [a translator into English](specialized-models.md#a-translator-into-english). A translation model needs no instructions, and knows more languages.

## Start one

1. In **Discover**, choose **Translation**. Take a version made for MLX, such as `mlx-community/translategemma-4b-it-4bit`. The larger versions (12B, 27B) translate better, and slower.
2. In its options, choose **Translate from** and **Translate into**. They are used when the app does not say.
3. Try it in the [Playground](playground.md#translate).

The languages are those that the model names itself: about 160 for TranslateGemma. The menus show each language once, with a few variants such as Portuguese (Brazil). An app can send the other codes of the model, such as `fr-BE`. When the model does not know a region, Nadir uses the language alone.

## From your apps

The address is the one of the chats, `POST /v1/chat/completions`. The other three chat APIs work too.

An app that knows nothing about translation sends a plain message. The languages of the options are used:

```bash
curl http://127.0.0.1:11380/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "translategemma-4b-it-4bit",
       "messages": [{"role": "user", "content": "The shop opens at nine."}]}'
```

An app can also give the languages, beside `messages`:

```json
{
  "model": "translategemma-4b-it-4bit",
  "source_lang_code": "en",
  "target_lang_code": "fr",
  "messages": [{"role": "user", "content": "The shop opens at nine."}]
}
```

The format of the author of TranslateGemma, with the codes inside the message, works as well:

```json
{"role": "user", "content": [
  {"type": "text", "source_lang_code": "en", "target_lang_code": "fr", "text": "The shop opens at nine."}
]}
```

The first one that says something wins: the message, the request, the specialized model, then the options of the model. When nobody says a language, or when the model does not know it, the answer is an error 400 that names the field.

## One name for each pair of languages

Many apps cannot send a language. Add a [specialized model](specialized-models.md) for each pair: **Translate from**, **Translate into**, and a name such as `translate-en-fr`. The app only chooses a name. The model is loaded once.

## What is different from a chat

- **Each text is alone.** Nadir only sends the last message: the former ones and the instructions of the app are left out. The model would refuse them.
- **A text or an image, not both.** With an image, the model translates the text that it sees in it. Many versions made for MLX, such as those of `mlx-community`, come without the part that reads images: Nadir sees it, and only offers texts.
- **Short texts are better.** Google made TranslateGemma for about 2,000 tokens, or 1,500 words. Cut a long document into parts, by paragraphs.
- **The same text gives the same translation**, unless the app asks for another `temperature`.
- No tools, no JSON format, no reasoning, no skills and no summaries: Nadir leaves these options out.
- The [protection rules](protection-rules.md) apply as for the other models.
- The speed test works, once the two languages are in the options. The quality and conversation tests ask questions: they make no sense here.
