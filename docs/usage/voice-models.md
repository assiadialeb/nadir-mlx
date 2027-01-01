# Voice and transcription models

Nadir runs these models with [mlx-audio](https://github.com/Blaizzy/mlx-audio). It reads the kind of a model in its files: you can rename its folder.

## Supported models

| Family | Kind | Tried with | Original page | Licence |
|--------|------|------------|---------------|---------|
| Kokoro | Voice | `mlx-community/Kokoro-82M-bf16` | [hexgrad/Kokoro-82M](https://huggingface.co/hexgrad/Kokoro-82M) | Apache 2.0 |
| Qwen3-TTS, with ready-made voices | Voice | `mlx-community/Qwen3-TTS-12Hz-1.7B-CustomVoice-4bit` | [Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice) | Apache 2.0 |
| Qwen3-TTS, with a described voice | Voice | `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16` | [Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-VoiceDesign) | Apache 2.0 |
| Qwen3-TTS, with the voice of a recording | Voice | `mlx-community/Qwen3-TTS-12Hz-1.7B-Base-4bit` | [Qwen/Qwen3-TTS-12Hz-1.7B-Base](https://huggingface.co/Qwen/Qwen3-TTS-12Hz-1.7B-Base) | Apache 2.0 |
| Orpheus, in English | Voice | `mlx-community/orpheus-3b-0.1-ft-bf16` | [canopylabs/orpheus-3b-0.1-ft](https://huggingface.co/canopylabs/orpheus-3b-0.1-ft) | Apache 2.0 |
| Chatterbox | Voice | `mlx-community/chatterbox-fp16` | [ResembleAI/chatterbox](https://huggingface.co/ResembleAI/chatterbox) | MIT |
| Chatterbox Turbo, in English | Voice | `mlx-community/chatterbox-turbo-fp16` | [ResembleAI/chatterbox-turbo](https://huggingface.co/ResembleAI/chatterbox-turbo) | MIT |
| Whisper | Transcription | `mlx-community/whisper-large-v3-turbo-asr-fp16` | [openai/whisper-large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) | MIT |
| Parakeet | Transcription | `mlx-community/parakeet-tdt-0.6b-v3` | [nvidia/parakeet-tdt-0.6b-v3](https://huggingface.co/nvidia/parakeet-tdt-0.6b-v3) | CC BY 4.0 |
| Qwen3-ASR | Transcription | `mlx-community/Qwen3-ASR-1.7B-8bit` | [Qwen/Qwen3-ASR-1.7B](https://huggingface.co/Qwen/Qwen3-ASR-1.7B) | Apache 2.0 |
| Voxtral Mini Realtime | Transcription | `mlx-community/Voxtral-Mini-4B-Realtime-2602-4bit` | [mistralai/Voxtral-Mini-4B-Realtime-2602](https://huggingface.co/mistralai/Voxtral-Mini-4B-Realtime-2602) | Apache 2.0 |

The licences were read in December 2026, and those of Orpheus and Chatterbox in January 2027. The three newer families, Qwen3-TTS, Qwen3-ASR and Voxtral, were tried in French and in English; their other languages were not.

## Your own voices

You can add voices to Kokoro, Chatterbox and Qwen3-TTS Base. Chatterbox and Qwen3-TTS Base copy the voice of a recording.

!!! warning "Ask the person first"
    Only use the voice of someone who agreed to it. Tell the people who listen that the voice is made by a computer.

1. Make a folder **in the models folder**, for example `my-voices`.
2. Put the files in it. The name of a file is the name of the voice: `Claire.wav` gives `Claire`.
3. In the options of the model, write this in **Advanced (JSON)**, then save:

    ```json
    {"voices_path": "my-voices"}
    ```

4. Start the model again. The voices are in the options of the model, in the Playground, and in `GET /v1/audio/voices`. An app asks for one by its name: `"voice": "Claire"`.

| Model | Files |
|-------|-------|
| Kokoro | A voice file of Kokoro (`.safetensors`). Kokoro does not copy a recording. |
| Chatterbox, Chatterbox Turbo | A recording: WAV, 16 bits, 6 to 30 seconds. |
| Qwen3-TTS Base | The same. With the words of the recording in a text file of the same name (`Claire.txt`), the voice is closer. |

- **Make a good recording**: one person, no music, no noise, in the language of your texts. To make the WAV file from another sound: `afconvert -f WAVE -d LEI16@24000 -c 1 voice.m4a Claire.wav`.
- A file that cannot be a voice is left out. The logs of the model say why.
- After a change in the folder, start the model again.
- `voices_path` is the name of a folder of the models folder, or its whole path. An app cannot send a recording, and cannot choose another folder.
- At the first start with a recording, Nadir downloads the part of Chatterbox that listens, [`mlx-community/S3TokenizerV2`](https://huggingface.co/mlx-community/S3TokenizerV2) (0.5 GB), in the folder of the model.
- The names of OpenAI (`alloy`…) give the voice chosen in the options.

## Kokoro

- **Take the full version** (`bf16`, 0.4 GB). The compressed ones (8, 6 and 4 bits) sound worse, and save almost nothing on a model this small.
- **Pauses**: write `[pause:1.5s]` in the text. It gives this time of silence, 10 seconds at most.
- **Breaths**: Kokoro has no tag for a breath, a laugh or a sigh. See [the voices that do](#laughs-sighs-and-breaths).
- The text is read by phrases of 200 characters at most, cut at the ends of the sentences. A longer sentence stays whole. A new line makes a longer silence than a period.
- The signs of Markdown (`**`, `#`, `` ` ``, lists, links, tables) are not read.
- With `stream: true`, [the sound starts before the end of the text is read](gateway-runbooks/tts.md#5-hear-the-start-before-the-end-is-ready).

## Qwen3-TTS

Its voices are read in the files of the model: Serena, Vivian, Uncle Fu, Ryan, Aiden, Ono Anna, Sohee, Eric and Dylan. Each one speaks every language of the model: Chinese, English, French, German, Italian, Japanese, Korean, Portuguese, Russian and Spanish.

```bash
curl http://127.0.0.1:11380/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model": "<alias>", "input": "Bonjour et bienvenue.", "voice": "aiden", "language": "fr"}' \
  --output speech.wav
```

- **Voice**: Aiden when nothing is chosen.
- **French**: no voice of this model is French, and its authors advise to use each voice in its own language. Aiden (American) and Sohee (Korean) are correct in French. Avoid Vivian, whose accent is strong, Serena, which can go on for a long time after the end of the text, and Ryan, which can leave long silences. The voice `ff_siwis` of Kokoro is French.
- **Language**: choose it in the options of the model, or send `language` (`fr`, `french`…). French when nothing is chosen. With **Found from the text**, some voices read another text than yours.
- `speed` is ignored: this model has no speed.
- An OpenAI voice name (`alloy`, `onyx`…) gives a voice of the model. Any other unknown voice returns **400** with the list of the voices.
- A long text is read part by part, then given as one sound.
- The voice changes a little each time, even with the same text.

The version of Qwen3-TTS that copies a recording (**Base**) has no voice: [add yours](#your-own-voices) before you start it.

## Qwen3-TTS VoiceDesign

This version has no list of voices: you describe the one you want.

```bash
curl http://127.0.0.1:11380/v1/audio/speech \
  -H "Content-Type: application/json" \
  -d '{"model": "<alias>", "input": "Bonjour et bienvenue.", "instructions": "Femme de 40 ans, Française née à Paris, alto, ton calme et posé.", "language": "fr"}' \
  --output speech.wav
```

- **Description**: in `instructions`, as with OpenAI, 1,000 characters at most. When the app sends none, Nadir uses **Description of the voice**, in the options of the model. Without either, the answer is **400**.
- `voice` and `speed` are ignored.
- The language of the texts does not depend on the one of the description.
- **Write the age, the origin and the pitch**: “Male, 25 years old, native French speaker from Paris, baritone voice, warm, natural pace”. The pitch matters most (bass, baritone, tenor, alto, soprano). In our tests, “a young man, clear, cheerful and energetic voice” often gave the voice of a woman, and “very deep bass” was always followed.
- **Take the version that is not compressed**, `mlx-community/Qwen3-TTS-12Hz-1.7B-VoiceDesign-bf16` (4.5 GB). In French, the listener heard a light English accent with the 4-bit version, and preferred this one, even if its rhythm is not quite natural. Listen to it with your texts before you use it.
- **The voice changes a little at each request**, even with the same description and the same text. A fixed seed, or less chance in the choice of the sounds, did not keep it in our tests. For the same voice every time, use a ready-made one: CustomVoice or Kokoro.
- A long text is cut in parts of 1,200 characters at most, more than a minute of sound. The voice stays the same inside a part, and can change a little from one to the next.
- The description is not written in the logs, and does not go to your [monitoring tools](monitoring-tools.md).

## Laughs, sighs and breaths

Two families read tags in the text. Both speak **English only**.

| Model | Tags | Example |
|-------|------|---------|
| Orpheus | `<laugh>`, `<chuckle>`, `<sigh>`, `<cough>`, `<sniffle>`, `<groan>`, `<yawn>`, `<gasp>` | `Well <sigh> it was a long day.` |
| Chatterbox Turbo | `[laugh]`, `[chuckle]`, `[sigh]`, `[gasp]`, `[cough]`, `[sniff]`, `[groan]`, `[clear throat]`, `[shush]`, `[whispering]` | `Well [sigh] it was a long day.` |

We tried the laugh and the sigh. A tag is a request: the voice does not always follow it.

## Orpheus

- **Voices**: `tara` when nothing is chosen, `leah`, `jess`, `leo`, `dan`, `mia`, `zac`, `zoe`.
- `speed` and `language` are ignored.
- At its first start, Nadir downloads the part that makes the sound, [`mlx-community/snac_24khz`](https://huggingface.co/mlx-community/snac_24khz) (79 MB, MIT), in the folder of the model.
- Its files say that it is a Llama model: Nadir knows it by the size of its vocabulary.

## Chatterbox

- It has **one voice**, in the file `conds.safetensors`. You can [add others](#your-own-voices): its own is then `default`. A version without this file needs a recording to start: **Discover** says it. Turbo does not start without this file.
- **Language**: `language`, or the options of the model, among 23. Turbo speaks English only.
- `speed` is ignored, and `voice` too when you added none.
- Its authors say that the accent follows the voice: in another language than English, expect an accent.

## Qwen3-ASR

It takes the language, the prompt (words to recognize, such as names) and the length of the parts, as Whisper does. Subtitles (`srt`, `vtt`) have one line for each part of the sound, not for each sentence: Whisper is better for them.

## Voxtral Mini Realtime

It finds the language by itself, and gives only the text: `srt` and `vtt` return **400**.

## Models that Nadir refuses

Models whose files ask to run their own code. **Models** gives the reason.

## Other families

mlx-audio knows more families. Nadir can start them, but they were **not tried**:

- They get only the text, or only the sound: no voice, no speed, no language.
- Nadir downloads nothing for them. If a file is missing, the model does not start, and its logs say why.
- Read the licence of the model on its page before you use it.
