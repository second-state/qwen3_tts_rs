# Reference voices

A reference voice is a speaker given by recordings: a recording and its transcript. The model continues the recording with the text of a request, so the result has that speaker's voice, accent and language habits. `api_server --voices voices` and `tts --voices voices` serve the voices of this folder by name, and `deploy/create.sh` copies them into a deployment.

| Voice | | Speaks | Recordings |
|-------|---|--------|------------|
| `vivian` | female | English and Mandarin | one in each language, made with the preset `vivian` of the 1.7B CustomVoice model |
| `serena` | female | English and Mandarin | one in each language, made with the preset `serena` |
| `ryan` | male | English and Mandarin | one in each language, made with the preset `ryan` |
| `aiden` | male | English and Mandarin | one in each language, made with the preset `aiden` |
| `yating` | female | Mandarin with a Taiwanese accent | two sentences, 15.2 s |
| `chiahao` | male | Mandarin with a Taiwanese accent | two sentences, 11.6 s |
| `kaman` | female | Cantonese | two sentences of colloquial Cantonese, 6.6 s |
| `chunkit` | male | Cantonese | two sentences of colloquial Cantonese, 8.6 s |

`default` names the voice (`serena`) that answers to OpenAI's voice names when the folder has none of the voices they stand for.

## The files

| File | Content |
|------|---------|
| `<name>.wav`, `<name>.txt` | A recording (any sample rate, mono) and exactly what it says |
| `<name>.<language>.wav`, `<name>.<language>.txt` | A recording in one language, such as `vivian.en.wav` and `vivian.zh.wav`. It is used for text in that language |
| `<name>.lang` | The language of requests that name none: `zh-TW` for the two Taiwanese voices, `yue` for the two Cantonese ones |
| `default` | The name of the voice for OpenAI's voice names |

**Why a recording per language.** A voice carries its recording's accent into the other language. The four regular voices therefore have an English and a Chinese recording, and the server continues the one in the language of the text. A request need not name the language: text with Chinese characters is Chinese, other text is English. Text in a third language uses the first recording of the voice.

The two Taiwanese voices have one recording and the language `zh-TW`, which also reads Chinese with Taiwan's readings (星期 as xīngqí, 垃圾 as lèsè). They read English with a Taiwanese accent. See "Reference voices and Taiwanese Mandarin" in the main README.

The two Cantonese voices have one recording and the language `yue`. A Base model speaks Cantonese only as the continuation of a Cantonese recording, so these two voices are how it is asked for; the other six read Cantonese text in Mandarin. Write the text as Cantonese is written (佢哋, 喺, 嘅, 咗), or in formal Chinese, which is read with Cantonese readings. See "Cantonese" in the main README.

```bash
curl http://localhost:8080/v1/audio/speech -H "Content-Type: application/json" \
  -d '{"input": "你食咗飯未呀？不如我哋一齊去飲茶啦。", "voice": "kaman"}' -o cantonese.wav
```

A model with built-in voices keeps them: on a CustomVoice model, `vivian`, `serena`, `ryan` and `aiden` are the model's own presets, and only `yating`, `chiahao`, `kaman` and `chunkit` come from this folder.

## Where the recordings come from

**`vivian`, `serena`, `ryan`, `aiden`.** Synthetic speech of `Qwen3-TTS-12Hz-1.7B-CustomVoice` (Apache-2.0), spoken by its preset of the same name, in BF16. They let a Base model, which has no built-in voices, answer to the same voice names. Nothing but the model made them, so they are under this repository's license.

Each preset spoke four two-sentence texts per language three times. Takes that a speech recognizer did not transcribe exactly were dropped, and the best remaining take of each text was tried as the voice's recording on 12 test sentences with the 1.7B Base model. The recording kept is the one whose results were closest to the preset's own speech (a speaker-verification model's similarity to the preset reading the same sentences). The choice matters: for `serena` in English the four candidates scored 0.86, 0.90, 0.92 and 0.99.

Changes made to them: the silence at both ends was cut and the level was set so the peak is at 0.89 of full scale.

**`yating`, `chiahao`.** Synthetic speech in Taiwanese Mandarin, the recordings made for the [gpt_sovits_rs](https://github.com/second-state/gpt_sovits_rs) project.

Changes made to them: each sentence was resampled to 24 kHz, the silence at both ends was cut, the level was set so the peak is at 0.89 of full scale, and the two sentences were joined with a pause of 0.3 s. Six sentences per voice were available, and every candidate (one sentence, or two or three joined) was scored the same way, with an accent classifier in place of the similarity to a preset. Two sentences did better than one and than three. One sentence was left out of every candidate: with it, the model added an interjection ("哦") at the start of one clip in six.

**`kaman`, `chunkit`.** Synthetic speech. The 1.7B Base model (Apache-2.0) spoke the two sentences of each transcript as a continuation of one clip of a Cantonese speaker from [FLEURS](https://huggingface.co/datasets/google/fleurs) (Conneau et al., Google, CC BY 4.0), configuration `yue_hant_hk`, taken from the [Jev-Tiny-FLEURS-Mandarin-Cantonese](https://huggingface.co/datasets/FunAudioLLM/Jev-Tiny-FLEURS-Mandarin-Cantonese) selection (CC BY 4.0): clip `12388428782821536422` for `kaman` and `12504821395582307931` for `chunkit`. The voices therefore resemble those two volunteers. The FLEURS clips themselves are not included. Keep this attribution with the two recordings when you pass them on.

Why not the FLEURS clips directly: they have room noise, and with a noisy recording the model ran on past the end of the text in part of the clips. The model's own continuation of such a clip is clean. Of four takes of four texts per speaker, the takes that a Cantonese speech recognizer transcribed exactly were kept, each was tried as a voice on 30 test sentences, and the best became the voice. The silence at both ends was cut and the level set so the peak is at 0.89 of full scale.

The names of the Taiwanese and Cantonese voices are invented. Do not use any of the voices to pass as a real person.

## How well they work

Through the API server with the 1.7B Base model, requests without a `language`, 12 English and 12 Chinese sentences per regular voice and 32 Chinese sentences per Taiwanese voice, in BF16. Errors are a speech recognizer's word error rate (English) and character error rate (Chinese) against the text. Similarity is a speaker-verification model's score against the CustomVoice preset reading the same sentences; two readings by the preset itself score 0.96 to 0.99.

| Voice | English: errors, similarity to the preset | Chinese: errors, similarity to the preset |
|-------|-------------------------------------------|-------------------------------------------|
| `vivian` | 2.4%, 0.96 | 0.0%, 0.98 |
| `serena` | 2.4%, 0.97 | 0.6%, 0.97 |
| `ryan` | 2.4%, 0.97 | 0.0%, 0.95 |
| `aiden` | 3.3%, 0.98 | 0.0%, 0.97 |
| the presets themselves, 1.7B CustomVoice | 2.7% | 1.1% |

| Voice | Everyday text (20 sentences): accent, errors, similarity to the recording | Words Taiwan reads its own way (12 sentences) |
|-------|------------------------------|------------------------------|
| `yating` | 0.94, 1.0%, 0.91 | 0.91, 2.0%, 0.89 |
| `chiahao` | 0.96, 0.6%, 0.91 | 0.97, 2.5%, 0.91 |

The accent score is a classifier's probability that a clip is Taiwanese and not Mainland Mandarin: a real Taiwanese speaker scores 0.98, a Mainland speaker 0.07, and the four regular voices 0.06 to 0.23. None of the 800 clips of this check (two models, two precisions) ran on past its text. 8-bit weights (`int8`) and the 0.6B Base model give the same figures within the run-to-run variation; the main README has them.

The Cantonese voices, 20 colloquial and 10 formal sentences each, requests without a `language`. A language identifier judged every clip, and the errors are the character error rate of its Cantonese transcript against the text; real Cantonese speech scores 1.0% (studio) and 6.0% (volunteers reading news text) with the same recognizer.

| Model | Clips heard as Cantonese | Errors: colloquial text, formal text |
|-------|--------------------------|--------------------------------------|
| 1.7B Base `bf16` | 60 of 60 | 3.7%, 0.4% |
| 1.7B Base `int8` | 60 of 60 | 3.7%, 0.2% |
| 0.6B Base `int8` | 60 of 60 | 6.1%, 3.1% |
| 1.7B CustomVoice `int8` | 60 of 60 | 3.6%, 1.3% |

These are machine scores on a few sentences, so listen before you rely on a voice.

## Adding a voice

Put `<name>.wav` (5 to 15 seconds, one speaker, no music or noise) and `<name>.txt` in this folder or in any folder you pass with `--voices`, and restart the server. The recording can have any sample rate; convert other formats with `ffmpeg -i input.m4a -ac 1 -ar 24000 -sample_fmt s16 <name>.wav`.

- About ten seconds of speech in two or three sentences works best. A longer recording copies the speaker no better and makes every request slower.
- Use a clean recording. Recordings with room noise or a poor microphone made the model run on past the end of the text in tests.
- The transcript must match the recording word for word. Write it the way the text of requests will be written.
- For a voice that speaks two languages without an accent, add a recording in each: `<name>.en.wav` and `<name>.zh.wav`, each with its `.txt`. The languages are `zh`, `en`, `ja`, `ko`, `de`, `fr`, `es`, `it`, `pt`, `ru` and `yue`.
- Add `<name>.lang` to fix the language of requests that name none: `zh-TW` for a Taiwanese speaker, `yue` for a Cantonese one.
- A model's own preset of the same name wins, so give the voice another name to use it on a CustomVoice model. A voice named like an OpenAI voice (`alloy`, `echo`, ...) answers to that name.
- Use a recording you have the right to use: your own voice, or one whose license allows it.
