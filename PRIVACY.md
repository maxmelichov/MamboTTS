# MamboTTS privacy policy

Updated: 10 December 2026

MamboTTS is a desktop text-to-speech app. It turns text into speech on your
own computer. This page explains what it does with your data, for every build:
the Microsoft Store app, and the installers published on GitHub.

## What stays on your computer

Everything you work with:

- The text you type or paste, and the phonemes and diacritics the app shows.
- The audio it creates, and the files you export.
- Your settings.

The text is never sent to us or to anyone else. Speech is generated on your
computer by the MamboTTS speech engine, which runs as part of the app.

## What the app downloads

On first run, and after an app update that needs a newer speech model, the app
downloads the model files from Hugging Face (`huggingface.co`, the
`notmax123/BlueV3-onnx` and `notmax123/RenikudPlus` repositories). These
requests carry no text, account or personal data; Hugging Face sees the
ordinary details of a download request, such as your IP address, under
[its own privacy policy](https://huggingface.co/privacy). After the download the
app works offline.

## The local HTTP API

The app can start a speech server for your own scripts and tools. It listens
only on `127.0.0.1` (your own computer) and cannot be reached from the network.

## Analytics

- **Microsoft Store app:** the app itself sends no analytics, telemetry or
  crash reports. Windows and the Microsoft Store may report installs and
  crashes to the publisher under
  [Microsoft's privacy statement](https://privacy.microsoft.com/privacystatement),
  depending on your Windows diagnostic settings.
- **GitHub builds:** releases built with an analytics key send anonymous
  usage events to Aptabase: that the app started, that a generation
  succeeded, and short error messages when something fails (an error message
  can contain a file path). They carry no text or audio and no account;
  Aptabase adds the operating system, app version and locale.

## What we do not do

No accounts, no advertising, no selling or sharing of data, and no training
on anything you write.

## Removing your data

Uninstalling the Microsoft Store app removes the downloaded models and
settings with it. For the GitHub builds, delete
`%LOCALAPPDATA%\com.maxmelichov.mambotts` (Windows),
`~/Library/Application Support/com.maxmelichov.mambotts` (macOS) or
`~/.local/share/com.maxmelichov.mambotts` (Linux).

## Contact

Questions: open an issue at
<https://github.com/maxmelichov/MamboTTS/issues>.
