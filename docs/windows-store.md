# Shipping MamboTTS on the Microsoft Store (MSIX)

Windows Smart App Control (SAC) blocks unsigned executables outright. The
first one it hits is `mambotts-server.exe`, the speech engine the app starts
(error 4551: "Smart App Control blocked an app that may be unsafe"). Defender
exclusions do not affect SAC. The fix is a signature Windows trusts. An
individual developer in Israel cannot get Azure Trusted Signing, so MamboTTS
ships through the Microsoft Store. The Store signs the whole package with
Microsoft's certificate, and that signature covers every file in it,
including the sidecar.

The Store build is an MSIX package. It is built on a Windows PC with
[`scripts/windows/build-msix.ps1`](../scripts/windows/build-msix.ps1). The
NSIS installer, the MSI and the other platforms do not change.

| File | What it is |
|---|---|
| `mambotts-desktop/src-tauri/msix/AppxManifest.xml.in` | Manifest template. The script fills in the identity and version. |
| `mambotts-desktop/src-tauri/msix/store-identity.json` | Package identity. It holds local-test values until you paste in the Partner Center values. |
| `mambotts-desktop/src-tauri/msix/Assets/` | Logos at every scale and target size, rendered by `scripts/render-icons.py` |
| `scripts/windows/build-msix.ps1` | Builds, lays out, packs, and optionally self-signs and installs |
| `scripts/windows/validate-manifest.py` | Checks the template against Microsoft's manifest schemas on any OS |
| `PRIVACY.md` | The privacy policy the Store listing links to |

## How it is packaged, and why this way

The script calls `makeappx.exe` and `makepri.exe` from the Windows SDK on a
hand-written manifest. Other options were considered:

- **Tauri** has no MSIX target in 2.x. Its Windows bundles are NSIS and MSI.
- **Microsoft's winapp CLI** (`winapp init` / `winapp pack`) has a Tauri guide.
  However, its `init` step is interactive and generates a manifest and assets
  that we would rewrite anyway: a second executable, the VCLibs dependency, and
  logos drawn per size. It is also one more tool to install with winget.
- **MakeAppx and MakePri** ship with the Windows SDK. The Rust MSVC toolchain
  already needs that SDK, so nothing new is installed. The manifest is a
  reviewed file in the repo, and the build is one script with no prompts.

## 1. Partner Center (one time, about 20 minutes)

1. Open <https://storedeveloper.microsoft.com> and select **Get started for
   free**, then **Individual developer**. Start here: other entry points
   still show the old paid flow.
2. Sign in with a **personal** Microsoft account. Work and school accounts
   cannot open individual accounts.
3. Verify your identity on your phone with a government ID and a selfie. Then
   check the auto-filled profile and select **Go to Partner Center dashboard**.
   Use the same account in the account picker.
4. In **Apps and games**, select **New product > MSIX or PWA app**. Reserve the
   name **MamboTTS**. If it is taken, try in this order: `MamboTTS - Hebrew Text
   to Speech`, `MamboTTS Studio`, `Mambo TTS`. Whatever you reserve becomes the
   display name, and it must match the manifest exactly (step 2 below).
5. Open the new product and go to **Product management > Product identity**.
   Copy these three values:

   | Partner Center label | Goes into `store-identity.json` as | Looks like |
   |---|---|---|
   | Package/Identity/Name | `identityName` | `12345MaxMelichov.MamboTTS` |
   | Package/Identity/Publisher | `publisher` | `CN=1A2B3C4D-5E6F-...` |
   | Package/Properties/PublisherDisplayName | `publisherDisplayName` | `Max Melichov` |

   Set `displayName` to the name you reserved.

## 2. The Windows build machine

Set it up as in [BUILDING.md](BUILDING.md#windows-on-x86_64): Rust (MSVC),
the Visual Studio Build Tools with the **Windows 11 SDK**, Node 22 with pnpm,
and uv. The script finds `makeappx.exe`, `makepri.exe` and `signtool.exe` under
`C:\Program Files (x86)\Windows Kits\10\bin\<version>\x64` on its own.

Edit `mambotts-desktop/src-tauri/msix/store-identity.json` with the values
from step 1.5. The values are not secret: anyone who installs the app can
read them from its manifest. Commit them so every later build uses the same
identity.

## 3. Sideload test before submitting

From the repo root, in an **elevated** PowerShell (needed once to trust the
test certificate):

```powershell
Set-ExecutionPolicy -Scope Process Bypass
.\scripts\windows\build-msix.ps1 -SelfSign -Install
```

The script builds everything with the `store` feature and packs
`dist\msix\MamboTTS_<version>.0_x64.msix`. It then creates a self-signed
certificate whose subject is your `publisher`, trusts that certificate in
`LocalMachine\TrustedPeople`, and signs the package. Next it installs the
VCLibs framework if the machine lacks it, and installs the app. Start
MamboTTS from the Start menu.

The default `store-identity.json` (`CN=MamboTTS Local Test`) is enough for
this test. You do not need Partner Center yet.

Smart App Control trusts the Store's signature, not this test certificate.
On a PC with SAC **on**, a sideloaded test build can still be blocked. Test
the package itself on a PC where SAC is off or in evaluation mode. Test the
SAC fix through the Store: publish to a private audience first (step 4).

Check these:

- [ ] First run downloads the model (roughly 1 to 2 GB) and shows progress.
- [ ] Generate Hebrew and English speech. Play, export to MP3 or WAV, and
      reveal the export in Explorer.
- [ ] **Settings > Open folder** opens
      `%LOCALAPPDATA%\Packages\<family name>\LocalState\models`, and the folder
      has the model files.
- [ ] **Agents** tab: Start API. Run `curl http://127.0.0.1:<port>/health` from
      a normal terminal, and open Swagger in the browser.
- [ ] Close the app. `mambotts-server.exe` disappears from Task Manager.
- [ ] Uninstall it from Settings > Apps. The `Packages\<family name>` folder
      goes with it.

To repack after a code change, pass a higher fourth version part, for example
`-Version 1.5.0.1`. The install then upgrades in place and keeps the
downloaded models. Repacking the same version means uninstalling first, and
the script warns before it does that. `-SkipBuild` repacks without
recompiling.

## 4. Build for the Store and submit

```powershell
.\scripts\windows\build-msix.ps1
```

Without `-SelfSign` the package is unsigned, which is what Partner Center
expects. The script refuses to run while `store-identity.json` still holds the
local-test identity. The version comes from `tauri.conf.json`, with `.0`
appended (the Store requires a fourth part of 0). Every submission needs a
higher version than the last.

In Partner Center, open the product and select **Start your submission**:

- **Pricing and availability:** Free. All markets. For the first round,
  select **Private audience** under Visibility and add your own and the tester's
  Microsoft account emails. Testers install from a direct link, and the SAC
  machine gets a Store-signed build to try. Switch to Public afterwards; that
  takes a new submission, without a new package.
- **Properties:** Category **Utilities & tools** (or Productivity).
  Privacy policy URL:
  `https://github.com/maxmelichov/MamboTTS/blob/main/PRIVACY.md`.
  Website: `https://bluetts.com/mambotts`. Support contact:
  `https://github.com/maxmelichov/MamboTTS/issues`. Under system requirements,
  set minimum memory to 8 GB (4 GB works, using the smaller Hebrew model).
  Answer "no" to the questions about local file and data collection.
- **Age ratings:** fill in the IARC questionnaire. MamboTTS has no violence,
  sexual content, gambling or purchases. It has no user-to-user interaction
  or sharing, no location access, and no unrestricted web browsing (its
  window shows only its own UI). Answer no throughout. The expected result is
  3+ / Everyone / PEGI 3.
- **Packages:** upload `dist\msix\MamboTTS_<version>_x64.msix`. Partner Center
  checks the identity against the reservation here, and reports a mismatch as
  an error before you can continue.
- **Store listings:** the manifest declares English (en-us) and Hebrew
  (he-il), so Partner Center asks for both. Paste the texts below. Add at
  least one screenshot (1366x768 or larger, PNG). `docs/images/` has studio
  shots, but take fresh ones from the Windows build. The Store uses the
  package logos, so no store logo upload is needed.
- **Submission options > Restricted capabilities:** the `runFullTrust`
  justification below.
- **Notes for certification:** the text below.

### `runFullTrust` justification

> MamboTTS is a Win32 desktop application (Rust, Tauri, WebView2) packaged
> with MSIX, not a UWP app. runFullTrust is required to run it as a desktop
> app. It starts its own bundled speech engine, mambotts-server.exe, as a
> child process that communicates over 127.0.0.1 only. The app does not
> install drivers or services, does not elevate, and writes only to its own
> package data folder and to files the user chooses to save.

### Notes for certification

> On first launch MamboTTS downloads its speech model (roughly 1 to 2 GB) from
> huggingface.co. This needs an internet connection once, and the app shows
> download progress. After that, all speech is generated on the device,
> offline. To test, type text in the editor (Hebrew or English), select
> Generate, and play the result. The Agents tab can start an optional HTTP API
> for local scripts. It listens on 127.0.0.1 only. No account or sign-in is
> needed.

### Store listing: English

**Product name:** MamboTTS

**Short description:**
Natural Hebrew and English text to speech that runs entirely on your PC. Free,
private and offline.

**Description:**

> MamboTTS turns text into natural-sounding speech on your own computer. Type
> or paste Hebrew or English, choose a voice and get audio in seconds, with no
> account, no cloud service and no per-character fees.
>
> Everything runs on your PC. Your text never leaves it, so you can voice
> private documents, scripts and notes. After a one-time model download the
> app works fully offline.
>
> Built for Hebrew first: automatic diacritics (nikud) and pronunciation you can
> inspect and correct, with English, Spanish, German, Italian and Russian also
> supported.
>
> Features:
> • Fifteen voices, from Noa and Lily to Daniel and Adam
> • Long texts start playing within seconds
> • Adjustable speed and quality
> • Export to MP3 or WAV
> • Edit diacritics and phonemes to fix any word's pronunciation
> • A local HTTP API with Swagger docs, for scripts, automation and AI agents
>
> MamboTTS is open source (MIT) and powered by the BlueTTS speech model.

**What's new in this version:** First release on the Microsoft Store.

**Keywords (up to 7):** text to speech, Hebrew, TTS, voice, offline, speech
synthesis, נקדן

### Store listing: Hebrew (עברית)

**שם המוצר:** MamboTTS

**תיאור קצר:**
הקראת טקסט בעברית ובאנגלית בקול טבעי, ישירות על המחשב שלכם. חינמי, פרטי
ועובד בלי אינטרנט.

**תיאור:**

> MamboTTS הופכת טקסט לדיבור טבעי, על המחשב שלכם. מקלידים או מדביקים טקסט
> בעברית או באנגלית, בוחרים קול ומקבלים הקלטה תוך שניות, בלי חשבון, בלי
> שירות ענן ובלי תשלום לפי תו.
>
> הכול רץ על המחשב. הטקסט לא יוצא ממנו, כך שאפשר להקריא גם מסמכים פרטיים,
> תסריטים והערות. אחרי הורדה חד־פעמית של המודל, האפליקציה עובדת בלי אינטרנט.
>
> נבנתה קודם כול לעברית: ניקוד אוטומטי, והגייה שאפשר לראות ולתקן. יש תמיכה גם
> באנגלית, ספרדית, גרמנית, איטלקית ורוסית.
>
> מה יש בה:
> • חמישה־עשר קולות, מנועה ולילי ועד דניאל ואדם
> • טקסט ארוך מתחיל להתנגן תוך שניות
> • שליטה במהירות ובאיכות
> • ייצוא ל־MP3 או ל־WAV
> • עריכת ניקוד ופונמות לתיקון ההגייה של כל מילה
> • ממשק HTTP מקומי עם תיעוד Swagger, לסקריפטים, לאוטומציה ולסוכני AI
>
> MamboTTS היא קוד פתוח (MIT), ומבוססת על מודל הדיבור BlueTTS.

**מה חדש בגרסה:** גרסה ראשונה ב־Microsoft Store.

**מילות מפתח:** הקראת טקסט, טקסט לדיבור, עברית, ניקוד, TTS, קול, אופליין

## 5. Certification gotchas

- **The privacy policy URL has to resolve.** `PRIVACY.md` reaches `main`
  only when this branch merges, so merge before you submit. The bluetts.com
  privacy page covers the WhatsApp and Telegram bots, not this app, so do not
  use it. To host the policy on the site instead, publish `PRIVACY.md` as
  `bluetts.com/mambotts/privacy` and use that URL.
- **runFullTrust** is a restricted capability. A submission without the
  justification goes back. The text above is the standard explanation for a
  Win32 app.
- **Network use.** The reviewer's first launch triggers the model download.
  The certification notes say so, so a slow start is not failed as a hang.
  The description says that a one-time download is needed.
- **No self-update.** Store policy 10.2.x forbids updating outside the Store.
  MamboTTS has no auto-updater (no Tauri updater plugin, no "new version"
  prompt), so nothing has to be disabled. Model files are data, not code.
  They are pinned by SHA-256 in `crates/mambotts-registry` and allowed.
- **WebView2.** An MSIX cannot run the WebView2 bootstrapper that the NSIS
  installer embeds. Windows 11 ships WebView2, and Windows 10 2004 or newer
  (the manifest's minimum) gets it through Windows Update.
- **Version numbers** only go up, and the Store needs the fourth part to be 0.

## 6. Updates

Bump the version in `tauri.conf.json` as for any release, run
`build-msix.ps1`, and create a new submission with the new package. Store
updates keep the app's `LocalState`, so users keep their models. When a
release moves to a new model revision, the app downloads it into the same
folder and removes the old one, as it does in the NSIS build.

## How the Store build differs at run time

The Store build is the same code, built with the `store` Cargo feature
(`tauri build --features store`). Without that feature the code below is not
compiled in. Even with the feature, it does nothing unless the process
actually runs with package identity.

- **Install directory is read-only.** The package lives under
  `C:\Program Files\WindowsApps\...`, and nothing may write there. MamboTTS
  never writes beside its executable. Models, settings, the WebView2 profile,
  the GPU verdict cache and synthesized audio all live under AppData or
  `%TEMP%`.
- **AppData virtualization.** A packaged desktop app's new files under
  `%LOCALAPPDATA%` are redirected to a private per-package folder. Only
  processes inside the package see them at their usual path. The app and its
  sidecar are both inside the package (the sidecar inherits package
  identity), so they agree on where everything is. Explorer is outside the
  package, so Settings' **Open folder** would have opened an empty folder.
  The `store` build therefore keeps the models in the package's own
  `LocalState` folder, which is not redirected:
  `%LOCALAPPDATA%\Packages\<family name>\LocalState\models`
  (`mambotts-desktop/src-tauri/src/packaged.rs`). Everything the app
  downloads or makes goes through the same root (`model::data_root`): the
  bundle, the optional int8 graph, voice cloning's `reference_encoder.onnx`
  (in the bundle folder) and the cloned voices (`LocalState\voices`), so the
  Store keeps all of them across updates. It also adds a runtime
  opener grant for that exact folder, because `capabilities/default.json`
  only allows `$APPLOCALDATA/models`. Settings (`settings.json`) and the
  WebView2 profile stay virtualized. Nothing outside the app reads them, and
  Windows deletes them on uninstall.
- **Models from an NSIS install are not reused.** Someone moving from the
  NSIS build to the Store build downloads the model again. The old copy stays
  in `%LOCALAPPDATA%\com.maxmelichov.mambotts\models` until they uninstall
  the NSIS build. The two builds can be installed side by side.
- **The sidecar.** `mambotts-server.exe` and the ONNX Runtime DLLs sit in the
  package root beside `mambotts.exe`, where the app already looks
  (`runner/binary.rs`, Tauri's resource directory on Windows). A packaged
  process searches its own package before `System32`, so the stale
  `System32\onnxruntime.dll` that BUILDING.md warns about cannot be picked up.
  The job object that kills the sidecar with the app still works: Windows
  allows nested jobs.
- **Loopback.** The sidecar listens on `127.0.0.1` on a random port. Loopback
  isolation applies only to AppContainer apps, and this is a full-trust app,
  so the app, a browser and `curl` all reach it as before.
- **Updater.** There is none to disable (see the certification gotchas).
- **Analytics.** `build-msix.ps1` clears `APTABASE_APP_KEY` and
  `APTABASE_BASE_URL` before it builds, so the Store build contains no
  analytics, as `PRIVACY.md` states. `-EnableAnalytics` keeps them, but then
  update the privacy policy too.
- **MSVC runtime.** The manifest depends on the
  `Microsoft.VCLibs.140.00.UWPDesktop` framework, which the Store installs
  with the app. The NSIS build relies on the runtime already being on the
  machine.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `0x800B0109` on install | The test certificate is not trusted. Rerun elevated, or import `dist\msix\MamboTTS-local-test.cer` into `LocalMachine\TrustedPeople`. |
| `0x80073CFB` on install | The same version with different contents is installed. Pass a higher `-Version` or uninstall first. |
| `0x80073CF3`, dependency missing | The VCLibs framework is missing. `-Install` adds it; otherwise install `https://aka.ms/Microsoft.VCLibs.x64.14.00.Desktop.appx`. |
| Partner Center rejects the package identity | `store-identity.json` does not match **Product identity**, or `displayName` is not the reserved name. |
| App window stays blank | WebView2 is missing (rare on Windows 10 2004+). Install the Evergreen runtime from Microsoft. |
| `makeappx`/`makepri` not found | Add the Windows 11 SDK in the Visual Studio Installer. |
| Manifest schema error | Run `uv run scripts/windows/validate-manifest.py`. It reports the same errors as MakeAppx, on any OS. |
