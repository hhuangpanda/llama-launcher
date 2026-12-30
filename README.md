# llama-launcher <img src="https://raw.githubusercontent.com/hhuangpanda/llama-launcher/main/docs/images/logo.png" alt="" width="40" align="right">

Windows tray app that runs local models through llama.cpp, basalt, or rustingstrata, one at a time,
with per-profile launch settings and your own engine builds.

## Install

Download `llama-launcher-<version>-win64.zip` from [Releases](https://github.com/hhuangpanda/llama-launcher/releases),
extract it to a folder that will stay put (e.g. `%LOCALAPPDATA%\Programs\llama-launcher`)
and run `llama-launcher.exe` (or `llama-launcher-cli.exe` from a terminal).
To update, quit the app and replace the folder; settings are kept elsewhere.
The exe isn't code-signed, so Windows SmartScreen asks once: More info > Run anyway.

Or with pip: `pip install llama-launcher`, then run `llama-launcher` or `llama-launcher-cli`.

## Requirements

- Windows 10 or later; Python 3.13 only for pip or running from source.
- At least one engine build (the app does not ship one): llama.cpp `llama-server.exe` (with `.gguf` models),
  `basalt.exe` (`.basalt` model packs), or `rustingstrata` (`.gguf` models).

## Run

```powershell
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -e .[dev]
.venv\Scripts\pythonw.exe -m llama_launcher

# packaged build: dist\llama-launcher\llama-launcher.exe
.venv\Scripts\python.exe -m pip install -e .[build]
.venv\Scripts\python.exe tools\build.py
```

Settings, profiles and logs live in `%LOCALAPPDATA%\llama-launcher\`
(override with `LLAMA_LAUNCHER_HOME`).

## Screenshots

<p>
  <a href="https://raw.githubusercontent.com/hhuangpanda/llama-launcher/main/docs/images/tray-menu.png?v=0.4.0"><img src="https://raw.githubusercontent.com/hhuangpanda/llama-launcher/main/docs/images/tray-menu.png?v=0.4.0" alt="Tray menu with a running model and its profiles" width="49%"></a>
  <a href="https://raw.githubusercontent.com/hhuangpanda/llama-launcher/main/docs/images/settings-profiles.png?v=0.4.0"><img src="https://raw.githubusercontent.com/hhuangpanda/llama-launcher/main/docs/images/settings-profiles.png?v=0.4.0" alt="Settings: editing a profile, with the resulting command line" width="49%"></a>
</p>

## Concepts

- **Engine**: one of `llamacpp`, `basalt`, or `rustingstrata`. Each profile chooses its engine;
  a profile's engine decides its options, flags, and model file type.
- **Runtime**: a folder with an engine executable (`llama-server.exe`, `basalt.exe`, or `rustingstrata`).
  Runtimes belong to an engine, and each engine has its own default runtime.
- **Global settings**: engine-scoped. `[global.llamacpp]`, `[global.basalt]`, and `[global.rustingstrata]`
  each hold that engine's `idle_mode`, `idle_seconds`, `args`, and (for llama.cpp) cache options.
  There are no shared global flags; a profile inherits only from its own engine's global block.
- **Model folders**: scanned recursively.
  GGUF headers decide what each file is:
  models,
  mmproj files (paired when `clip.vision.projection_dim` equals the model's `embedding_length`)
  draft heads (`<arch>-assistant`, or a generic `dflash` draft with the model's tokenizer and embedding size)
  and LoRA adapters (same arch).
  The mmproj is shared by all of a model's profiles; the draft and LoRA are set per profile.
  An mmproj or draft is attached automatically only when exactly one fits in the model's own folder;
  a LoRA changes output, so it is only offered.
- **Speculative decoding**: a profile's Draft and N-gram choices make up `--spec-type`,
  limited to the type the profile's draft file needs (`draft-mtp`, `draft-dflash` or `draft-simple`).
  Auto passes no `--spec-type` so llama-server picks it from the draft (DFlash drafts only;
  MTP heads need `draft-mtp` set or llama-server crashes).
- **Profile**: one way to launch a model, including its engine and engine-specific options
  (`[models.profiles.llamacpp]`, `.basalt`, or `.rustingstrata`; hidden blocks of other engines are kept).
  A model can have several profiles, even across engines (a `.gguf` can run on llama.cpp and rustingstrata).
  Every scanned model has an implicit `default_profile` until you save one.
- **Flags** are layered, later wins per flag
  (aliases like `-c`/`--ctx-size` and `--x`/`--no-x` count as one flag):
  the engine's global options and args, profile `unset`, profile options, profile args,
  then the context picked in the tray.
  Listen address, port, API key, model, and alias are managed by the app.
  For llama.cpp, flags the selected build doesn't know are rejected before launch.
- **Idle**, per engine: llama.cpp `sleep` passes `--sleep-idle-seconds` (VRAM freed, next request reloads),
  `stop` ends the process once llama-server reports it is asleep, and `off` keeps the model loaded;
  basalt `unload` passes `--idle-unload`, rustingstrata `unload` passes `--auto-unload`.
  On b10519 and later llama.cpp also gets `--metrics`,
  so the tray can show "Running (idle)" when no request is in progress.
  Per-server dedicated VRAM is shown in the tray and CLI; for basalt and rustingstrata,
  sleep/reload state is detected from VRAM dropping and rising back.

## CLI

`llama-launcher-cli` (also `llama-launcher-cli.exe` in the Windows zip) controls and inspects the running tray app
from the terminal:

```powershell
llama-launcher-cli profiles             # list available model/profile targets
llama-launcher-cli status               # current state, context, VRAM, URL, PID
llama-launcher-cli start <target>       # start a profile (no-op if already running; auto-launches tray)
llama-launcher-cli restart [target]     # restart the running or specified profile
llama-launcher-cli stop [target]        # stop the running server
llama-launcher-cli logs [-f] [--app]    # tail or stream server.log (or app.log)
llama-launcher-cli open                 # start the tray app, or open Settings if already running
llama-launcher-cli quit                 # quit the tray app and stop any running model
```

Run `llama-launcher-cli --help` or `llama-launcher-cli <command> --help` for flags.

## Files

`settings.toml` and `profiles.toml` are meant to be hand-editable;
the app reloads them on change and keeps the last good version if an edit doesn't parse
or puts a bad value in `settings.toml`.
Problems are shown in a tray notification and `app.log`; the rest of the config still loads:
an unknown key or a broken entry (no `file`, a duplicate) is skipped,
and a model or profile with a bad value is listed but can't launch until it's fixed.
Saving leaves all of these in the file as they are.
Logs: `logs\server.log` (current or last server run, with the full command line)
and `server.prev.log`, `app.log` and `app.prev.log`.
Settings > General > View server log shows `server.log` live while the window is open.

Config files use `schema = 2`. Older schema-1 files are migrated once before the first load
(originals kept as `*.v1.bak`). To preview or run the migration by hand:

```powershell
.venv\Scripts\python.exe -m llama_launcher.migrate            # dry run
.venv\Scripts\python.exe -m llama_launcher.migrate --write    # apply
```

## Importing existing launch commands

Profiles can be created from llama-server command lines you already use (`.bat` files, scripts):

```powershell
.venv\Scripts\python.exe -m llama_launcher.cmdimport commands.json            # dry run: shows what would change
.venv\Scripts\python.exe -m llama_launcher.cmdimport commands.json --write    # apply
```

`commands.json` is a list of `{"name": "...", "command": [...]}`,
where `command` is the full llama-server command line (exe first), as a list or one string;
`-` reads it from stdin.

- The exe's folder becomes a runtime;
  `-m`, `--mmproj`, `-md`, `--lora`, `--alias`, `-c`, `-ctk`, `-ctv` become model/profile fields;
  everything else goes to the profile's args.
- When global args are empty, flags every command shares become the global args.
- Runtimes and model folders are matched by path.
  A profile that exists with other settings is reported as a conflict and skipped unless `--replace` is given;
  re-running adds nothing.
- Each result says whether the profile rebuilds exactly the flags of the original command.

## Tests

```powershell
.venv\Scripts\python.exe -m pytest              # unit, integration (fake server), UI
```

`pytest -m real` loads real models;
set `LLAMA_LAUNCHER_TEST_MODELS` (a model folder)
and `LLAMA_LAUNCHER_TEST_RUNTIMES` (llama-server folders, `;`-separated) first,
in the environment or in a git-ignored `.env` (copy `.env.example`).
Test IDs are listed in [docs/test-cases.md](https://github.com/hhuangpanda/llama-launcher/blob/main/docs/test-cases.md).

## License

MIT, see [LICENSE](https://github.com/hhuangpanda/llama-launcher/blob/main/LICENSE).
