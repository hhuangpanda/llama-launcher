# Test cases

IDs used in test names and comments.

`tests/unit` and `tests/ui` run on every change (`pytest`).
`tests/integration` uses `tests/fixtures/fake_server.py`:
a small HTTP server that accepts llama-server style args,
answers `/health`, `/v1/models`, `/slots`, `/props`,
prints the real `--help`/`--version` captured in Phase 0,
and can be told to delay readiness, exit with a code and message, or go idle/sleep.
Runtimes accept a command prefix so tests run `[python, fake_server.py]` in place of the exe.
GGUF fixtures are tiny header-only files written by a test helper.
`tests/real` (marker `real`, opt-in) uses real binaries and models from the env vars
`LLAMA_LAUNCHER_TEST_MODELS` and `LLAMA_LAUNCHER_TEST_RUNTIMES`
(environment or the git-ignored `.env`).

### GGUF + catalog (unit)

| id | case | expect |
|---|---|---|
| G1 | read header of synthetic model/mmproj/draft files | arch, type, embedding_length, projection_dim, nextn layers parsed |
| G2 | truncated / non-GGUF / v2 file | clear error, no crash; file listed as "unreadable" |
| G3 | metadata array and string values of all types | parser skips them correctly to reach later keys |
| C1 | flat folder with several families, mmprojs and a draft | each model gets the mmproj whose projection dim matches, the draft whose arch matches |
| C2 | two mmprojs with the same projection dim | no auto-attach; both offered |
| C3 | model with no matching mmproj | mmproj empty, no warning |
| C4 | draft whose arch doesn't match | not suggested; picked manually -> validation error |
| C5 | split model `-00001-of-00003` + shards | one model entry, shards hidden |
| C6 | nested folders, junction loop, unreadable dir | scan completes, loop not followed |
| C7 | same file under two enrolled folders | listed once |
| C8 | hard links into per-model subfolders | each link listed as its own path, pairs within its folder |
| C9 | LoRA adapter (`general.type = adapter`) | kind `lora`, not a model; offered to models of the same arch, never auto-attached; set per profile, so other profiles of the model don't get it; mismatch -> validation error |
| C10 | generic draft arch (`dflash`) | fits when `tokenizer.ggml.pre` and embedding size match the model; auto-attached like other drafts, with no `--spec-type` (llama-server picks it) |

### Config (unit)

| id | case | expect |
|---|---|---|
| F1 | load, edit one field, save | other content and user comments preserved byte-for-byte |
| F2 | two profiles on one file, ctx set via UI path, then via quick picker "save as default" | exactly one `ctx_size` per profile; no duplicate model entries (regression for bug 1) |
| F3 | invalid TOML on disk, or a bad value in settings.toml | last good config kept, error surfaced |
| F4 | external edit while running | reload fires once (debounced), restart badge if argv changed |
| F5 | profile references missing file | profile marked missing, others unaffected |
| F6 | API key set/cleared in Settings | `api_key` written to settings.toml; empty string = no key |
| F7 | unknown key; model without `file`, model/profile/runtime listed twice, runtime without name/path | reported (tray + app.log) and skipped, the rest loads; a save writes them back unchanged |
| F8 | bad value (wrong type, out of range) in a model or profile | that model/profile loads but can't launch; the rest runs; a save keeps the value until it's set in the app. In settings.toml it rejects the file (F3) |

### Args (unit)

| id | case | expect |
|---|---|---|
| A1 | global `--ctx-size 102400`, profile ctx 76800 | single `--ctx-size 76800` |
| A2 | global `-c 4096`, profile `--ctx-size 8192` | alias resolved, one flag, 8192 |
| A3 | global `--kv-unified`, profile `--no-kv-unified` | only `--no-kv-unified` |
| A4 | profile `unset = ["--spec-type"]` with global `--spec-type draft-mtp --spec-draft-n-max 2` | `--spec-type` gone; `--spec-draft-n-max` kept unless also unset |
| A5 | repeatable `-ot` in global and profile | both present, global first |
| A6 | `--port` / `--host` / `--api-key` / `-m` in raw args | config error naming the flag |
| A7 | quoted value with spaces and JSON (`--chat-template-kwargs '{"preserve_thinking":true}'`) | passed as one argv item, unchanged |
| A8 | unbalanced quote | config error with position |
| A9 | flag unknown to the selected runtime | validation error naming flag and runtime |
| A10 | same profile on two runtimes with different help | canonicalization uses each runtime's table |
| A11 | idle sleep 3600 | `--sleep-idle-seconds 3600`; idle stop/off -> flag absent |
| A12 | one-shot ctx 32k | applies to that start only; config file unchanged |
| A13 | model mmproj, profile draft fields | `--mmproj`/`-md` rendered once; raw `--mmproj` in args wins and warns |
| A17 | `draft` on a model in an older profiles.toml | copied to each of its profiles without one; the next save writes it per profile |
| A14 | profile imported from a command line | rebuilds the same flags as the command (minus host/port/order) |
| A16 | profile `spec_type` | `auto` passes no `--spec-type` (dropping a global one); a value replaces global args, profile args win with a warning; draft types that don't fit the draft, or two DFlash types, are blocked; a dflash draft with only n-gram types warns it's unused |
| A15 | runtime build before / from b10519 | `--metrics` added only from b10519, where `/metrics` neither wakes nor resets the idle timer |

### Runtimes (unit + real)

| id | case | expect |
|---|---|---|
| R1 | folder without `llama-server.exe` | rejected with message |
| R2 | `--version` output fixtures (release, local build) | build number + commit parsed and shown |
| R3 | help cache | re-parsed only when exe mtime changes |
| R4 (real) | both real runtimes | version parsed, help table has ctx-size, spec-type, sleep-idle-seconds |

### Process manager + idle (integration, fake server)

| id | case | expect |
|---|---|---|
| P1 | start -> ready -> stop | states in order; process gone; server-cwd emptied |
| P2 | start B while A runs | A stopped (exit confirmed) before B spawns |
| P3 | server exits 1 during load with "unknown argument" | `failed`, message names the flag, log path given |
| P4 | readiness timeout | child killed, `failed: timeout` |
| P5 | port held by a foreign process | `external`; foreign PID untouched after start, stop, quit |
| P6 | app process killed hard | child gone within 2 s (job object) |
| P7 | edit profile args while running | restart badge; restart runs new argv (regression for bug 4) |
| P8 | edit settings while stopped, then start | new argv used, no app restart needed |
| P9 | stop mode, no activity for N s (N=2 in test) | stopped, reason "idle" in log |
| P10 | stop mode, activity every N/2 s | stays running |
| P11 | sleep mode, fake reports sleeping | tray state sleeping; request -> awake |
| P12 | quit while starting | spawn aborted, nothing orphaned |
| P13 | API key enabled | child env has `LLAMA_API_KEY`; argv and log don't contain it |
| P14 | listen 0.0.0.0 | `--host 0.0.0.0`; Open web UI still uses 127.0.0.1 |
| P15 | start while the port watcher is mid-check | own server not reported as another program (`EXTERNAL`) |
| P16 | runtime has `--metrics` (b10519+), request in flight vs none | status busy, then idle; header says "Running (idle)" when idle |

### Command-line import (unit)

| id | case | expect |
|---|---|---|
| I1 | new commands | runtimes/folders added by path, shared flags become global args, the mmproj becomes a model field and the draft and LoRA profile fields, every profile rebuilds its command |
| I2 | same input again | all unchanged, nothing written |
| I3 | changed command | conflict, skipped; `--replace` overwrites |
| I4 | existing runtime / parent folder | matched by path, not added again |
| I5 | model already has another mmproj | command's mmproj kept in profile args |
| I9 | two commands for one model, one with `--lora` | LoRA set on that profile only; re-run unchanged |
| I6 | global flag absent from a command | profile unsets it |
| I7 | no `-m`, same model + name twice, bad JSON | reported per entry |
| I8 | CLI | dry run by default; `--write` applies; re-run writes nothing |

### Errors + logs (unit)

| id | case | expect |
|---|---|---|
| E1 | each Phase 0 log fixture | correct class and one-line message |
| E2 | unknown output | "exited with code X" + last 5 lines |
| L1 | server run | `server.log` has header with profile, runtime, version, argv; output follows live |
| L2 | run fails, then app sits idle | `server.log` still holds the failed run with exit code |
| L3 | second start after a failed run | failed run is in `server.prev.log`, new run in `server.log` |
| L4 | third start | oldest run gone; only `server.log` and `server.prev.log` exist |
| L5 | app relaunch | `app.log` moved to `app.prev.log`, new `app.log` started |
| L6 | `server.prev.log` locked (open in an editor) | start still proceeds, rotation skipped and noted in `app.log` |
| L7 | log tail: append, partial line, file replaced, large burst | only whole new lines; replaced or burst starts over from the last bytes |

### UI (pytest-qt)

| id | case | expect |
|---|---|---|
| U1 | open Settings twice (tray and second app launch) | one window, raised and focused (regression for bug 3) |
| U2 | Settings window flags | top-level, not a tool window, so it has a taskbar button |
| U3 | tray menu from fixture config | models/profiles as specified; single-profile model is a direct item |
| U4 | state changes | icon and tooltip follow P-states; Stop enabled only when running |
| U5 | profile editor change | command preview and validation update without saving |
| U6 | mmproj dropdown | compatible files first, mismatch shows warning |
| U7 | context picker "Save as default" | writes `ctx_size` once to that profile |
| U8 | Copy model id / curl | clipboard holds alias / valid curl with port (and key header if enabled) |
| U9 | launch at startup toggle | Run key created/removed with the right command line |
| U10 | second app instance | exits immediately, first instance opens Settings |
| U11 | `llama-launcher --quit` (quit message) | running instance quits the same way as the tray's Quit; Settings not opened |
| U12 | app start / tray menu | a brief card near the tray says it's running, a click opens the menu; menu items have icons |
| U14 | profile editor Speculative row | Draft lists only Auto (dflash drafts), Off (no draft) and the draft's own type; picking a value moves `--spec-type` out of profile args; Auto with an n-gram type becomes the explicit draft type |
| U13 | View server log (Settings or tray Logs submenu) | one window per file, follows appended lines, freed on close |
| U15 | engine icons | tray profile starts show the engine's emoji next to the start/restart icon; Runtimes engine cells show the same emoji before the engine name |
| U16 | app version in General tab and CLI | General tab displays `llama-launcher v<version>`; `llama-launcher-cli --version` prints the matching version |
| U17 | `/` disallowed in profile names | Settings editor blocks saving a profile name containing `/`; `profiles.toml` load skips it with a problem note |

### CLI + IPC (unit + UI)

| id | case | expect |
|---|---|---|
| CLI1 | context size shorthand parsing (`parse_ctx`) | accepts integers and `k`/`m` suffixes; rejects 0, negative, decimals, unknown units |
| CLI2 | profile target resolution (`resolve_profile`) | resolves `<model>/<profile>`, `<model>` (exact/prefix/substring), or unique `<profile>`; errors clearly on ambiguous/missing/unknown targets |
| CLI3 | CLI startup stays Qt-free | importing `llama_launcher.cli` never imports `PySide6` |
| CLI4 | offline `status`, `profiles`, `stop`, and `logs` | works when tray is not running: reports stopped or external port holder, refuses to stop external server, lists profiles, reads `server.log`/`server.prev.log`/`app.log` |
| CLI5 | `start` and `open` auto-launch the tray | launches tray detached when not running and waits until the named pipe is ready |
| CLI6 | live CLI <-> tray equivalence (`profiles`, `status`, `start`, `restart`, `stop`) | `start` with one-shot `--ctx` leaves tray picker untouched and isn't stale; `start` on an already-running profile is a no-op; `restart` reloads and applies saved config/new `--ctx`; `stop` verifies optional target and updates tray |
| CLI7 | `start` `--timeout`, `--no-wait`, and invalid timeouts | timeout returns exit code 2 while model keeps loading; `--no-wait` returns 0 with `starting` status; non-positive/non-finite `--timeout` rejected with exit code 1 |
| CLI8 | CLI external port detection & protection | `status` reports external server, `stop` and `start` refuse to interfere |
| CLI9 | `open`, `quit`, and `logs -f` streaming | `open` shows Settings; `quit` cleanly exits real tray subprocess; `logs -f` streams appended lines live |

### VRAM + tray tooltip (unit)

| id | case | expect |
|---|---|---|
| V1 | `format_vram` and VRAM display in tray/CLI | formats MB/GB; hides sub-1 MiB while running (CPU-only), still shows `0 MB` when sleeping, omitted when stopped |
| V2 | tray hover tooltip compaction | fits within Windows' 127 UTF-16 code-unit limit; uses state emojis and trims long model titles from the front so profile name and port stay intact |
| V3 | VRAM-based sleep/wake and peak reset (engines without `/props`) | drops to `<=25%` of `>=2 GiB` peak -> `SLEEPING`; wakes at `>=75%`; switching models resets peak VRAM |
| V4 | VRAM under 2 GiB peak | never triggers VRAM-based sleep |

### Real (opt-in, `pytest -m real`)

| id | case | expect |
|---|---|---|
| X1 | Gemma QAT profile at 4096 ctx | ready, `/v1/models` shows alias, one chat completion succeeds, stop frees the process |
| X2 | Qwen3.8 GSQ from flat a flat model folder with suggested sidecars | loads (the case the Llama app failed) |
| X3 | profile with a deliberately wrong mmproj | blocked by validation before launch |
| X4 | sleep mode with idle 30 s | sleeps, then wakes on a request |

### Requirement coverage

| requirement | tests |
|---|---|
| idle shutdown | P9-P11, X4 |
| custom model folders, port | C1-C8, P14 |
| KV cache options | A1, A11, U5 |
| global custom args | A1-A9 |
| per-model arg overrides | A1, A4, A13, U5 |
| multiple launch options per GGUF | F2, U3, A14 |
| import existing launch commands | I1-I8 |
| tray start/stop + context sizes | U3, U4, U7, A12, P1, P2 |
| llama.cpp version shown, custom builds | R1-R4, A10 |
| launch at startup | U9 |
| logs in one place, last two runs kept | L1-L6, E1 |
| no dup context entries (bug 1) | F2 |
| mixed sidecars in one folder (bug 2) | C1, C2, X2, X3 |
| settings window (bug 3) | U1, U2, U10 |
| quit a running instance (build script) | U11 |
| flags picked up on restart (bug 4) | P7, P8 |
| companion CLI (`llama-launcher-cli`) | CLI1-CLI9, U16, U17 |
| per-server VRAM display & VRAM sleep detection | V1-V4 |
