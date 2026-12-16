# Spaceship 3

[![release](https://img.shields.io/github/v/release/gminustwo/spaceship3?filter=v%2A&sort=semver&display_name=tag&label=release&color=orange)](https://github.com/gminustwo/spaceship3/releases/latest)
[![downloads](https://img.shields.io/github/downloads/gminustwo/spaceship3/total?label=downloads&color=brightgreen)](https://github.com/gminustwo/spaceship3/releases)
[![Buy Me a Coffee](https://img.shields.io/badge/Buy%20Me%20a%20Coffee-support-FFDD00?logo=buymeacoffee&logoColor=black)](https://buymeacoffee.com/rengar)

**Spaceship 3** runs *Pikmin 3 Deluxe* (Nintendo Switch, 2020) natively on Windows, Linux and the Steam Deck: the game's
code is statically recompiled, not emulated, and its NVN graphics are translated to Vulkan. Its sibling
**[Spaceship](https://github.com/gminustwo/spaceship)** runs *Pikmin 1* and *Pikmin 2*; both are built from the same
source.

> **No game files are included.** You need your own copy of Pikmin 3 Deluxe, version **1.1.3** (with its update),
> extracted: a folder holding `exefs` and `romfs`. Nothing from the game is in this repository or its downloads.

## Playing

1. Download the newest release from [Releases](https://github.com/gminustwo/spaceship3/releases/latest):
   `Spaceship3-<version>-windows.zip` (unzip it anywhere and start `spaceship3.exe`) or
   `Spaceship3-<version>-linux-x86_64.AppImage` (Linux and the Steam Deck: [docs/linux.md](docs/linux.md)).
2. On the start screen pick the folder with your game's `exefs` and `romfs`, then **Set up game files**. Spaceship 3
   copies them and builds the game's code for your computer, once: a few minutes.
3. Press Play (or start `spaceship3.exe --play` to skip the start screen). New versions show up on the start screen and
   install themselves; your saves, settings and game files stay.

Saves, settings and logs are in `user/` next to the program (Linux: `~/.local/share/spaceship3/user`).

## What it does

- The game reaches play in its areas with sound, movies and saves.
- 60, 90, 120 or 144 fps: the pictures in between the game's own are drawn too (its world steps 30 times a second).
- Any resolution up to 4K; ultrawide screens (21:9, 32:9) with the HUD at the window's sides; the Steam Deck's 16:10
  filled, the view taller and the HUD kept in shape.
- *Gamma* in the Video tab brightens or darkens the game's midtones (1.00 is the game's own picture).
- The buttons the game shows are drawn for the controller in use: Xbox, PlayStation, Switch, keyboard and mouse, at 4K.
- Cheats: stop the clock. Texture packs: files named after the game's own textures (`tex_<width>x<height>_<key>`, as
  the Mods tab's *Dump textures* names them), any size, in `mods/`.

## Reporting a problem

Bugs go to [Issues](https://github.com/gminustwo/spaceship3/issues/new?template=bug_report.yml); ideas and requests to
[Discussions > Feature Requests](https://github.com/gminustwo/spaceship3/discussions/categories/feature-requests).
Pikmin 1 and 2 run in Spaceship: report theirs at [gminustwo/spaceship](https://github.com/gminustwo/spaceship/issues).

**Attach the log of the play session where the problem happened.** Every start of Spaceship 3 writes a new log, named by
the date and time it started (`spaceship_2026-12-04_09-56-39.log`), and keeps the newest 10: a later start doesn't
overwrite it, but if you played again after the problem, the newest log is from that later start - pick the one from the
session where it happened, by its date and time.

- **Windows**: the `user\logs` folder next to `spaceship3.exe`
- **Steam Deck / Linux**: `~/.local/share/spaceship3/user/logs`

Your home folder is written as `~` (`%USERPROFILE%` on Windows) in it, so you can attach it as it is. **Report a bug** in
Spaceship 3's menu (F1, or Back+Start on a controller) opens the form with your answers filled in, and the log's folder
beside it.

## Building from source

Spaceship 3 is built from the same source as Spaceship: [docs/BUILD-windows.md](docs/BUILD-windows.md) has the tools
(Linux: [docs/linux.md](docs/linux.md)). With the game in `extracted/spaceship3/`:

    make gen GAME=spaceship3     # recompiles the game's code into generated/
    make GAME=spaceship3         # the development build (build/spaceship.exe) and the game's library
    build/spaceship.exe --title=spaceship3

The release program is `make PACKAGE=3` (`build/pkg3/spaceship3.exe`), packed by `make dist PACKAGE=3` (Windows) and
`make appimage PACKAGE=3` (Linux). `tools/gen32.py` turns the
game's 32-bit ARM code into C; `runtime/arm32.c` and `runtime/nvn` run it: its addresses, system calls and NVN graphics.

## Credits and license

MIT (see [LICENSE](LICENSE)). Built on OrigamiRecomp, and through it TTYDRecomp, PrimeRecomp and LAS Recomp (Peiikai).
Pikmin is a trademark of Nintendo; Spaceship 3 isn't affiliated with or endorsed by Nintendo.
