# larp amd-mix

A personal branch of [gamingwithhomie/larp](https://github.com/gamingwithhomie/larp), based on its AMD channel (`release/amd-v1.3.1`). It is tuned and tested on a single machine and is shared for people with similar hardware. It is not an official larp release. Report problems here, not upstream.

You need your own copy of the game. This repository and its releases contain no game files.

## Tested on

| Part | Value |
|---|---|
| GPU | AMD Radeon RX 9070 XT (RDNA4, 16 GB) |
| RAM | 32 GB + pagefile |
| OS | Windows 11 |
| Game build | 1.0.2.1 |
| Resolution | 2560x1440, FSR quality, XeSS frame generation 2x, 60 fps output |

| Profile | Game fps (median) | GPU busy | Frame pacing | VRAM used |
|---|---|---|---|---|
| Series S (recommended) | ~47 | ~100% | ~4% of windows with a >50 ms gap | ~10.5 GB |
| Series X | ~38 | ~99% | ~35% of windows with a >50 ms gap | ~12.8 GB |

Measured from larp's own log lines over short in-world runs. The output stays at 60 fps through frame generation. Series X shows no visible quality gain on this machine, so Series S is the default.

Other hardware has not been tested. NVIDIA and Intel cards should use upstream larp instead.

## Install

1. Download `larp-amd-mix-*-FULL.zip` from [Releases](../../releases) and extract it to a folder without special characters, for example `D:\Larp`.
2. Run `1-Select-Game-Folder.bat` and pick the folder that contains `game_scarlett_master.exe`.
3. Run `2-Play-SeriesS.bat`. The first start compiles shaders and takes a while.

`Play-SeriesX.bat` starts the Series X profile. `Play-SeriesX-DRED.bat` does the same with D3D12 device-removed diagnostics, which is useful for reporting a crash. Logs go to `logs\`, and saves and settings go to `data\`. Press F10 for the settings menu.

On the first start, `recommended-settings.ini` is copied to `data\7952987A\settings.ini`. After that, changes made in F10 are kept. Delete that file to go back to the tested settings.

## What differs from upstream

- **Weather fix on by default.** One hook fixes the title's stuck weather. It only installs on the verified 1.0.2.1 code and can be turned off in F10 or with `LARP_WEATHER_FIX=0`. The fix itself is upstream's ([b772e380](https://github.com/gamingwithhomie/larp/commit/b772e3806c8a16f4bd2091ab6da58a216e5fd929)).
- **Intel XeSS frame generation** (`LARP_XESS_FG`), ported from [iceboerg00/larp-amd](https://github.com/iceboerg00/larp-amd). The launchers use 2x on top of FSR upscaling.
- **Merged open PRs and fixes**:
  - RDNA4 shader-compiler crash guard;
  - non-uniform descriptor fix on AMD;
  - volumetric water and NaN fixes (#637);
  - DualSense haptics (#1909);
  - first-person FOV settings;
  - `LARP_PRESENT_WAIT` and ReBAR upload paths.
- **Launcher settings:** `LARP_VIEW_HEAP=uncapped`, `LARP_SKIP_INTRO=1`, `LARP_PRESENT_WAIT=0`.

## Build from source

```
cargo build --release -p larp
```

The release package adds redistributable SDK files to `bin\`:

- `D3D12\` (Microsoft Agility SDK);
- `fsr\` (AMD FidelityFX, MIT, license included);
- `xess\` (Intel XeSS, license included).

## License

GPL-3.0, the same as upstream (see `LICENSE`).
