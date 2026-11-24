# 0101 Neutral time defaults and a Latin font for the vision tier

| Field | Value |
|---|---|
| Status | Approved |
| Implements | The two findings recorded in TODO.md on 2026-11-24 while removing Chinese text |
| Affects | `vision/src/service/system/impl/TimeServiceImpl.cc`, `vision/src/service/system/dto/SystemTimeDto.h`, `vision/src/service/system/ITimeService.h`, `vision/test/test_time_service_impl.cc`, `vision/web/src/views/box/systemManagement/systemConfig/components/TimeConfigSet.vue`, `vision/src/app/app_init.cc`, `vision/CMakeLists.txt`, `vision/third-party.lock`, `vision/.gitignore`, `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-24 ("Yes, fix both") |

## Problem and outcome

A site that installs the vision tier sees a time page that says NTP is switched on against `ntp.aliyun.com` and that the clock is in UTC+08:00 (Beijing). Neither was chosen by the site. The worker never runs that NTP timer (host changes are refused, specs/0031 VW-15), but the stored default still names an internet server, and an air-gapped plant in Europe or Turkey starts eight hours off. On-screen and alarm-picture text is drawn with Source Han Sans CN, an 8.4 MB CJK font fetched from the artifact store, though every label is now English.

Outcome: a fresh install stores NTP off with no server named and the time zone at UTC, and the console shows that. The renderer loads DejaVu Sans, a Latin, Greek and Cyrillic font pinned by SHA-256 in the lock, and nothing fetches, installs or looks up the CJK font.

## Intent

Make the vision tier's defaults name no outside server and no particular country, and draw text with a font made for the languages its sites use.

## Context

- Read from source: `TimeServiceImpl.cc` defaults `NtpPersist` to `enable 1`, `ntp.aliyun.com`, port 123, 60 minutes, and the time zone to city 75 (`+08:00`). `StartNtpTimer` returns at once while `refused::kHostChangesAllowed` is false, so no periodic sync runs. A test request (`enable 2`) still calls `NtpCalibrate`, which connects to the server the request names.
- Read from source: `IsValidNtpConfig` requires a valid host even when NTP is off, and a persisted file that fails it is rewritten with the defaults.
- Read from source: the embedded time-zone table (95 cities) keys each display name as `zh_cn`; city 35 is "(UTC+00:00) Coordinated Universal Time". The key is internal to `TimeServiceImpl.cc`; the API returns it as `TimeZoneItem::name`.
- Read from source: `app_init.cc` tries four paths for `SOURCEHANSANSCN-REGULAR.OTF` and falls back to the media library's built-in text when none loads. `CMakeLists.txt` installs the file to `font/`; `third-party.lock` fetches it from the artifact store and copies it to `vision/data/`.
- Measured 2026-11-24: `dejavu-fonts-ttf-2.37.tar.bz2` from the project's GitHub release is 5.2 MB with SHA-256 `fa9ca4d13871dd122f61258a80d01751d603b4d3ee14095d65453b4e846e17d7` and holds `ttf/DejaVuSans.ttf`.

## Scope

In: the NTP and time-zone defaults, the validity rule for a disabled NTP configuration, the console's fallback offset, the display-name key, the font the renderer loads and how it is fetched and installed.

Out: whether a site may run NTP from the worker at all (host changes stay refused), the NTP test request's path through the egress gate (recorded in TODO.md), rewriting a configuration a device already stored with the old defaults (its timer never ran, and a site changes it from the console).

## Requirements

| ID | Requirement |
|---|---|
| VND-1 | WHEN no valid NTP configuration is stored, the time service SHALL store and report NTP as off with no server named. |
| VND-2 | WHEN no valid time zone is stored, the time service SHALL store and report UTC (`+00:00`, city 35). |
| VND-3 | IF a stored NTP configuration is off and names no server, THEN the time service SHALL accept it as valid and leave the file unchanged. |
| VND-4 | WHILE NTP is on, the time service SHALL require a valid server name, as before. |
| VND-5 | WHEN the console's time page knows no offset, it SHALL use `+00:00`. |
| VND-6 | The on-screen text renderer SHALL load `DejaVuSans.ttf`, fetched by `third-party.lock` from its upstream release and checked against its SHA-256, installed to `font/`; no build, package or lookup SHALL name the CJK font. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| VND-1 | `test_time_service_impl.cc`: a service with no config files reports NTP off and an empty server | Owed: the vision suites need the Docker build image; Docker was not running on 2026-11-24 |
| VND-2 | `test_time_service_impl.cc`: a service with no config files reports `timeZoneId 35` and `+00:00` | Owed, as VND-1 |
| VND-3 | `test_time_service_impl.cc`: a stored `{"enable":0,"ntpServer":""}` is kept as written | Owed, as VND-1 |
| VND-4 | Existing test "rejects invalid NTP configuration at service boundary" | Owed, as VND-1 |
| VND-5 | Read the changed line; `vite build` | 2026-11-24: `npx vite build` in `vision/web` passes |
| VND-6 | `fetch-third-party` with the new lock fetches and checks the font; search of the repo for the old file name finds only history | 2026-11-24: `fetch-third-party --item font-dejavu-sans` fetched the archive, matched its SHA-256 and copied `data/DejaVuSans.ttf` (739 KB, SHA-256 `7da195a7…8954`, equal to the release's `ttf/DejaVuSans.ttf`); `rg -i sourcehans` over the repo finds only this spec, and `rg -i "source han"` only specs/0030's history. The renderer loading the file on a device is owed with VND-1 |

## Design

- Defaults: `NtpPersist` becomes `enable 0`, server empty; `TimeZonePersist` becomes offset 0, city 35, `+00:00`, and the two fallbacks to city 75 become one named constant for city 35. `SystemTimeDto`'s default value follows.
- Validity: a configuration is valid when NTP is off and the server is empty or valid, or when NTP is on and the server is valid. Rejected alternative: keep requiring a host and default to a placeholder such as `pool.ntp.org`, which still names an internet server.
- The `zh_cn` key and field become `name`; the table is embedded, so no stored file changes.
- Font: DejaVu Sans covers Latin (Turkish included), Greek and Cyrillic in 0.7 MB and is a plain TTF FreeType reads. Rejected: Noto Sans (larger set of files to pin for the same coverage), keeping Source Han Sans (8.4 MB for scripts no site uses), the media library's built-in text alone (no Turkish characters). The lock fetches it from upstream rather than the artifact store, as the source libraries are.
- Reversible: both defaults are data a site overrides from the console; the font is one lock item and four paths.

## Risks and open questions

- The C++ changes are not compiled here until the Docker build image runs.
- DejaVu's glyph metrics differ from Source Han Sans, so OSD text may sit a pixel or two differently; the renderer measures each string, so nothing overflows.

## Status log

- 2026-11-24: Draft and Approved (Ibrahim Rayamah, "Yes, fix both").
- 2026-11-24: Implemented in code. `clang++ -std=c++20 -fsyntax-only` passes on `TimeServiceImpl.cc` and `test_time_service_impl.cc` against the fetched third-party headers. The Catch2 suites stay owed until Docker Desktop runs here, so the status stays Approved.
