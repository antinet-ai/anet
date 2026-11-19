# 0042 Vision console

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | The console part of the specs/0031 Scope item "the console, live view and GB28181 through `anet-serve` over TLS", on the listener of specs/0035: the imported browser console served by the service, logging in through `anet-access`, calling the vision API, media and events of specs/0031. AGENTS.md section 2 (authenticate every caller, roles, secure defaults), section 5 (operator screens) |
| Affects | `anet-serve` (`api/console.rs`: the console's files and the browser session; `api/mod.rs`: routes and the request check; `sessions.rs`: browser sessions on the network listener; `api/vision.rs`: media at its data paths; `POST /v1/password`); `anet-cli` (`serve --console <dir>`); `vision/web` (the request client, the login, password change and logout, the event streams, the build's base path); tests; `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah by delegation, 2026-11-15 |

## Problem and outcome

Since specs/0031 the vision tier has no screen: the imported Vue console still exists in `vision/web`, but nothing serves it, it logs in through routes that were removed, it calls `/gtw/vision/...` paths the service does not have, and it opens a WebSocket that no longer exists. A site that adds a camera or reviews an alarm has to script the API.

The outcome: a site that starts the service with `--console` and the network listener opens `https://<host>/console/` in a browser, logs in with an `anet-access` person, and uses the console with that person's roles; every call goes through the service's own authorisation, every file through the service's media route, and every event through its event stream.

## Intent

Serve the built console from the service, give browsers a session they can use across their connections without weakening the API's other callers, and adapt the console to the service's routes in one client layer.

## Context

Each fact says whether it was read from source, read from our code or decided. All were checked on 2026-11-15.

- Read from source: every console call goes through `src/utils/request.js` (axios) with `/gtw/vision/<route>` paths, a few of them `GET`; the login page posts `/gtw/vision/login/dologin` and keeps a token in `localStorage`; the password dialog posts `/gtw/vision/login/ModifyPassword`; two views open a WebSocket for events; pictures and clips are shown by their data paths (`/event/...`, `/web/...`).
- Read from our code: a person's token is valid only on the connection that logged in (specs/0015 SRV-6); browsers spread requests over several connections, so a browser cannot keep such a token. Vision routes are matched by name without regard to case and take `POST` (or `PUT` for the chunk upload); media is `GET /v1/vision/media/<directory>/<path>`; events are server-sent at `GET /v1/vision/events`.
- Read from our code: `AccessControl::change_own_password` changes a person's own password under `ChangePassword`; the service has no route for it.

## Scope

In: serving the console's files; the browser session; the request check against cross-site requests; media at the console's data paths; the password route; the console's client changes and build. Out: live view (specs/0043) and GB28181 (specs/0044), whose screens stay and answer with the service's refusal; translating the console's texts.

## Requirements

| ID | Requirement |
|---|---|
| CON-1 | WHEN `anet serve` is given `--console <dir>`, the service SHALL serve the files below that directory at `/console/...` (and `/console/` as `index.html`), only regular files reached without links, with a content type from an allowed list by extension, a Content-Security-Policy allowing only the service's own origin for scripts, connections, frames and forms, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer` and `Cache-Control: no-store`; without `--console` those paths SHALL be 404. |
| CON-2 | A person who logs in over the network listener SHALL also receive the token as a cookie `anet_session` with `HttpOnly`, `Secure`, `SameSite=Strict` and `Path=/`; on the network listener a request MAY carry the token in that cookie instead of the header, and a token issued there SHALL be accepted on any network connection from the same remote address and never on the local socket. Logging out SHALL clear the cookie. |
| CON-3 | A request on the network listener that authenticates by the cookie and is not `GET` or `HEAD` SHALL carry the header `X-Anet-Request: 1`, or be refused 403 and recorded. |
| CON-4 | `GET /event/...`, `/web/...`, `/camera/...`, `/weblogo/...`, `/audioMng/...` and `/weblibPic/...` SHALL answer as `GET /v1/vision/media/<same path>`, with the same authorisation, ranges and streaming. |
| CON-5 | `POST /v1/password` with `current_password` and `new_password` SHALL change the session's person's own password under `ChangePassword`, and SHALL be refused to programs. |
| CON-6 | The console SHALL send every `/gtw/vision/<route>` call as `POST /v1/vision/api/<route>` (keeping `PUT` for the chunk upload) with `X-Anet-Request: 1`, log in, change the password and log out through `/v1/login`, `/v1/password` and `/v1/logout`, keep no token where scripts can read it, read events from `GET /v1/vision/events`, and be built with `/console/` as its base. |
| CON-7 | `security/threat-model.md` SHALL state the browser session's controls. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| CON-1 | Service test: a file served with its headers; `..`, a link, a directory and an unknown extension refused; 404 without `--console`. | Run 2026-11-15 on macOS: `the_console_and_its_browser_session` and the unit test `console_files_are_plain_regular_files_of_allowed_kinds`, passed. 2026-11-19: the built console's two inline scripts moved to `public/console-config.js`, since the CSP allows no inline script; `dist/index.html` now loads only files of its own origin. |
| CON-2 | Service test over TLS: the cookie's attributes; the cookie alone authenticates on a second connection from the same address; the token is refused on the socket; logout clears it. | Run 2026-11-15 on macOS over TLS: the cookie's attributes, the cookie alone on a second connection from the same address, refusal on the socket, cleared at logout; passed. |
| CON-3 | Service test: a cookie `POST` without the header is 403 and recorded, with it is served. | Run 2026-11-15 on macOS: a cookie `POST` without `x-anet-request` is 403 and recorded; with it, served. Passed. |
| CON-4 | Linux service test: `/event/...` returns the stub's picture. | Run 2026-11-19 on Linux arm64 (Docker, RV1126B build, `tests/vision.rs` `media_is_authorised_per_directory`): `/event/...` returns the stub's picture with its content type, a range on the alias is 206 with the right bytes, `/weblibPic/...` is 403 for an observer and 200 for a ConfigureAdmin, `..` paths are 404. The whole vision suite: 17 of 20 passed at once; the other three passed when rerun alone: this test after a wrong assertion was removed (no token over the socket acts as the bound program, so it is not unauthenticated), `the_real_worker_loads_only_the_bundles_it_is_handed` with `ANET_TEST_VISION_PRESETS` and a writable workspace, and `a_worker_that_streams_falsely_is_ended`, which failed once under the full run (recorded in TODO.md). |
| CON-5 | Service test: a person changes the password and logs in with the new one; a program is refused. | Run 2026-11-15 on macOS: a person changes their own password and logs in with the new one; a program is refused. Passed. |
| CON-6 | `npm run build` and `npm test` in `vision/web`; the client's mapping checked by a script test. | Run 2026-11-19 on macOS: `npm ci`, `npm run build` (base `/console/`) and `npm test`, 81 of 81. `request_behavior_check` now checks the mapping (`/gtw/vision/<route>` to `POST /v1/vision/api/<route>`, a former `GET` sent as `POST`, the chunk upload as `PUT`, other paths untouched, an empty route refused), the `X-Anet-Request` header, credentials sent, no token header, and a service refusal's message shown; `edge_behavior_check` logs in and out through `/v1/login` and `/v1/logout` and finds no token or password in storage; `model_config_behavior_check` downloads through the mapped route; `realtime_preview_behavior_check` reads events from `/v1/vision/events` and closes the stream on leaving. |
| CON-7 | The threat model's diff. | Done 2026-11-19: `security/threat-model.md` way in 11 names the browser session, the password route, the console's files and the media aliases; four rows under the local service give the cookie and cross-site controls, the console's files and CSP, the aliases and the password route. |

## Design

**One client layer.** The console's 159 files call the API through `request.js`, so mapping the paths and the method there, and the login, password, logout and event code in their four files, adapts the console without touching its screens.

**Browser sessions.** Browsers need a credential they send on every connection and scripts cannot read: an `HttpOnly` cookie. It is accepted only on the network listener and only from the address that logged in, which keeps the token tied to one client as SRV-6 intends; `SameSite=Strict` and the custom header stop another site from making the browser act, since a cross-site form can neither send the cookie nor set the header.

**Why the service serves the console.** The same process that authorises the API serves its client, so the console is reachable only where the API is and needs no web server of its own; specs/0031 removed nginx for that reason.

**Alternatives considered.** *Tokens in `localStorage`.* Rejected: any injected script could read them. *A separate web server.* Rejected: a second listener to harden and keep in step.

**Trade-offs.** A browser behind a proxy that changes its address mid-session must log in again.

## Risks and open questions

1. **The console's own code.** It is imported and large; its texts and screens are not reviewed here, and its dependencies are pinned by `package-lock.json` (specs/0030).

## Status log

- 2026-11-15: Drafted and approved by Ibrahim Rayamah by delegation ("I give you permission to write, approve, implement, move on to next").
- 2026-11-15: Service half built and committed; the spec stays Approved. Done and run on macOS: CON-1 (console files with their headers, `the_console_and_its_browser_session` and the unit test of refused paths), CON-2 (cookie with its attributes, accepted alone on another connection from the same address, refused on the socket, cleared at logout), CON-3 (a cookie `POST` without `x-anet-request` is 403 and recorded), CON-5 (a person changes their own password and logs in with it). Built, not yet run: CON-4, the media aliases at the console's data paths (needs the Linux vision suite). The specs/0035 test now expects a network token to hold across connections from the same address, as CON-2 says. Remaining: CON-4's Linux run; CON-6, the console's client changes in `vision/web` (request mapping, login, password, logout, event stream, `/console/` base) with `npm run build` and `npm test`; CON-7, the threat model row; then the evidence rows.
- 2026-11-15: Paused at the service half by Ibrahim Rayamah, since the vision tier is outside the MVP (TODO.md, "MVP"); the spec stays Approved with CON-4, CON-6 and CON-7 remaining.
- 2026-11-19: Finished and moved to Implemented by Ibrahim Rayamah's instruction ("finish all"). The console's client: `src/utils/visionApi.js` maps every `/gtw/vision/` call onto the service's route and method with `X-Anet-Request: 1`, logs in, changes the password and logs out through `/v1/login`, `/v1/password` and `/v1/logout` with the password sent as typed over TLS (the imported MD5 is gone, and `js-md5` with it), keeps only a `signedIn` flag for the router, reads events with `EventSource`, and downloads files through one helper instead of four hand-made requests; the imported forced-password dialog is removed, since the service has no default password; pages that sent the browser to `/#/boxLogin` after a reboot or address change go to the console's own login. The service's refusals (`{ error: { message, type } }`) reach the person's screen. Found on the way: the CSP the service sends would have blocked the console's inline scripts.
