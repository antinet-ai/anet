# 0049 Site setup in one command

| Field | Value |
|---|---|
| Status | Approved |
| Implements | MVP item 5 in TODO.md: a command that creates the decision records stream and hands its initial key to the auditor (the specs/0023 follow-up), done the way a self-serve runtime makes setup simple: one command creates the whole site in one place, and `anet serve` then needs no folder options. AGENTS.md section 1 (evidence of who did what), section 2 (no default passwords; tamper-evident logs that can be exported and checked), section 3 (every decision logged) |
| Affects | `anet-cli` (`anet setup`; `anet serve` without folder options; the site home); `anet-access` (`site_key.rs`: writing a new site key file); `anet-trust` (`SiteKey::generate`; creating a private directory from outside the crate; the `records_created` event); `security/threat-model.md`; `TODO.md` |
| Approved by | Ibrahim Rayamah, 2026-11-15, by delegation ("start MVP item 5 and finish it, ensure you learn the commands from ollama and how they make everything simple") |

## Problem and outcome

A site that wants the decision loop today cannot get it without writing code: no command creates the decision records stream, so `anet serve --records` has nothing to open, and the stream's initial key, which the auditor needs to check the records, reaches nobody. Setting up the rest of a site takes four tools and a file written by hand: `anet-audit create` for the security log, a site key file made with some other tool and given the right mode, `anet-access init` for the first administrator, `anet-access site-key create` for the signing key, then `anet serve` with five folder options. A vendor's engineer installing Antinet at a site meets this before running a single model.

Outcome: a person sets up a site with `anet setup`, answers two prompts (their name and password), gets the two keys for the auditor, and starts the service with `anet serve`. The decision loop is on from the first start, and the auditor can check both logs with the keys they were given.

## Intent

One command creates everything a site needs in one private folder and hands the auditor's keys over once; the service finds that folder by itself.

## Context

- Read from source, Ollama (Go, MIT, `vendor/ollama` at a5864fc, 2026-11-13), 2026-11-15:
  - `ollama serve` takes no options. All state lives under one folder, `$HOME/.ollama`, and each part can be moved with an environment variable (`OLLAMA_MODELS`, `OLLAMA_HOST`; `envconfig/config.go`).
  - On its first start, `serve` creates the only secret it needs, its own key pair, and says so in one line (`cmd/cmd.go`, `initializeKeypair`).
  - The client commands are short verbs (`run`, `pull`, `list`, `ps`, `rm`, `show`, `stop`, `create`, `cp`). When the server is not running, the error names the command that fixes it: "run 'ollama serve' to start it".
  - The Linux installer creates a dedicated account whose home is `/usr/share/ollama` and a systemd unit that runs `ollama serve` with no options (`scripts/install.sh`), so the service account's `$HOME/.ollama` is the service's state.
- Read from our code, 2026-11-15:
  - `DecisionRecords::create` (`anet-records`) makes the stream in an existing private folder and returns its initial key, but nothing calls it outside tests.
  - `anet serve` requires `--store`, `--access`, `--log-dir` and `--site-key-file`, and takes `--records` optionally (`anet-cli`).
  - `SecurityLog::create`, `AccessControl::create` and the model store each require an existing folder that belongs to the engine's account alone, with protected ancestors (`anet_trust::store::open_private_directory`).
  - `read_site_key` requires the site key file to be private and to hold 64 hex characters, but no tool writes one.
  - `anet-audit create` prints a log's initial key once on standard output and its other messages on standard error. `anet-audit verify` checks an export against that key.
  - The first SecurityAdmin's password is read from the terminal twice, never from the command line (`anet_access::terminal`).
- Decided (strictest option, by delegation): Antinet keeps the Ollama shape where the security rules allow, and breaks from it in two places:
  - The service cannot create its site on first start, because AGENTS.md section 2 forbids default passwords, so a person must type the first administrator's password.
  - The initial keys must reach a person, not a service log.
  - Setup is therefore one interactive command run once, and `serve` stays non-interactive.

## Scope

In:
- `anet setup` creates the security log, the site key file, the access store with its first SecurityAdmin, the site signing key, the model store folder and the decision records stream, all in the site home.
- It prints the two initial keys once.
- It removes what it made when it fails.
- The site home: `--home`, else `ANET_HOME`, else `.anet` in the account's home folder.
- `anet serve` with no folder options serves the site in the home, with the decision records.
- A `records_created` event in the security log.

Out:
- The socket's default place, which stays `/var/run/anet/anet.sock` or `\\.\pipe\anet` (item 7 makes it with the service unit).
- The dedicated account and the service unit (item 7).
- Default places for `--typed-runner` and `--worker`.
- Home defaults for `anet-access` and `anet-audit`, whose explicit forms keep working on the home's folders.
- Re-creating a stream for a site that already has one.

## Requirements

| ID | Requirement |
|---|---|
| SET-1 | WHEN `anet setup` succeeds, the site home SHALL hold a security log, a site key file, an access store whose one principal is the named SecurityAdmin, a site signing key, an empty model store folder and a decision records stream, each in its own place: `log`, `site.key`, `access`, `models`, `records`. |
| SET-2 | The site home SHALL be the `--home` option, else the `ANET_HOME` environment variable, else the folder `.anet` in the account's home folder. IF none of them can be found, THEN `anet` SHALL refuse and name `--home` and `ANET_HOME`. |
| SET-3 | IF the site home exists and is not empty, or it or a folder above it fails the private-folder check, THEN `anet setup` SHALL refuse before creating anything. Every folder it creates SHALL be readable by the engine's account alone, and the site key file SHALL pass the check `read_site_key` makes. |
| SET-4 | `anet setup` SHALL take the SecurityAdmin's name from `--admin` or a prompt, and the password from the terminal, typed twice, before it creates anything. |
| SET-5 | WHEN `anet setup` succeeds, it SHALL print the initial keys of the security log and of the decision records once, on standard output, each with its log's id, and say on standard error that they belong to the auditor and are kept off the machine. It SHALL write neither key to a file. |
| SET-6 | IF any step of `anet setup` fails, THEN it SHALL remove everything it created, the home included if it created it, and report the failure. IF that removal fails, THEN it SHALL name what must be removed by hand. |
| SET-7 | WHEN `anet setup` creates the decision records stream, the security log SHALL record a `records_created` event naming the stream's log id, its retention in days and the SecurityAdmin who ran setup. |
| SET-8 | WHEN `anet serve` is given none of `--store`, `--access`, `--log-dir`, `--site-key-file` and `--records`, it SHALL serve the site in the home with its decision records. IF the home does not exist, THEN it SHALL refuse with a message that names `anet setup`. WHEN any of those options is given, the four required ones SHALL all be required and `--records` SHALL stay optional, as before. |
| SET-9 | `security/threat-model.md` SHALL describe the site home, the site key file setup writes and the keys it prints. TODO.md SHALL mark item 5 done and list what this spec left out. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| SET-1 | Integration test: `anet setup --home <new folder> --admin <name>` with the password on stdin. The folder then opens as each store does: the security log, the site key, the access store (the one principal, a SecurityAdmin, can log in), the site signing key (present), the model store and the records stream. | Not yet run. |
| SET-2 | Unit test of the home's resolution: option over variable over the account's folder. | Not yet run. |
| SET-3 | Integration test: setup into a folder holding a file is refused, and the file is all that is left. Unit check of the created folders' and key file's modes on Unix. | Not yet run. |
| SET-4 | Integration test: two different passwords are refused, and the home is not created. | Not yet run. |
| SET-5 | Integration test: standard output holds exactly the two labelled keys. An export of each log made with `anet-audit export` passes `anet-audit verify` with its printed key. No file under the home holds either key. | Not yet run. |
| SET-6 | Integration test: a password the access rules refuse fails setup after the security log was created, and the home is gone. | Not yet run. |
| SET-7 | The integration test reads the `records_created` event and its fields from the security log export. | Not yet run. |
| SET-8 | Integration test: `anet serve --home <the set-up folder> --socket <path>` starts, writes the decision records stream's `log_opened`, and answers `anet status`. Unit tests: serving a missing home is refused with the message, and a partial set of folder options asks for the missing ones. | Not yet run. |
| SET-9 | The threat model's and TODO's diffs. | Not yet run. |

## Design

- **The home's layout** is one type in `anet-cli`, used by `setup` and `serve`, so the two can never disagree. Its folders are `log`, `access`, `models`, `records`, and the key file is `site.key`.
- **Order of setup:**
  1. Find the home and check it.
  2. Read the name and the password.
  3. Create the home if missing, then `log`, and create the security log.
  4. Generate the site key and write `site.key`.
  5. Create `access` and the access store, log in the SecurityAdmin and create the site signing key.
  6. Create `models`.
  7. Create `records` and the stream, and record `records_created`.
  8. Drop every open store, then print the keys.

  The keys are printed last, so a failed setup never shows a key for a log it then deletes.
- **Clean-up:** setup notes each path it creates. On failure it closes every store before removing those paths in reverse order. Windows cannot remove a file that is still open.
- **The site key** is 32 bytes from the operating system's random source (`SiteKey::generate`). It is written as 64 hex characters by `anet_access::site_key::create_site_key_file`, through the same private-file creation the stores use: mode 0600 on Unix, an owner-only ACL on Windows.
- **Alternatives:**
  - *`anet records create` with four folder options.* Not chosen. It meets the letter of item 5 but leaves the four-tool setup in place.
  - *`anet serve` creating the site on its first start, as Ollama does.* Not chosen. A person must choose the first password (no default passwords), and the initial keys would land in the service's log.
  - *Writing the keys to a file for the auditor.* Not chosen. The file would stay on the machine until someone moves it, and the keys must never be on the machine. `anet-audit create` already prints its key.
- **Reversible:**
  - The folder names inside the home.
  - The `.anet` default.
  - Adding home defaults to `anet-access` and `anet-audit` later.

## Risks and open questions

- Windows: the default home `%USERPROFILE%\.anet`, the owner-only ACLs and the clean-up of open files are written for Windows but run only on the Windows pass (TODO.md).
- A person who loses the printed keys cannot verify the logs. The message says so, as `anet-audit create` does, and nothing on the machine can recover them by design.

## Status log

- 2026-11-15: Drafted and approved by Ibrahim Rayamah by delegation ("start MVP item 5 and finish it, ensure you learn the commands from ollama and how they make everything simple"), after Ollama's command line, defaults and installer were read from source.
