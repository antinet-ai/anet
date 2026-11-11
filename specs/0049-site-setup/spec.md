# 0049 Site setup in one command

| Field | Value |
|---|---|
| Status | Implemented |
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
| SET-1 | Integration test: `anet setup --home <new folder> --admin <name>` with the password on stdin. The folder then opens as each store does: the security log, the site key, the access store (the one principal, a SecurityAdmin, can log in), the site signing key (present), the model store and the records stream. | Run 2026-11-15, macOS arm64: `anet-cli/tests/setup.rs` `setup_creates_a_whole_site_and_hands_over_both_keys_once` runs the built `anet setup --home <new folder> --admin site-admin` with the password twice on stdin. The test then opens the security log, reads the site key file, opens the access store, logs in the one principal (a SecurityAdmin), finds the site signing key, finds the model store folder empty and opens the decision records. Run by hand with `ANET_HOME`, the same layout appears, the next command printed is `anet serve`, and a second setup into it is refused. |
| SET-2 | Unit test of the home's resolution: option over variable over the account's folder. | Run 2026-11-15: `home::tests::the_option_wins_over_the_variable_which_wins_over_the_account_folder`. It checks the option over the variable over `<account home>/.anet`. With no home at all, or an empty one, the command refuses and names `--home` and `ANET_HOME`. An empty `ANET_HOME` is refused rather than ignored. |
| SET-3 | Integration test: setup into a folder holding a file is refused, and the file is all that is left. Unit check of the created folders' and key file's modes on Unix. | Run 2026-11-15: `anet-cli/tests/setup.rs` `setup_refuses_a_home_with_files_and_mismatched_passwords`: a home holding a file is refused with nothing printed, and the file is all that is left. The main setup test reads mode 0700 on the home and on all four folders, and 0600 on `site.key`. `site_key::tests::a_created_site_key_file_is_private_reads_back_and_is_never_overwritten` shows the file passes `read_site_key` and is never written over. A new home's folders above it pass the ancestor check before anything is created. |
| SET-4 | Integration test: two different passwords are refused, and the home is not created. | Run 2026-11-15: in the same test, two different passwords are refused and the home is never created. |
| SET-5 | Integration test: standard output holds exactly the two labelled keys. An export of each log made with `anet-audit export` passes `anet-audit verify` with its printed key. No file under the home holds either key. | Run 2026-11-15: in the main setup test, standard output holds exactly two lines, `security log <id>: <key>` and `decision records <id>: <key>`, and each id matches its key. Each log, exported with `export_records` as `anet-audit export` does, passes `verify` with its printed key and its head. No file under the home contains either key. |
| SET-6 | Integration test: a password the access rules refuse fails setup after the security log was created, and the home is gone. | Run 2026-11-15: `anet-cli/tests/setup.rs` `a_setup_that_fails_part_way_removes_everything_it_made`: the password `short`, refused by the access rules after the security log and the site key file exist, fails setup with "Setup failed and removed what it had created". The new home is gone, and an existing empty home is left empty. Each path is noted only after this run created it, so a folder another process made in the meantime is never removed. |
| SET-7 | The integration test reads the `records_created` event and its fields from the security log export. | Run 2026-11-15: the main setup test finds `records_created` in the verified security log export, with the records log's id, `retention_days` and the SecurityAdmin's pseudonym as `principal`. |
| SET-8 | Integration test: `anet serve --home <the set-up folder> --socket <path>` starts, writes the decision records stream's `log_opened`, and answers `anet status`. Unit tests: serving a missing home is refused with the message, and a partial set of folder options asks for the missing ones. | Run 2026-11-15: `anet-cli/tests/setup.rs` `serve_runs_the_site_in_the_home_with_its_decision_records` runs the built `anet serve --home <the set-up folder> --socket <path>`. It listens, and `anet status --as site-admin` answers. It stops cleanly on SIGINT. The security log then holds `serve_started` and `login_succeeded`, the records log holds `log_opened`, and both verify with the printed keys. Serving a missing home is refused with "run `anet setup` first". `tests::serve_takes_the_home_or_every_required_folder` shows the home layout, a partial set of folder options asking for `--log-dir`, `--home` refused beside `--records`, and the explicit form with no records as before. |
| SET-9 | The threat model's and TODO's diffs. | Run 2026-11-15: `security/threat-model.md` gains the site home as an asset, setup among the command-line tools, and three threats with their controls. TODO.md marks item 5 done with its follow-ups and adds the Windows check under "Not yet verified". |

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
- 2026-11-15: Implemented on macOS arm64 as the evidence rows record. Checks:
  - `cargo test --workspace --no-fail-fast` with every test setting: 581 passed, 0 failed, 3 ignored. This run is required because `anet-cli` gained the `anet-records` dependency.
  - After the review fixes below, the touched suites of `anet-cli`, `anet-access` and `anet-trust`: 85 passed.
  - Clippy with `-D warnings` on `anet-trust`, `anet-access` and `anet-cli`, `cargo fmt --check` and `cargo deny check` pass.
  - The Windows clippy pass from this Mac covers `anet-trust` and `anet-access`. `anet-cli` and the Windows runs are owed in TODO.md under "Not yet verified".

  Decisions in implementation:
  - The site key's hex is built in one wiped buffer (`SiteKey::to_hex`) instead of the shared encoder, which leaves a copy of each byte in freed memory.
  - The key-file writer removes a file it created but could not finish.
  - A second review moved each clean-up note to after the path is created, so a race can never remove another process's folder.
  - The doc comment on `SiteKey` no longer says the engine never writes the key.
  - `anet status` works for a SecurityAdmin, since every principal may read the status.
- 2026-11-17: Windows run on the MSI PC (Windows 11 Pro 22631, Intel Core i5-11400H); the PC's clock read 2026-11-11. The first run found that `anet setup` could not create a site home on Windows at all: every setup into a new folder stopped with "Could not open …\site: The system cannot find the file specified". The Windows form of `anet_trust::store::ensure_ancestors_protected` opened the folder itself to check that its volume keeps ACLs, and the home does not exist yet when setup checks it; the Unix form reads only the ancestors. Fixed as SET-3 requires: when the folder does not exist, its parent's volume is inspected, the volume the folder will be created on. `tests/setup.rs` now runs on Windows too: the protected DACL granting only SYSTEM, Administrators and the account stands in for the Unix modes, the pipe of `anet_test_support::listener_path` for the socket, and the service is ended rather than sent Ctrl-C. Ran: `cargo test -p anet-cli`, `setup` 4 of 4 (SET-1 and SET-3 to SET-8, including the clean-up after a part-way failure while the stores' files had been open), `cli` 1 and the unit tests 12; `cargo test -p anet-trust`, 68 unit and `windows_store` 19 with 6 ignored, as before the fix. By hand, the default home (SET-2): `anet setup --admin site-admin` with `ANET_HOME` unset resolved `%USERPROFILE%\.anet`, passed the folder checks and stopped at the mismatched empty passwords from standard input, leaving nothing. Clippy with `-D warnings` on the whole workspace passes natively.
