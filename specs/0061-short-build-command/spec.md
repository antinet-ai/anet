# 0061 Building against the release with one short command

| Field | Value |
|---|---|
| Status | Implemented |
| Implements | A simpler build for C and C++ products on Linux than specs/0060 gives |
| Affects | `anet-client-c` (a build script that sets the library's soname); `anet-cli/src/service/linux.rs` (install and uninstall); `anet-cli/tests/linux-service/run.sh`; `README.md` |
| Approved by | Ibrahim Rayamah, 2026-11-16, by delegation ("if making it simpler won't cause any issues, then this command should definitely be made simpler") |

## Problem and outcome

Since specs/0060, a vendor builds against the installed release with:

```bash
g++ -std=c++17 -I/opt/anet/current app.cpp -L/opt/anet/current -lanet_client -Wl,-rpath,/opt/anet/current
```

That is three paths and a run-time search path to get right in every build file. A missing rpath only fails when the program runs on the next machine.

Outcome: on an installed Linux machine,

```bash
g++ app.cpp -lanet_client
```

builds the program, and the program finds the library when it runs, through every update and rollback.

## Intent

`anet service install` places the C library and its headers where Linux compilers and the dynamic loader already look, as links that follow the installed release.

## Context

- **Read from source, `anet-cli/src/service/linux.rs`, 2026-11-16.** Install already links `/usr/local/bin/anet` to `/opt/anet/current/anet`, replacing whatever is at that path. Uninstall removes that link only when it points into `/opt/anet`.
- **Cited from the GCC documentation and Debian's configuration:**
  - GCC on Debian searches `/usr/local/include` for headers and `/usr/local/lib` for libraries by default.
  - glibc's dynamic loader finds `/usr/local/lib` through its cache, which Debian's `/etc/ld.so.conf.d/libc.conf` lists and `ldconfig` rebuilds.
  - GCC 11 and later and Clang 16 and later compile C++17 by default; Debian 12 ships GCC 12.

  The end-to-end run checks all of these on Debian 12.
- **Read from the built library, 2026-11-16.** rustc gives a `cdylib` no `SONAME` by default. `ldconfig` keys its cache on the soname, so the library is given one, `libanet_client.so`, at link time.

## Scope

In:
- The soname.
- Links at `/usr/local/lib/libanet_client.so`, `/usr/local/include/anet_client.h` and `/usr/local/include/anet_client.hpp`, all pointing through `/opt/anet/current`.
- `ldconfig` after install and uninstall.
- The same rule for every install link, `/usr/local/bin/anet` included: install replaces only its own links, and refuses anything else.
- Uninstall removes them.

Out:
- Windows, which has no standard search folder for libraries. A Windows build points at the release folder as before.
- macOS, which has no service install yet.
- A versioned soname. The library's interface is JSON that only grows, and it is replaced together with the engine it talks to (specs/0060).

## Requirements

| ID | Requirement |
|---|---|
| SBC-1 | WHERE the platform is Linux, the C library SHALL carry the soname `libanet_client.so`. |
| SBC-2 | WHEN `anet service install` runs, it SHALL create these links to the files of the same name under `/opt/anet/current`, each replaced in one rename, and then run `ldconfig`:<ul><li>`/usr/local/lib/libanet_client.so`</li><li>`/usr/local/include/anet_client.h`</li><li>`/usr/local/include/anet_client.hpp`</li></ul>A program built with `g++ app.cpp -lanet_client` SHALL then build and run, and SHALL keep running across `anet update` and `anet update rollback`. |
| SBC-3 | IF one of the install links (SBC-2's three and `/usr/local/bin/anet`) already exists and is not a link into `/opt/anet`, THEN install SHALL refuse before changing anything, and SHALL name the path. |
| SBC-4 | `anet service uninstall` SHALL remove every install link that points into `/opt/anet`, and then run `ldconfig`. |

## Verification

| ID | Check | Evidence |
|---|---|---|
| SBC-1 | `run.sh`: `readelf -d` on the installed library shows `SONAME libanet_client.so`. | Run 2026-11-16 in the Debian 12 systemd container on releases 1 and 2 built by `release.sh` (source commit c70acac of the e2e copy): `readelf -d` on the installed library shows `Library soname: [libanet_client.so]`, and `ldconfig -p` lists it. |
| SBC-2 | `run.sh`: the three links point into `/opt/anet/current`; as the vendor account, `g++ /home/vendor/client.cpp -lanet_client` builds a program that logs in and reads the status; after the update to release 2 and the rollback to release 1, it still runs. | Run 2026-11-16 in the Debian 12 systemd container on releases 1 and 2 built by `release.sh` (source commit c70acac of the e2e copy): the four links point into `/opt/anet/current`; as the account `vendor`, `g++ -Wall -Wextra -Werror client.cpp -lanet_client -o client` built the program with no path or standard given (GCC 12), and it logged the administrator in and read the status on release 1, again after the update to release 2, and again after the rollback to release 1. |
| SBC-3 | `run.sh`: with a plain file at `/usr/local/include/anet_client.h`, install refuses naming it and leaves no service. Unit test of the link check. | Run 2026-11-16 in the Debian 12 systemd container on releases 1 and 2 built by `release.sh` (source commit c70acac of the e2e copy): with a plain file at `/usr/local/include/anet_client.h`, `anet service install` refused, naming the path; no unit, no `/opt/anet` and no account `anet` were made, and the file was untouched. Unit test `install_takes_only_free_paths_and_its_own_links` (a free path and an own link are taken; a foreign link and a plain file are not) passes in the Linux build image, where clippy on `anet-cli` and `anet-client-c` with `-D warnings` is clean. |
| SBC-4 | `run.sh`: after uninstall, none of the four links exists. | Run 2026-11-16 in the Debian 12 systemd container on releases 1 and 2 built by `release.sh` (source commit c70acac of the e2e copy): after `anet service uninstall`, none of the four links exists. The run ended with ALL CHECKS PASSED. |

## Design

One function, `link_from_current(link, file)`, makes each link:
1. It checks what is at the path. Nothing, or a link into `/opt/anet`, may be replaced; anything else is refused.
2. It creates the new link beside the old path.
3. It renames the new link over the old one.

The check for all four paths runs before install changes anything, so a refusal leaves the machine as it was.

The soname comes from a build script in `anet-client-c` that passes `-Wl,-soname,libanet_client.so` to the linker for Linux targets only.

**Alternatives considered:**
- *A pkg-config file.* Not chosen. The command would still be `g++ app.cpp $(pkg-config --cflags --libs anet)`, and the run-time search path would still be missing.
- *Copying the files into `/usr/local`.* Refused. Copies would not follow an update or a rollback.

## Risks and open questions

- A distribution whose loader configuration leaves out `/usr/local/lib` would find the library at link time but not at run time. Debian, Ubuntu and RHEL all list it. The end-to-end run checks Debian.

## Status log

- 2026-11-16: Written after the instruction to make the build command simpler if that causes no issue. Approved by Ibrahim Rayamah by delegation, as the header records.
- 2026-11-16: Implemented as the evidence rows record. Install now also refuses a foreign file at `/usr/local/bin/anet`, which it used to replace.
