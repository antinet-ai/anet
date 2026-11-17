# Build and install

## Build

```bash
cd engine
cargo build
```

## Install at a site

From an unpacked signed release, on Linux with systemd:

```bash
sudo ./anet service install
```

It creates the account `anet`, sets up the site in `/var/lib/anet` (asking for the first administrator's name and password, and printing the two keys for the auditor), and starts the capped, sandboxed service. A program reaches it once its account is in the group `anet` and bound with `anet-access`.

The release also carries the C library and its headers, and install links them into `/usr/local` through the current release, so a C or C++ product on that machine builds with:

```bash
g++ app.cpp -lanet_client
```

## Update and roll back

Install a newer release; it returns to the old one if the new one does not start:

```bash
sudo anet update <release folder>
```

Go back one release:

```bash
sudo anet update rollback
```

## Releases

`engine/scripts/release.sh` builds and signs an engine release on the build machine (specs/0054).
