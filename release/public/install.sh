#!/usr/bin/env bash
# Installs a signed anet preview release on Linux x86-64 or on a Mac with an
# Apple chip (specs/0079 PUB-7, PUB-12, PUB-17; specs/0147 TWI-9; specs/0181
# OPR-13, OPR-14; specs/0187).
#
#   install.sh [--release <n>] [--enterprise] [--no-provenance] [--no-shell-changes]
#   install.sh --archive <anet-<n>-<linux-x86_64|macos-aarch64>.tar.gz> [--bundle <its .sigstore.json> --trusted-root <file>]
#
# By default anet is installed for this account, with no administrator
# rights: `anet pull <model>` then sets up a personal site and starts it. So
# that `anet` is found, one line goes into the shell's start-up file and, when
# a person typed the install, a new shell opens in the same window;
# --no-shell-changes does neither and prints the lines instead.
# --enterprise installs it on Linux as the system service for a site (or
# updates the installed one).
# Downloads the archive for this machine from the public release page and
# checks its SHA-256, its Ed25519 signature by Antinet's release workflow
# (with ssh-keygen, which the system already has) and, where cosign is
# installed and always for --enterprise, its Sigstore provenance; then
# checks that the engine carries the release key pinned below.
#
# --archive installs from files carried in, for a site with no network.

# The whole install runs in this subshell, so a shell opened after it has the
# umask and the variables of the person who typed the install, not the
# script's. It ends with 3 when that shell is to be opened.
(
set -euo pipefail
# Ubuntu's umask leaves new folders open to the account's group, and no site
# opens under such a folder (specs/0164).
umask 022

# Written by the release workflow from the key compiled into the release.
pinned_release_key=""
# Written by the release workflow: the public key whose signatures, beside
# each archive as <archive>.sig, show the workflow made it.
pinned_installer_key=""

public_repository="antinet-ai/anet"
public_repository_page="https://github.com/antinet-ai/anet"
source_repository="antinet-ai/anet"
source_repository_page="https://github.com/antinet-ai/anet"

usage() {
    sed -n '2,/^$/p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
}
fail() {
    echo "install.sh: $*" >&2
    exit 1
}

# The lines that put anet's folder on PATH: `path_line` in this terminal, and
# `start_up_line` in every shell that reads it and does not have the folder.
posix_path_line='export PATH="$HOME/.local/bin:$PATH"'
posix_start_up_line='case ":$PATH:" in *":$HOME/.local/bin:"*) ;; *) export PATH="$HOME/.local/bin:$PATH" ;; esac'
fish_line='contains -- "$HOME/.local/bin" $PATH; or set -gx PATH "$HOME/.local/bin" $PATH'

# Sets `path_line`, `start_up_line` and `start_up_file` for the shell $SHELL
# names. Fails for a shell that is none of the three or cannot be started,
# with the lines most other shells read.
find_start_up_file() {
    path_line="$posix_path_line" start_up_line="$posix_start_up_line" start_up_file="$HOME/.profile"
    [[ "${SHELL:-}" = /* ]] && [ -f "$SHELL" ] && [ -x "$SHELL" ] || return 1
    case "${SHELL##*/}" in
        bash)
            start_up_file="$HOME/.bashrc"
            if [ "$platform" = macos-aarch64 ]; then
                # Terminal on a Mac opens login shells, and bash reads only
                # the first of these files there.
                start_up_file="$HOME/.bash_profile"
                local file
                for file in .bash_profile .bash_login .profile; do
                    if [ -e "$HOME/$file" ]; then start_up_file="$HOME/$file"; break; fi
                done
            fi
            ;;
        zsh)
            # ZDOTDIR is often set in ~/.zshenv without being exported, so
            # only zsh knows it. What ~/.zshenv prints comes before the answer.
            local folder
            folder="$("$SHELL" -c 'print -r -- "${ZDOTDIR:-$HOME}"' </dev/null 2>/dev/null | tail -n 1)" || return 1
            [[ "$folder" = /* ]] || return 1
            start_up_file="$folder/.zshrc"
            ;;
        fish)
            path_line="$fish_line" start_up_line="$fish_line"
            start_up_file="${XDG_CONFIG_HOME:-$HOME/.config}/fish/conf.d/anet.fish"
            ;;
        *) return 1 ;;
    esac
}

# Appends `start_up_line` to `start_up_file` unless the file holds it.
add_start_up_line() {
    local separator=""
    if [ -e "$start_up_file" ]; then
        [ -f "$start_up_file" ] && [ -r "$start_up_file" ] && [ -w "$start_up_file" ] || return 1
        if grep -qxF -- "$start_up_line" "$start_up_file"; then return 0; fi
        [ -z "$(tail -c 1 "$start_up_file")" ] || separator=$'\n'
    elif [ "${SHELL##*/}" = fish ]; then
        mkdir -p "$(dirname "$start_up_file")" 2>/dev/null || return 1
    fi
    { printf '%s%s\n' "$separator" "$start_up_line" >>"$start_up_file"; } 2>/dev/null || return 1
    echo "install.sh: added one line to $start_up_file, so that new terminals find anet" >&2
}

# Whether a person typed this install at a prompt. An interactive shell gives
# each command a process group of its own and the foreground; a script keeps
# its commands in its own group. sudo, ssh and expect do as the shell does,
# so the parent must also be a shell. Whatever cannot be read counts as no.
typed_in_a_terminal() {
    [ -t 1 ] && [ -t 2 ] || return 1
    local facts parent own_group parent_group foreground_group
    # Counted from the last ")", since a process name can hold spaces and
    # brackets: state, parent, group, session, terminal, foreground group.
    facts="$(cat "/proc/$$/stat" 2>/dev/null)" || return 1
    read -r _ parent own_group _ _ foreground_group _ <<<"${facts##*)}" || return 1
    facts="$(cat "/proc/$parent/stat" 2>/dev/null)" || return 1
    read -r _ _ parent_group _ <<<"${facts##*)}" || return 1
    [ -n "$own_group" ] && [ -n "$parent_group" ] || return 1
    case "$(cat "/proc/$parent/comm" 2>/dev/null)" in bash | zsh | fish) ;; *) return 1 ;; esac
    [ "$own_group" != "$parent_group" ] && [ "$own_group" = "$foreground_group" ]
}

# Makes `anet` a command the person can type, here and in later terminals.
make_anet_found() {
    case ":$PATH:" in *":$HOME/.local/bin:"*) return 0 ;; esac
    if ! find_start_up_file || [ "$shell_changes" = no ] || ! add_start_up_line; then
        echo "install.sh: to use anet in this terminal, run: $path_line" >&2
        echo "install.sh: to use it in new terminals, add this line to $start_up_file: $start_up_line" >&2
    elif typed_in_a_terminal; then
        opens_shell=yes
        echo "install.sh: this is now a new shell; anet works in it and in every new terminal, and \`exit\` goes back to the old shell, which does not find anet" >&2
    else
        echo "install.sh: to use anet in this terminal, run: $path_line" >&2
    fi
}

# The smaller of $1 bytes and the limits on this process's cgroup v2 group and
# the groups above it, which the engine follows too (specs/0193). What cannot
# be read is no limit here, since only a suggestion depends on it.
within_memory_limits() {
    local smallest="$1" group file limit
    group="$(cat /proc/self/cgroup 2>/dev/null | sed -n 's/^0:://p')" || group=""
    case "$group/" in */../*) echo "$smallest"; return ;; esac
    group="${group%/}"
    while :; do
        for file in memory.max memory.high; do
            limit="$(cat "/sys/fs/cgroup$group/$file" 2>/dev/null)" || continue
            case "$limit" in '' | *[!0-9]*) continue ;; esac
            if [ "$limit" -lt "$smallest" ]; then smallest="$limit"; fi
        done
        [ -n "$group" ] || break
        group="${group%/*}"
    done
    echo "$smallest"
}

# A model that fits this machine: gpt-oss:20b is refused with the 12 GiB the
# engine takes of 16 GiB (specs/0161), and a machine sold with 24 GB reports
# a little less.
suggested_model() {
    local memory pages page_bytes
    if [ "$platform" = macos-aarch64 ]; then
        memory="$(sysctl -n hw.memsize)"
    else
        pages="$(getconf _PHYS_PAGES)" page_bytes="$(getconf PAGE_SIZE)"
        memory="$(within_memory_limits $((pages * page_bytes)))"
    fi
    if [ "$memory" -ge $((22 * 1024 * 1024 * 1024)) ]; then echo gpt-oss:20b; else echo qwen3:4b; fi
}

release="" archive="" bundle="" trusted_root="" check_provenance=yes variant="" enterprise=no shell_changes=yes opens_shell=no
while [ $# -gt 0 ]; do
    case "$1" in
        --release) release="${2:?--release needs a value}"; shift 2 ;;
        --variant) variant="${2:?--variant needs a value}"; shift 2 ;;
        --archive) archive="${2:?--archive needs a value}"; shift 2 ;;
        --bundle) bundle="${2:?--bundle needs a value}"; shift 2 ;;
        --trusted-root) trusted_root="${2:?--trusted-root needs a value}"; shift 2 ;;
        --no-provenance) check_provenance=no; shift ;;
        --enterprise) enterprise=yes; shift ;;
        --no-shell-changes) shell_changes=no; shift ;;
        -h | --help) usage ;;
        *) echo "install.sh: unknown argument $1" >&2; usage ;;
    esac
done

[ -n "$pinned_release_key" ] && [ -n "$pinned_installer_key" ] ||
    fail "this copy carries no release keys; download install.sh from a release page of $public_repository_page"

case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) platform=linux-x86_64 ;;
    Darwin-arm64) platform=macos-aarch64 ;;
    *) fail "there is no anet release for $(uname -s) $(uname -m); there is one for Linux x86-64 and one for Macs with Apple chips" ;;
esac

case "$platform:$variant" in
    *:) variant_suffix="" ;;
    *) fail "there is no $variant release; there is one for Linux x86-64 and one for Macs with Apple chips, without variants" ;;
esac
name_tail="$platform$variant_suffix"

sha256_of() {
    if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

# The engine loads these at start; a missing one would only show as a
# service that does not start.
library_is_installed() {
    local known=""
    if command -v ldconfig >/dev/null; then known="$(ldconfig -p 2>/dev/null)" || known=""; fi
    [[ "$known" != *"$1"* ]] || return 0
    for folder in /lib /lib64 /usr/lib /usr/lib64 /usr/lib/x86_64-linux-gnu /usr/lib/aarch64-linux-gnu; do
        [ -e "$folder/$1" ] && return 0
    done
    return 1
}
if [ "${platform%%-*}" = linux ]; then
    glibc="$(getconf GNU_LIBC_VERSION 2>/dev/null | sed -n 's/^glibc //p')"
    [ -n "$glibc" ] || fail "this Linux has no glibc; the releases need glibc 2.34 or later"
    [ "$(printf '%s\n2.34\n' "$glibc" | sort -V | head -n 1)" = 2.34 ] ||
        fail "this Linux has glibc $glibc; the releases need 2.34 or later (RHEL 9, Debian 12, Ubuntu 22.04 and later)"
    missing=""
    library_is_installed libgomp.so.1 || missing="$missing libgomp.so.1 (Debian and Ubuntu: libgomp1; Fedora and RHEL: libgomp)"
    library_is_installed libvulkan.so.1 || missing="$missing libvulkan.so.1 (Debian and Ubuntu: libvulkan1; Fedora and RHEL: vulkan-loader)"
    if [ -n "$variant" ]; then
        library_is_installed libcuda.so.1 || missing="$missing libcuda.so.1 (NVIDIA's driver, or JetPack on a Jetson)"
    fi
    [ -z "$missing" ] || fail "install these libraries first:$missing"
fi

if [ "$platform" = macos-aarch64 ]; then
    [ "$enterprise" = no ] || fail "--enterprise installs the system service, which exists on Linux only"
    macos="$(sw_vers -productVersion)"
    [ "${macos%%.*}" -ge 15 ] || fail "this Mac has macOS $macos; the releases need macOS 15 or later"
fi

work="$(mktemp -d)"
end_install() {
    local code=$?
    rm -rf "$work"
    if [ "$code" = 0 ] && [ "$opens_shell" = yes ]; then exit 3; fi
    # A command that failed with 3 of its own must not open a shell.
    if [ "$code" = 3 ]; then exit 1; fi
    exit "$code"
}
trap end_install EXIT

if [ -n "$archive" ]; then
    [ -f "$archive" ] || fail "$archive is not a file"
    file_name="$(basename "$archive")"
    pattern="^anet-([1-9][0-9]*)-$name_tail\\.tar\\.gz$"
    [[ "$file_name" =~ $pattern ]] || fail "$file_name is not an anet archive for $name_tail"
    release="${BASH_REMATCH[1]}"
    [ -f "$archive.sha256" ] || fail "$archive.sha256 is missing; carry it in with the archive"
    [ -f "$archive.sig" ] || fail "$archive.sig is missing; carry it in with the archive"
    cp "$archive" "$archive.sha256" "$archive.sig" "$work/"
    if [ -n "$bundle" ] || [ -n "$trusted_root" ]; then
        [ -n "$bundle" ] && [ -f "$bundle" ] || fail "--trusted-root needs --bundle <$file_name.sigstore.json>"
        [ -n "$trusted_root" ] && [ -f "$trusted_root" ] || fail "--bundle needs --trusted-root <Sigstore's trusted_root.json>"
    fi
else
    command -v curl >/dev/null || fail "curl is needed to download the release"
    if [ -z "$release" ]; then
        latest="$(curl -fsSL "https://api.github.com/repos/$public_repository/releases?per_page=1")" ||
            fail "cannot reach the release page of $public_repository"
        release="$(printf '%s' "$latest" | sed -n 's/.*"tag_name": *"release-\([0-9][0-9]*\)".*/\1/p' | head -n 1)"
        [ -n "$release" ] || fail "no release found on $public_repository"
    fi
    case "$release" in '' | *[!0-9]* | 0*) fail "--release must be a positive whole number, not $release" ;; esac
    file_name="anet-$release-$name_tail.tar.gz"
    base="$public_repository_page/releases/download/release-$release"
    for file in "$file_name" "$file_name.sha256" "$file_name.sig" "$file_name.sigstore.json"; do
        curl -fsSL -o "$work/$file" "$base/$file" || fail "cannot download $base/$file"
    done
    bundle="$work/$file_name.sigstore.json"
fi

expected="$(cut -d' ' -f1 "$work/$file_name.sha256")"
[ "$(sha256_of "$work/$file_name")" = "$expected" ] || fail "$file_name does not match its SHA-256; do not install it"

# The workflow's Ed25519 signature, checked with ssh-keygen (OpenSSH 8.1
# or later, on every supported system), so no tool needs installing.
if [ "$check_provenance" = yes ]; then
    command -v ssh-keygen >/dev/null || fail "ssh-keygen (OpenSSH) is needed to check the signature of $file_name"
    printf 'anet-release %s\n' "$pinned_installer_key" >"$work/allowed_signers"
    ssh-keygen -Y verify -f "$work/allowed_signers" -I anet-release -n anet-release \
        -s "$work/$file_name.sig" <"$work/$file_name" >/dev/null 2>&1 ||
        fail "$file_name was not signed by Antinet's release workflow; do not install it"
    echo "install.sh: $file_name carries the release workflow's signature" >&2
fi

# The signing certificate must name the release workflow of the source
# repository at this release's own tag. Always checked for an enterprise
# install; for one for this account, also wherever cosign is installed and
# the bundle is at hand (downloaded, or carried in with --bundle).
workflow_identity="$source_repository_page/.github/workflows/release.yml@refs/tags/release-$release"
bundle_at_hand=no
{ [ -z "$archive" ] || [ -n "$bundle" ]; } && bundle_at_hand=yes
if [ "$check_provenance" = yes ] && { [ "$enterprise" = yes ] || { command -v cosign >/dev/null && [ "$bundle_at_hand" = yes ]; }; }; then
    command -v cosign >/dev/null || fail "an enterprise install also checks $file_name's Sigstore provenance with cosign (https://docs.sigstore.dev/cosign/system_config/installation/). Check it by hand with
  cosign verify-blob $file_name --bundle $file_name.sigstore.json --certificate-identity $workflow_identity --certificate-oidc-issuer https://token.actions.githubusercontent.com
or run install.sh with --no-provenance to install it unchecked"
    [ -n "$bundle" ] || bundle="$work/$file_name.sigstore.json"
    [ -f "$bundle" ] || fail "an offline enterprise install needs --bundle <$file_name.sigstore.json> and --trusted-root"
    verify=(cosign verify-blob "$work/$file_name" --bundle "$bundle"
        --certificate-identity "$workflow_identity"
        --certificate-oidc-issuer https://token.actions.githubusercontent.com)
    [ -n "$trusted_root" ] && verify+=(--trusted-root "$trusted_root")
    "${verify[@]}" >/dev/null 2>&1 || fail "$file_name was not signed by $source_repository's release workflow for release $release; do not install it"
    echo "install.sh: $file_name was signed by $source_repository's release workflow for release $release" >&2
elif [ "$check_provenance" = no ]; then
    echo "install.sh: UNCHECKED INSTALL: the signatures of $file_name were not checked" >&2
fi

# The archive must hold exactly one folder of plain relative paths.
# The list is read whole first: `grep -q` stops at the first match, which ends
# tar with an error, and with pipefail the match would then count as none.
paths="$(tar -tzf "$work/$file_name")" || fail "$file_name cannot be read"
top_level="$(cut -d/ -f1 <<<"$paths" | sort -u)"
[ "$top_level" = "anet-$release-$name_tail" ] || fail "$file_name does not hold only anet-$release-$name_tail/"
if grep -qE '(^/|(^|/)\.\.(/|$))' <<<"$paths"; then fail "$file_name holds a path outside its folder"; fi
tar -C "$work" -xzf "$work/$file_name"
folder="$work/anet-$release-$name_tail"

# `anet version` run from the folder checks every file against the release
# key compiled into it (specs/0054 REL-3 and REL-10).
printed="$("$folder/anet" version)" || fail "the release does not verify: $printed"
printf '%s\n' "$printed" | grep -qx "release $release (.*)" || fail "the folder is not release $release: $printed"
printf '%s\n' "$printed" | grep -qxF "release key $pinned_release_key" ||
    fail "the release carries another release key than the one this script pins: $printed"

if [ "$enterprise" = no ]; then
    releases="$HOME/.local/share/anet/releases"
    mkdir -p "$releases" "$HOME/.local/bin"
    if [ -e "$releases/$release" ]; then
        # Already installed, so this goes back or forward to it (specs/0166).
        installed="$("$releases/$release/anet" version 2>&1)" && [ "$installed" = "$printed" ] ||
            fail "$releases/$release exists and is not the release in $file_name; remove that folder and run this again: $installed"
    else
        mv "$folder" "$releases/$release"
    fi
    # `ln -n` replaces the link itself; `mv` onto a link to a folder would put
    # the new link inside the release it points at, and that release would
    # then fail its own check (found updating release 9 to 10, 2026-12-20).
    ln -sfn "$releases/$release" "$HOME/.local/share/anet/current"
    ln -sfn "$HOME/.local/share/anet/current/anet" "$HOME/.local/bin/anet"
    "$HOME/.local/bin/anet" version
    model="$(suggested_model)"
    make_anet_found
    echo "install.sh: anet release $release is installed for this account; get a model and chat with it: anet pull $model, then anet chat $model" >&2
    exit 0
fi

as_root=()
[ "$(id -u)" = 0 ] || as_root=(sudo)
if [ -e /opt/anet/current ]; then
    # The installed engine checks the new release with its own key (REL-6).
    "${as_root[@]}" /opt/anet/current/anet update "$folder"
else
    "${as_root[@]}" "$folder/anet" service install
fi
echo "install.sh: anet release $release is installed and running" >&2
)
# Only the exit code of the subshell is read here, because any variable set
# would reach the new shell. Its input is the terminal the messages went to:
# the script's own is the pipe from curl, and /dev/tty would hide the
# terminal's name from programs that ask for it.
case $? in
    3) PATH="$HOME/.local/bin:$PATH" exec "$SHELL" -i <&1 ;;
    *) exit ;;
esac
