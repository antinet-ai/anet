#!/usr/bin/env bash
# Installs a signed anet preview release (specs/0079 PUB-7, PUB-12, PUB-17;
# specs/0147 TWI-9).
#
#   install.sh [--release <n>] [--variant <cuda|cuda-jetpack6>] [--enterprise] [--no-provenance]
#   install.sh --archive <anet-<n>-<platform>[-<variant>].tar.gz> [--bundle <its .sigstore.json> --trusted-root <file>]
#
# By default anet is installed for this account, with no administrator
# rights: `anet run <model>` then sets up a personal site and starts it.
# --enterprise installs it on Linux as the system service for a site (or
# updates the installed one).
# --variant installs the build with NVIDIA's CUDA backend on Linux (specs/0106): cuda for NVIDIA
# GPUs with a driver for CUDA 13.0 or later and Jetson on JetPack 7.2, cuda-jetpack6 for Jetson Orin
# on JetPack 6. Later updates stay on the variant installed.
# Downloads the archive for this machine from the public release page and
# checks its SHA-256, its Ed25519 signature by Antinet's release workflow
# (with ssh-keygen, which the system already has) and, where cosign is
# installed and always for --enterprise, its Sigstore provenance; then
# checks that the engine carries the release key pinned below.
#
# --archive installs from files carried in, for a site with no network.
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
    sed -n '2,23p' "$0" | sed 's/^# \{0,1\}//' >&2
    exit 2
}
fail() {
    echo "install.sh: $*" >&2
    exit 1
}

# Says how `anet` is found: this terminal needs it once, and later ones read
# it from the shell's own start-up file.
explain_path() {
    local line="export PATH=\"\$HOME/.local/bin:\$PATH\"" profile
    case "${SHELL:-}" in
        */zsh) profile=.zprofile ;;
        */bash) [ -e "$HOME/.bash_profile" ] && profile=.bash_profile || profile=.profile ;;
        *) profile=.profile ;;
    esac
    if grep -qs '\.local/bin' "$HOME/$profile"; then
        echo "install.sh: ~/$profile adds anet's folder to PATH from your next login on; to use anet in this terminal, run: $line" >&2
    else
        echo "install.sh: to use anet, add its folder to PATH by running: echo '$line' >> ~/$profile && . ~/$profile" >&2
    fi
}

release="" archive="" bundle="" trusted_root="" check_provenance=yes variant="" enterprise=no
while [ $# -gt 0 ]; do
    case "$1" in
        --release) release="${2:?--release needs a value}"; shift 2 ;;
        --variant) variant="${2:?--variant needs a value}"; shift 2 ;;
        --archive) archive="${2:?--archive needs a value}"; shift 2 ;;
        --bundle) bundle="${2:?--bundle needs a value}"; shift 2 ;;
        --trusted-root) trusted_root="${2:?--trusted-root needs a value}"; shift 2 ;;
        --no-provenance) check_provenance=no; shift ;;
        --enterprise) enterprise=yes; shift ;;
        -h | --help) usage ;;
        *) echo "install.sh: unknown argument $1" >&2; usage ;;
    esac
done

[ -n "$pinned_release_key" ] && [ -n "$pinned_installer_key" ] ||
    fail "this copy carries no release keys; download install.sh from a release page of $public_repository_page"

case "$(uname -s)-$(uname -m)" in
    Linux-x86_64) platform=linux-x86_64 ;;
    Linux-aarch64 | Linux-arm64) platform=linux-aarch64 ;;
    Darwin-arm64) platform=macos-aarch64 ;;
    *) fail "there is no anet release for $(uname -s) $(uname -m); the previews are for Linux x86-64 and arm64 and macOS on Apple silicon" ;;
esac

case "$platform:$variant" in
    *:) variant_suffix="" ;;
    linux-x86_64:cuda | linux-aarch64:cuda | linux-aarch64:cuda-jetpack6) variant_suffix="-$variant" ;;
    *) fail "there is no $variant release for $platform; the CUDA builds are cuda (Linux x86-64 and arm64) and cuda-jetpack6 (Linux arm64)" ;;
esac
name_tail="$platform$variant_suffix"

sha256_of() {
    if command -v sha256sum >/dev/null; then sha256sum "$1" | cut -d' ' -f1; else shasum -a 256 "$1" | cut -d' ' -f1; fi
}

# The engine loads these at start; a missing one would only show as a
# service that does not start.
library_is_installed() {
    if command -v ldconfig >/dev/null && ldconfig -p 2>/dev/null | grep -q "$1"; then return 0; fi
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

work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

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
top_level="$(tar -tzf "$work/$file_name" | cut -d/ -f1 | sort -u)"
[ "$top_level" = "anet-$release-$name_tail" ] || fail "$file_name does not hold only anet-$release-$name_tail/"
tar -tzf "$work/$file_name" | grep -qE '(^/|(^|/)\.\.(/|$))' && fail "$file_name holds a path outside its folder"
tar -C "$work" -xzf "$work/$file_name"
folder="$work/anet-$release-$name_tail"

# `anet version` run from the folder checks every file against the release
# key compiled into it (specs/0054 REL-3 and REL-10).
printed="$("$folder/anet" version)" || fail "the release does not verify: $printed"
printf '%s\n' "$printed" | grep -qx "release $release (.*)" || fail "the folder is not release $release: $printed"
printf '%s\n' "$printed" | grep -qxF "release key $pinned_release_key" ||
    fail "the release carries another release key than the one this script pins: $printed"

if [ "$platform" = macos-aarch64 ] || [ "$enterprise" = no ]; then
    [ "$enterprise" = no ] || fail "--enterprise installs the system service, which exists on Linux only"
    releases="$HOME/.local/share/anet/releases"
    mkdir -p "$releases" "$HOME/.local/bin"
    if [ -e "$releases/$release" ]; then
        # Already installed, so this goes back or forward to it (specs/0165).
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
    case ":$PATH:" in
        *":$HOME/.local/bin:"*) ;;
        *) explain_path ;;
    esac
    echo "install.sh: anet release $release is installed for this account; chat with a model with: anet run qwen3:4b" >&2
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
