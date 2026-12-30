/**
 * How the SDK finds a personal site's pipe on Windows (specs/0151, QIN-8 to
 * QIN-10): the site's service leaves the pipe's name in a file in the site's
 * home, because the name itself holds the account's SID. Nothing here depends
 * on Windows, so the rules are tested on every platform.
 */
import { closeSync, openSync, readSync, statSync } from "node:fs";
import { isAbsolute, join, parse } from "node:path";
import { AntinetError } from "./errors.ts";

export const PIPE_NAME_FILE = "anet.pipe";
// Windows limits a pipe's whole name to 256 characters, which fit in this
// many bytes in any script.
const LONGEST_FILE = 1024;
const LOCAL_PIPE_PREFIX = "\\\\.\\pipe\\";
const NOT_IN_A_NAME = /[\\/\p{Cc}]/u;

/**
 * The pipe named in the personal site's home, which is `anet\site` under
 * `localAppData`, or `.anet` under `userProfile` where only that one exists;
 * null when no service has started there.
 */
export function personalPipe(localAppData: string | undefined, userProfile: string | undefined): string | null {
  const current = under(localAppData, "anet", "site");
  const older = under(userProfile, ".anet");
  if (older !== null && isFolder(older) && !(current !== null && isFolder(current))) {
    return readPipeName(older);
  }
  return current === null ? null : readPipeName(current);
}

export function isFolder(path: string): boolean {
  return statSync(path, { throwIfNoEntry: false })?.isDirectory() ?? false;
}

function under(folder: string | undefined, ...parts: string[]): string | null {
  if (!folder || !isAbsolute(folder)) {
    return null;
  }
  // Node calls `\\data` absolute, but it is on whichever drive the program
  // happens to use.
  if (process.platform === "win32" && parse(folder).root.length === 1) {
    return null;
  }
  return join(folder, ...parts);
}

function readPipeName(siteHome: string): string | null {
  const path = join(siteHome, PIPE_NAME_FILE);
  const contents = readStart(path, LONGEST_FILE + 1);
  if (contents === null) {
    return null;
  }
  if (contents.length > LONGEST_FILE) {
    throw refusal(path, "it is longer than a pipe's name can be");
  }
  let name: string;
  try {
    name = new TextDecoder("utf-8", { fatal: true, ignoreBOM: true }).decode(contents);
  } catch (error) {
    throw refusal(path, "it is not UTF-8", error);
  }
  if (!name.toLowerCase().startsWith(LOCAL_PIPE_PREFIX)) {
    throw refusal(path, `it does not name a pipe on this machine (${LOCAL_PIPE_PREFIX}<name>)`);
  }
  const ownName = name.slice(LOCAL_PIPE_PREFIX.length);
  if (["", ".", ".."].includes(ownName) || NOT_IN_A_NAME.test(ownName)) {
    throw refusal(path, `what follows ${LOCAL_PIPE_PREFIX} is not a pipe's name`);
  }
  return name;
}

/** The first `limit` bytes of the file; null when there is no such file. */
function readStart(path: string, limit: number): Uint8Array | null {
  try {
    const file = openSync(path, "r");
    try {
      const buffer = new Uint8Array(limit);
      let length = 0;
      let read: number;
      do {
        read = readSync(file, buffer, length, limit - length, null);
        length += read;
      } while (read > 0 && length < limit);
      return buffer.subarray(0, length);
    } finally {
      closeSync(file);
    }
  } catch (error) {
    if (error instanceof Error && "code" in error && error.code === "ENOENT") {
      return null;
    }
    throw refusal(path, error instanceof Error ? error.message : String(error), error);
  }
}

function refusal(path: string, reason: string, cause?: unknown): AntinetError {
  return new AntinetError(null, null, `could not read the name of the personal site's pipe from ${path}: ${reason}`, { cause });
}
