/**
 * The socket or named pipe under `fetch` (specs/0056, NODE-1, NODE-2, NODE-10).
 *
 * Each client holds one connection that the client never closes for being
 * idle, because the service binds a person's session to the connection that
 * logged in. The fetch also owns the credentials: it strips whatever
 * `authorization` or `x-api-key` a caller such as the OpenAI client adds, and
 * sends the logged-in person's token, or nothing, so the service knows a
 * program by its account. When that connection closes, the session ends with
 * it: the next connection drops the token and its request fails as
 * `session_ended` (specs/0144, LCF-17), rather than carry a dead token or run
 * as the program.
 */
import { Agent, Headers, buildConnector, fetch as undiciFetch } from "undici";
import { AnetError } from "./errors.ts";

export const UNIX_SOCKET = "/var/run/anet/anet.sock";
export const WINDOWS_PIPE = "\\\\.\\pipe\\anet";
export const BASE_URL = "http://anet";
// The OpenAI client refuses to start without a key; this one never leaves
// the process, because the fetch removes it from every request.
export const PLACEHOLDER_KEY = "anet";

// undici refuses an infinite keep-alive, and a Node timer longer than
// 2^31 - 1 ms overflows and fires at once.
const LONGEST_TIMER_MS = 2_147_483_647;

export interface Timeouts {
  /** How long a request may wait for its answer and for each part of its body. */
  requestMs: number;
  /** How long opening the socket or pipe may take. */
  connectMs: number;
}

/** Generation and blocking explanations can take minutes on the CPU floor; connecting never should. */
export const DEFAULT_TIMEOUTS: Timeouts = { requestMs: 600_000, connectMs: 10_000 };

/** `socket`, else `$ANET_SOCKET`, else the platform's default. */
export function resolveSocket(socket?: string): string {
  if (socket) {
    return socket;
  }
  const fromEnvironment = process.env["ANET_SOCKET"];
  if (fromEnvironment) {
    return fromEnvironment;
  }
  return process.platform === "win32" ? WINDOWS_PIPE : UNIX_SOCKET;
}

/** The token of the person logged in on this client's connection. */
export interface Credentials {
  token: string | null;
}

export const SESSION_ENDED = "session_ended";

/**
 * Called as a connection opens: a token belongs to an earlier one, whose
 * close ended the person's session, so it is dropped and the request that
 * asked for the connection is refused.
 */
export function endSessionForNewConnection(credentials: Credentials): AnetError | null {
  if (credentials.token === null) {
    return null;
  }
  credentials.token = null;
  return new AnetError(
    null,
    SESSION_ENDED,
    "the connection that held the logged-in session closed, and the session ended with it; log in again",
  );
}

export function authorise(headers: Headers, credentials: Credentials): void {
  headers.delete("authorization");
  headers.delete("x-api-key");
  if (credentials.token !== null) {
    headers.set("authorization", `Bearer ${credentials.token}`);
  }
}

/** A connection of one client: its `fetch`, and the agent that holds the one socket. */
export interface Connection {
  fetch: typeof globalThis.fetch;
  agent: Agent;
}

export function openConnection(socket: string, credentials: Credentials, timeouts: Timeouts): Connection {
  const openSocket = buildConnector({ socketPath: socket, timeout: timeouts.connectMs });
  const agent = new Agent({
    connections: 1,
    connect: (options, callback) => {
      const ended = endSessionForNewConnection(credentials);
      if (ended !== null) {
        callback(ended, null);
        return;
      }
      openSocket(options, callback);
    },
    headersTimeout: timeouts.requestMs,
    bodyTimeout: timeouts.requestMs,
    keepAliveTimeout: LONGEST_TIMER_MS,
    keepAliveMaxTimeout: LONGEST_TIMER_MS,
  });
  const fetch = async (input: string | URL | Request, init?: RequestInit): Promise<Response> => {
    if (typeof input !== "string" && !(input instanceof URL)) {
      // A Request carries headers of its own that would pass the credential check unseen.
      throw new TypeError("the anet fetch takes a URL and its options, not a Request");
    }
    const headers = new Headers(init?.headers as ConstructorParameters<typeof Headers>[0]);
    authorise(headers, credentials);
    const options = { ...init, headers, dispatcher: agent } as Parameters<typeof undiciFetch>[1];
    // undici's Response is the same implementation as Node's own; only their
    // type declarations differ.
    return (await undiciFetch(input, options)) as unknown as Response;
  };
  return { fetch, agent };
}
