/** `connect()` and the client (specs/0056, NODE-1 to NODE-5, NODE-7). */
import { createRequire } from "node:module";
import type { OpenAI } from "openai";
import { AnetError } from "./errors.ts";
import * as routes from "./routes.ts";
import {
  BASE_URL,
  type Connection,
  type Credentials,
  DEFAULT_TIMEOUTS,
  PLACEHOLDER_KEY,
  type Timeouts,
  openConnection,
  resolveSocket,
} from "./transport.ts";
import type {
  Action,
  ActionOptions,
  Decision,
  Explanation,
  JsonObject,
  RerankOptions,
  Reranked,
  TypedDecision,
} from "./types.ts";

export interface ConnectOptions {
  /** The service's socket or pipe; else `$ANET_SOCKET`, else this account's personal site where one is running, else the platform's default. */
  socket?: string;
  timeouts?: Partial<Timeouts>;
}

const require = createRequire(import.meta.url);

function openaiPackage(): typeof import("openai") {
  try {
    return require("openai") as typeof import("openai");
  } catch (error) {
    throw new Error("client.openai() needs the openai package: npm install openai", { cause: error });
  }
}

function describe(error: unknown): string {
  const cause = error instanceof Error && error.cause instanceof Error ? error.cause : error;
  return cause instanceof Error ? cause.message : String(cause);
}

/**
 * One connection to the local service.
 *
 * Without `login`, the service knows the caller by its operating-system
 * account, which the site binds to a program. After `login`, every request
 * through this client, the OpenAI client it hands out included, is the
 * person's. Requests on one client take turns on its connection; open more
 * clients for parallel calls.
 */
export class Client {
  readonly socket: string;
  readonly timeouts: Timeouts;
  readonly #credentials: Credentials = { token: null };
  readonly #connection: Connection;

  constructor(options: ConnectOptions = {}) {
    this.socket = resolveSocket(options.socket);
    this.timeouts = { ...DEFAULT_TIMEOUTS, ...options.timeouts };
    this.#connection = openConnection(this.socket, this.#credentials, this.timeouts);
  }

  /** The `fetch` over the socket or pipe, for other HTTP clients; it sends this client's credentials. */
  get fetch(): typeof globalThis.fetch {
    return this.#connection.fetch;
  }

  async #send<T>(call: routes.Call<T>): Promise<T> {
    const init: RequestInit = { method: call.method };
    if (call.body !== null) {
      init.headers = { "content-type": "application/json" };
      init.body = JSON.stringify(call.body);
    }
    let response: Response;
    try {
      response = await this.fetch(`${BASE_URL}${call.path}`, init);
    } catch (error) {
      if (error instanceof Error && error.cause instanceof AnetError) {
        throw error.cause;
      }
      throw new AnetError(null, null, `could not reach the service at ${this.socket}: ${describe(error)}`, {
        cause: error,
      });
    }
    return routes.answer(call, response);
  }

  async login(name: string, password: string): Promise<void> {
    this.#credentials.token = await this.#send(routes.login(name, password));
  }

  /** Ends the person's session; the token is forgotten whatever the service answers. */
  async logout(): Promise<void> {
    try {
      await this.#send(routes.logout());
    } finally {
      this.#credentials.token = null;
    }
  }

  /** The official OpenAI client over this connection, retries off. */
  openai(): OpenAI {
    const { OpenAI } = openaiPackage();
    return new OpenAI({
      baseURL: `${BASE_URL}/v1`,
      apiKey: PLACEHOLDER_KEY,
      adminAPIKey: null,
      organization: null,
      project: null,
      fetch: this.fetch,
      maxRetries: 0,
      timeout: this.timeouts.requestMs,
    });
  }

  models(): Promise<JsonObject[]> {
    return this.#send(routes.models());
  }

  loadModel(name: string): Promise<JsonObject> {
    return this.#send(routes.loadModel(name));
  }

  unloadModel(name: string): Promise<JsonObject> {
    return this.#send(routes.unloadModel(name));
  }

  status(): Promise<JsonObject> {
    return this.#send(routes.status());
  }

  /** Each document's score against the query, best first (specs/0149). */
  rerank(query: string, documents: string[], options?: RerankOptions): Promise<Reranked> {
    return this.#send(routes.rerank(query, documents, options));
  }

  tasks(): Promise<JsonObject[]> {
    return this.#send(routes.tasks());
  }

  loadTask(task: string): Promise<JsonObject> {
    return this.#send(routes.loadTask(task));
  }

  unloadTask(task: string): Promise<JsonObject> {
    return this.#send(routes.unloadTask(task));
  }

  decide(task: string, item: JsonObject): Promise<Decision> {
    return this.#send(routes.decide(task, item));
  }

  /** Waits until the explanation is written or has failed. */
  explanation(task: string, decisionId: string): Promise<Explanation> {
    return this.#send(routes.explanation(task, decisionId));
  }

  /** A person's action on a decision: confirm, dismiss or reassign. */
  async act(task: string, decisionId: string, action: Action, options?: ActionOptions): Promise<void> {
    await this.#send(routes.act(task, decisionId, action, options));
  }

  records(range?: routes.RecordRange): Promise<JsonObject> {
    return this.#send(routes.records(range));
  }

  typedModels(): Promise<JsonObject[]> {
    return this.#send(routes.typedModels());
  }

  loadTyped(name: string): Promise<JsonObject> {
    return this.#send(routes.loadTyped(name));
  }

  unloadTyped(name: string): Promise<JsonObject> {
    return this.#send(routes.unloadTyped(name));
  }

  decideTyped(model: string, state: unknown, questions: Record<string, JsonObject>): Promise<TypedDecision> {
    return this.#send(routes.decideTyped(model, state, questions));
  }

  async actTyped(model: string, decisionId: string, action: Action, options?: ActionOptions): Promise<void> {
    await this.#send(routes.actTyped(model, decisionId, action, options));
  }

  /** Closes the connection, which ends a logged-in person's session. */
  async close(): Promise<void> {
    await this.#connection.agent.close();
  }

  async [Symbol.asyncDispose](): Promise<void> {
    await this.close();
  }
}

/**
 * A client of the local service at `socket`, else `$ANET_SOCKET`, else this
 * account's personal site where one is running, else the platform's default
 * socket or pipe.
 */
export function connect(options: ConnectOptions = {}): Client {
  return new Client(options);
}
