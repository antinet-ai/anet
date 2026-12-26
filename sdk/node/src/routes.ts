/** Every route the SDK calls, once (specs/0056, Design). */
import { errorFromResponse, isObject } from "./errors.ts";
import {
  type Action,
  type ActionOptions,
  type Decision,
  type Explanation,
  type JsonObject,
  type RerankOptions,
  type Reranked,
  type TypedDecision,
  actionBody,
  readDecision,
  readExplanation,
  readReranked,
  readTypedDecision,
  rerankBody,
} from "./types.ts";

type Method = "GET" | "POST" | "PUT" | "DELETE";

export interface Call<T> {
  readonly method: Method;
  readonly path: string;
  readonly body: JsonObject | null;
  readonly read: (body: unknown) => T;
}

/** Reads the answer to a call, consuming its body so the one connection is free for the next request. */
export async function answer<T>(call: Call<T>, response: Response): Promise<T> {
  if (!response.ok) {
    throw await errorFromResponse(response);
  }
  const text = await response.text();
  return call.read(text === "" ? null : JSON.parse(text));
}

function segment(name: string): string {
  return encodeURIComponent(name);
}

function json(body: unknown): JsonObject {
  if (!isObject(body)) {
    throw new TypeError("the service answered something that is not an object");
  }
  return body;
}

function nothing(): void {}

function listed(body: unknown): JsonObject[] {
  const data = json(body)["data"];
  if (!Array.isArray(data) || !data.every(isObject)) {
    throw new TypeError("the service answered a list without its data");
  }
  return data;
}

function token(body: unknown): string {
  const value = json(body)["token"];
  if (typeof value !== "string") {
    throw new TypeError("the service answered a login without its token");
  }
  return value;
}

const call = <T>(method: Method, path: string, body: JsonObject | null, read: (body: unknown) => T): Call<T> => ({
  method,
  path,
  body,
  read,
});

export const login = (name: string, password: string) => call("POST", "/v1/login", { name, password }, token);
export const logout = () => call("POST", "/v1/logout", null, nothing);

export const models = () => call("GET", "/v1/models", null, listed);
export const loadModel = (name: string) => call("POST", "/v1/models/load", { model: name }, json);
export const unloadModel = (name: string) => call("POST", "/v1/models/unload", { model: name }, json);
export const unloadIdleModel = (name: string) =>
  call("POST", "/v1/models/unload", { model: name, only_when_idle: true }, json);
export const removeModel = (name: string) => call("DELETE", `/v1/models/${segment(name)}`, null, json);

/** One model's own limits; all four are set together. */
export interface ModelLimits {
  contextTokens: number;
  maxResponseTokens: number;
  maxMessages: number;
  maxTools: number;
}

export function judgeModelContext(name: string, contextTokens: number): Call<JsonObject> {
  if (!Number.isInteger(contextTokens) || contextTokens < 0) {
    throw new TypeError("contextTokens must be a whole number of tokens");
  }
  return call("GET", `/v1/models/${segment(name)}/limits/${contextTokens}`, null, json);
}

export const setModelLimits = (name: string, limits: ModelLimits) =>
  call(
    "PUT",
    `/v1/models/${segment(name)}/limits`,
    {
      context_tokens: limits.contextTokens,
      max_response_tokens: limits.maxResponseTokens,
      max_messages: limits.maxMessages,
      max_tools: limits.maxTools,
    },
    json,
  );
export const resetModelLimits = (name: string) => call("DELETE", `/v1/models/${segment(name)}/limits`, null, json);

export const status = () => call("GET", "/v1/status", null, json);

export const rerank = (query: string, documents: string[], options?: RerankOptions): Call<Reranked> =>
  call("POST", "/v1/rerank", rerankBody(query, documents, options), readReranked);

export const tasks = () => call("GET", "/v1/tasks", null, listed);
export const loadTask = (task: string) => call("POST", `/v1/tasks/${segment(task)}/load`, null, json);
export const unloadTask = (task: string) => call("POST", `/v1/tasks/${segment(task)}/unload`, null, json);

export const decide = (task: string, item: JsonObject): Call<Decision> =>
  call("POST", `/v1/tasks/${segment(task)}/decisions`, { case: item }, readDecision);

export const explanation = (task: string, decisionId: string): Call<Explanation> =>
  call("GET", `/v1/tasks/${segment(task)}/decisions/${segment(decisionId)}/explanation`, null, readExplanation);

export const act = (task: string, decisionId: string, action: Action, options?: ActionOptions): Call<void> =>
  call(
    "POST",
    `/v1/tasks/${segment(task)}/decisions/${segment(decisionId)}/actions`,
    actionBody(action, options),
    nothing,
  );

export interface RecordRange {
  fromSeq?: number;
  toSeq?: number;
}

export function records(range: RecordRange = {}): Call<JsonObject> {
  const query = new URLSearchParams();
  if (range.fromSeq !== undefined) {
    query.set("from_seq", String(range.fromSeq));
  }
  if (range.toSeq !== undefined) {
    query.set("to_seq", String(range.toSeq));
  }
  const suffix = query.size > 0 ? `?${query}` : "";
  return call("GET", `/v1/records${suffix}`, null, json);
}

export const typedModels = () => call("GET", "/v1/typed/models", null, listed);
export const loadTyped = (name: string) => call("POST", `/v1/typed/models/${segment(name)}/load`, null, json);
export const unloadTyped = (name: string) => call("POST", `/v1/typed/models/${segment(name)}/unload`, null, json);

export const decideTyped = (model: string, state: unknown, questions: Record<string, JsonObject>): Call<TypedDecision> =>
  call("POST", "/v1/typed/decide", { model, state, questions }, readTypedDecision);

export const actTyped = (model: string, decisionId: string, action: Action, options?: ActionOptions): Call<void> =>
  call(
    "POST",
    `/v1/typed/decisions/${segment(decisionId)}/actions`,
    { model, ...actionBody(action, options) },
    nothing,
  );

/** Who a connection answers for; left out, a new one is the caller's alone and an earlier one keeps its users. */
export type ConnectionUsers = "everyone" | string[];

export interface ConnectionOptions {
  users?: ConnectionUsers;
}

export interface ProgramConnectionOptions extends ConnectionOptions {
  /** Folders and files the program may read beside those in its command. */
  reads?: string[];
}

function connection(name: string, wanted: JsonObject, users: ConnectionUsers | undefined): Call<JsonObject> {
  if (users !== undefined) {
    wanted["users"] = users;
  }
  return call("PUT", `/v1/connections/${segment(name)}`, wanted, json);
}

export const connections = () => call("GET", "/v1/connections", null, listed);
export const connectPath = (name: string, path: string, options: ConnectionOptions = {}) =>
  connection(name, { path }, options.users);

export function connectProgram(name: string, command: string[], options: ProgramConnectionOptions = {}): Call<JsonObject> {
  const wanted: JsonObject = { command };
  if (options.reads !== undefined) {
    wanted["reads"] = options.reads;
  }
  return connection(name, wanted, options.users);
}

export const connectedProgram = (name: string) => call("GET", `/v1/connections/${segment(name)}/program`, null, json);
export const approveConnection = (name: string, fingerprint: string) =>
  call("POST", `/v1/connections/${segment(name)}/approve`, { fingerprint }, json);
export const removeConnection = (name: string) => call("DELETE", `/v1/connections/${segment(name)}`, null, json);

export const people = () => call("GET", "/v1/people", null, listed);
export const addPerson = (name: string, password: string, roles: string[]) =>
  call("POST", "/v1/people", { name, password, roles }, nothing);
export const setPersonRoles = (name: string, roles: string[]) =>
  call("PUT", `/v1/people/${segment(name)}/roles`, { roles }, nothing);
export const removePerson = (name: string) => call("DELETE", `/v1/people/${segment(name)}`, null, nothing);

export const programs = () => call("GET", "/v1/programs", null, listed);
export const addProgram = (name: string, account: JsonObject) => call("POST", "/v1/programs", { name, account }, nothing);
export const removeProgram = (name: string) => call("DELETE", `/v1/programs/${segment(name)}`, null, nothing);

export interface EditorAddressOptions {
  /** The port to open or move to; left out, the service keeps or chooses one. */
  port?: number;
  /** Replaces the key, which ends the old one at once. */
  newKey?: boolean;
}

export function openEditorAddress(options: EditorAddressOptions = {}): Call<JsonObject> {
  const wanted: JsonObject = { new_key: options.newKey ?? false };
  if (options.port !== undefined) {
    wanted["port"] = options.port;
  }
  return call("PUT", "/v1/editor", wanted, json);
}

export const closeEditorAddress = () => call("DELETE", "/v1/editor", null, (body) => json(body)["closed"] === true);
