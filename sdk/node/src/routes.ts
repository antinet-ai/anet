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

export interface Call<T> {
  readonly method: "GET" | "POST";
  readonly path: string;
  readonly body: JsonObject | null;
  readonly read: (body: unknown) => T;
}

/** Reads the answer to a call, consuming its body so the one connection is free for the next request. */
export async function answer<T>(call: Call<T>, response: Response): Promise<T> {
  if (!response.ok) {
    throw await errorFromResponse(response);
  }
  if (response.status === 204) {
    await response.body?.cancel();
    return call.read(null);
  }
  return call.read(await response.json());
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

const call = <T>(method: "GET" | "POST", path: string, body: JsonObject | null, read: (body: unknown) => T): Call<T> => ({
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
