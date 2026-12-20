/**
 * What the decision loop, typed decisions and reranking answer (specs/0056,
 * NODE-6; specs/0149, RRK-15), read strictly from the service's JSON: a field the service always sends is
 * required, and one it may leave out is `null` when it does.
 */
import { isObject } from "./errors.ts";

export type JsonObject = Record<string, unknown>;

export const ACTIONS = ["confirm", "dismiss", "reassign"] as const;
export type Action = (typeof ACTIONS)[number];

/** A decision model's answer to one case of a task. */
export interface Decision {
  readonly id: string;
  readonly task: string;
  readonly time: string;
  readonly label: string;
  readonly attributes: JsonObject | null;
  readonly assignee: string | null;
  readonly confidence: number;
  readonly threshold: number;
  /** True when the confidence was below the threshold, so the case goes to a person with an explanation; false when the answer is advice. */
  readonly toPerson: boolean;
  readonly modelDigest: string;
  readonly modelVersion: number;
  readonly runtimeDigest: string;
}

/** The local language model's explanation of a decision sent to a person: written with its text, or failed with the error. */
export interface Explanation {
  readonly id: string;
  readonly written: boolean;
  readonly text: string | null;
  readonly error: string | null;
}

export type QuestionType = "choice" | "score" | "noul";

/**
 * One question's answer: the chosen label of a `choice`, the level of a
 * `score` as a number, or for a yes-or-no (`noul`) how true the statement
 * is, from 0 to 1.
 */
export interface TypedAnswer {
  readonly question: string;
  readonly type: QuestionType;
  readonly value: string | number;
  readonly confidence: number | null;
  readonly probabilities: Readonly<Record<string, number>> | null;
  readonly legend: unknown;
  readonly decisionId: string;
}

/** A typed model's answers to the questions of one request. */
export interface TypedDecision {
  readonly model: string;
  readonly answers: Readonly<Record<string, TypedAnswer>>;
  readonly stateTruncated: boolean;
  readonly inputTokens: number;
}

function object(value: unknown, where: string): JsonObject {
  if (!isObject(value)) {
    throw new TypeError(`the service answered ${where} that is not an object`);
  }
  return value;
}

function text(body: JsonObject, field: string): string {
  const value = body[field];
  if (typeof value !== "string") {
    throw new TypeError(`the service answered without the text field ${field}`);
  }
  return value;
}

function number(body: JsonObject, field: string): number {
  const value = body[field];
  if (typeof value !== "number") {
    throw new TypeError(`the service answered without the number field ${field}`);
  }
  return value;
}

function flag(body: JsonObject, field: string): boolean {
  const value = body[field];
  if (typeof value !== "boolean") {
    throw new TypeError(`the service answered without the true-or-false field ${field}`);
  }
  return value;
}

function optional<T>(body: JsonObject, field: string, read: (body: JsonObject, field: string) => T): T | null {
  return body[field] === undefined || body[field] === null ? null : read(body, field);
}

function probabilities(body: JsonObject, field: string): Record<string, number> {
  const map = object(body[field], field);
  for (const [key, value] of Object.entries(map)) {
    if (typeof value !== "number") {
      throw new TypeError(`the service answered a probability for ${key} that is not a number`);
    }
  }
  return map as Record<string, number>;
}

export function readDecision(value: unknown): Decision {
  const body = object(value, "a decision");
  const answer = object(body["answer"], "a decision answer");
  const model = object(body["model"], "a decision model");
  const route = text(body, "route");
  if (route !== "advice" && route !== "to_person") {
    throw new TypeError(`the service answered an unknown route ${route}`);
  }
  return {
    id: text(body, "id"),
    task: text(body, "task"),
    time: text(body, "time"),
    label: text(answer, "label"),
    attributes: optional(answer, "attributes", (from, field) => object(from[field], field)),
    assignee: optional(answer, "assignee", text),
    confidence: number(body, "confidence"),
    threshold: number(body, "threshold"),
    toPerson: route === "to_person",
    modelDigest: text(model, "digest"),
    modelVersion: number(model, "version"),
    runtimeDigest: text(body, "runtime_digest"),
  };
}

export function readExplanation(value: unknown): Explanation {
  const body = object(value, "an explanation");
  const outcome = text(body, "outcome");
  if (outcome === "written") {
    return { id: text(body, "id"), written: true, text: text(body, "text"), error: null };
  }
  if (outcome === "failed") {
    return { id: text(body, "id"), written: false, text: null, error: text(body, "error") };
  }
  throw new TypeError(`the service answered an unknown outcome ${outcome}`);
}

function readTypedAnswer(question: string, value: unknown, decisionId: string): TypedAnswer {
  const body = object(value, `the answer to ${question}`);
  const type = text(body, "type");
  let answer: string | number;
  if (type === "choice") {
    answer = text(body, "choice");
  } else if (type === "score" || type === "noul") {
    answer = number(body, type);
  } else {
    throw new TypeError(`the service answered an unknown question type ${type}`);
  }
  return {
    question,
    type,
    value: answer,
    confidence: optional(body, "confidence", number),
    probabilities: optional(body, "probabilities", probabilities),
    legend: body["legend"] ?? null,
    decisionId,
  };
}

export function readTypedDecision(value: unknown): TypedDecision {
  const body = object(value, "a typed decision");
  const decisions = object(body["decisions"], "the decision ids");
  const answers: Record<string, TypedAnswer> = {};
  for (const [question, answer] of Object.entries(object(body["answers"], "the answers"))) {
    answers[question] = readTypedAnswer(question, answer, text(decisions, question));
  }
  return {
    model: text(body, "model"),
    answers,
    stateTruncated: flag(body, "state_truncated"),
    inputTokens: number(object(body["usage"], "the usage"), "input_tokens"),
  };
}

/** One document's score against the query. */
export interface RerankResult {
  /** The document's place in the request. */
  readonly index: number;
  /** How well the document answers the query, from 0 to 1. */
  readonly relevanceScore: number;
  /** The document was cut from its end to fit the model. */
  readonly truncated: boolean;
  /** The document's text, when the request asked for it. */
  readonly document: string | null;
}

export interface RerankUsage {
  readonly promptTokens: number;
  readonly totalTokens: number;
  readonly truncatedDocuments: number;
}

/** A reranker's scores for the documents of one request, best first. */
export interface Reranked {
  readonly model: string;
  readonly results: readonly RerankResult[];
  readonly usage: RerankUsage;
}

export interface RerankOptions {
  /** The reranker; without it the site's one reranker answers. */
  model?: string;
  /** Keep only the best `topN` results. */
  topN?: number;
  /** Put each document's text in its result. */
  returnDocuments?: boolean;
  /** Cut each document to at most this many tokens. */
  maxTokensPerDoc?: number;
  /** False refuses a document too long for the model instead of cutting it from its end; true by default. */
  truncate?: boolean;
}

function readRerankResult(value: unknown): RerankResult {
  const body = object(value, "a rerank result");
  return {
    index: number(body, "index"),
    relevanceScore: number(body, "relevance_score"),
    truncated: flag(body, "truncated"),
    document: optional(body, "document", (from, field) => text(object(from[field], field), "text")),
  };
}

export function readReranked(value: unknown): Reranked {
  const body = object(value, "a rerank answer");
  const results = body["results"];
  if (!Array.isArray(results)) {
    throw new TypeError("the service answered a rerank without its results");
  }
  const usage = object(body["usage"], "the usage");
  return {
    model: text(body, "model"),
    results: results.map(readRerankResult),
    usage: {
      promptTokens: number(usage, "prompt_tokens"),
      totalTokens: number(usage, "total_tokens"),
      truncatedDocuments: number(usage, "truncated_documents"),
    },
  };
}

/** A rerank request with only the optional fields the caller set. */
export function rerankBody(query: string, documents: string[], options: RerankOptions = {}): JsonObject {
  const body: JsonObject = {
    query,
    documents,
    return_documents: options.returnDocuments ?? false,
    truncate: options.truncate ?? true,
  };
  if (options.model !== undefined) {
    body["model"] = options.model;
  }
  if (options.topN !== undefined) {
    body["top_n"] = options.topN;
  }
  if (options.maxTokensPerDoc !== undefined) {
    body["max_tokens_per_doc"] = options.maxTokensPerDoc;
  }
  return body;
}

export interface ActionOptions {
  /** Who takes the case; required for `reassign` and refused otherwise. */
  assignee?: string;
  comment?: string;
}

/** An operator's action, checked before anything is sent (NODE-8). */
export function actionBody(action: Action, options: ActionOptions = {}): JsonObject {
  if (!ACTIONS.includes(action)) {
    throw new TypeError(`action must be one of ${ACTIONS.join(", ")}, not ${String(action)}`);
  }
  if (action === "reassign" && !options.assignee) {
    throw new TypeError("reassign needs the assignee who takes the case");
  }
  if (action !== "reassign" && options.assignee !== undefined) {
    throw new TypeError(`${action} takes no assignee; only reassign does`);
  }
  const body: JsonObject = { action };
  if (options.assignee !== undefined) {
    body["assignee"] = options.assignee;
  }
  if (options.comment !== undefined) {
    body["comment"] = options.comment;
  }
  return body;
}

/** A question answered by one of the named options, each with an optional description (`{ refund: "Wants money back" }`). */
export function choice(
  criteria: Record<string, string> | string[],
  options: { instructions?: string; ordinal?: boolean } = {},
): JsonObject {
  return { type: "choice", criteria, ...options };
}

/** A question answered by a level, lowest first (`["calm", "angry"]`). */
export function score(levels: string[], options: { instructions?: string } = {}): JsonObject {
  return { type: "score", criteria: levels, ...options };
}

/** A yes-or-no question, answered with how true it is, from 0 to 1; `true` and `false` optionally describe the two ends. */
export function yesOrNo(options: { instructions?: string; true?: string; false?: string } = {}): JsonObject {
  if ((options.true === undefined) !== (options.false === undefined)) {
    throw new TypeError("describe both answers, true and false, or neither");
  }
  const question: JsonObject = { type: "noul" };
  if (options.instructions !== undefined) {
    question["instructions"] = options.instructions;
  }
  if (options.true !== undefined) {
    question["criteria"] = { true: options.true, false: options.false };
  }
  return question;
}
