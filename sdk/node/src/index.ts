/**
 * The local Antinet service from Node (specs/0056).
 *
 * ```ts
 * import { connect } from "antinet";
 * const client = connect();
 * const reply = await client.openai().chat.completions.create({ model: "qwen3", messages });
 * const decision = await client.decide("inspection", item);
 * ```
 */
export { Client, type ConnectOptions, connect } from "./client.ts";
export { AnetError } from "./errors.ts";
export type { RecordRange } from "./routes.ts";
export type { Timeouts } from "./transport.ts";
export {
  type Action,
  type ActionOptions,
  type Decision,
  type Explanation,
  type JsonObject,
  type QuestionType,
  type TypedAnswer,
  type TypedDecision,
  choice,
  score,
  yesOrNo,
} from "./types.ts";
