/**
 * LangChain.js chat and embedding models over the local service (specs/0056,
 * NODE-9).
 *
 * Both are `@langchain/openai`'s classes pointed at the service's
 * OpenAI-compatible routes through an `antinet` client's connection, so tool
 * binding, structured output and streaming are LangChain's own code:
 *
 * ```ts
 * import { ChatAntinet, AntinetEmbeddings } from "antinet/langchain";
 * const chat = new ChatAntinet({ model: "qwen3" });
 * const vectors = await new AntinetEmbeddings({ model: "bge-small" }).embedDocuments(["pump", "valve"]);
 * ```
 *
 * Without `client`, each model opens one program connection of its own.
 */
import { type ChatOpenAIFields, type ClientOptions, ChatOpenAI, OpenAIEmbeddings } from "@langchain/openai";
import { Client } from "./client.ts";
import { BASE_URL, PLACEHOLDER_KEY } from "./transport.ts";

export interface AntinetFields {
  /** An `antinet` client, logged in or not; its connection carries the model's requests. */
  client?: Client;
  /** The socket or pipe for a connection of the model's own, when no client is given. */
  socket?: string;
}

type EmbeddingsFields = NonNullable<ConstructorParameters<typeof OpenAIEmbeddings>[0]>;

interface ServiceFields {
  apiKey?: unknown;
  openAIApiKey?: unknown;
  maxRetries?: number | undefined;
  configuration?: ClientOptions | undefined;
}

function overTheService<Fields extends ServiceFields>(fields: Fields & AntinetFields): Fields {
  const { client: given, socket, ...rest } = fields;
  const client = given ?? new Client(socket === undefined ? {} : { socket });
  for (const clientSetField of ["apiKey", "openAIApiKey"] as const) {
    if (rest[clientSetField] !== undefined) {
      throw new TypeError(`${clientSetField} is set by the Antinet client; give client or socket instead`);
    }
  }
  for (const clientSetField of ["baseURL", "apiKey", "fetch"] as const) {
    if (rest.configuration?.[clientSetField] !== undefined) {
      throw new TypeError(`configuration.${clientSetField} is set by the Antinet client; give client or socket instead`);
    }
  }
  return {
    ...rest,
    apiKey: PLACEHOLDER_KEY,
    maxRetries: rest.maxRetries ?? 0,
    configuration: { ...rest.configuration, baseURL: `${BASE_URL}/v1`, fetch: client.fetch },
  } as unknown as Fields;
}

/** A chat model of the local service, as a LangChain.js chat model. */
export class ChatAntinet extends ChatOpenAI {
  constructor(fields: ChatOpenAIFields & AntinetFields) {
    super(overTheService(fields));
  }
}

/** An embedding model of the local service; texts are sent as text. */
export class AntinetEmbeddings extends OpenAIEmbeddings {
  constructor(fields: EmbeddingsFields & AntinetFields) {
    super(overTheService(fields));
  }
}
