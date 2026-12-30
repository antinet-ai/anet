/** The one error the SDK raises (specs/0056, NODE-7). */
export class AntinetError extends Error {
  override name = "AntinetError";

  /** The HTTP status, or `null` when no answer came. */
  readonly status: number | null;
  /** The service's own code for the refusal, such as `unbound_peer` or `MODEL_NOT_LOADED`. */
  readonly code: string | null;

  constructor(status: number | null, code: string | null, message: string, options?: ErrorOptions) {
    super(message, options);
    this.status = status;
    this.code = code;
  }
}

/**
 * Reads whichever of the service's error shapes the route answered with:
 * - OpenAI family: `{"error": {"message", "type": <service code>, "code": <status>}}`
 * - Responses: `{"error": {"message", "type", "param", "code": <service code>}}`
 * - Messages: `{"type": "error", "error": {"type", "message", "code": <service code>}}`
 * - typed decisions: `{"error": <message>, "code": <CODE>}`
 */
export function errorFromBody(status: number, statusText: string, text: string): AntinetError {
  let body: unknown;
  try {
    body = JSON.parse(text);
  } catch {
    return new AntinetError(status, null, text || statusText);
  }
  const error = isObject(body) ? body["error"] : undefined;
  if (typeof error === "string") {
    const code = isObject(body) ? body["code"] : undefined;
    return new AntinetError(status, typeof code === "string" ? code : null, error);
  }
  if (isObject(error)) {
    const message = typeof error["message"] === "string" ? error["message"] : statusText;
    const serviceCode = error["code"];
    if (typeof serviceCode === "string") {
      return new AntinetError(status, serviceCode, message);
    }
    const kind = error["type"];
    return new AntinetError(status, typeof kind === "string" ? kind : null, message);
  }
  return new AntinetError(status, null, text);
}

export async function errorFromResponse(response: Response): Promise<AntinetError> {
  return errorFromBody(response.status, response.statusText, await response.text());
}

export function isObject(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}
