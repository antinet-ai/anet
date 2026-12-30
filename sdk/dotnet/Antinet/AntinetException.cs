using System.Text.Json;

namespace Antinet;

/// <summary>The service refused a request, or could not be reached (specs/0057, CS-8).</summary>
public sealed class AntinetException : Exception
{
    /// <summary>Creates the exception for a refusal or an unreachable service.</summary>
    public AntinetException(int? status, string? code, string message, Exception? innerException = null)
        : base(message, innerException)
    {
        Status = status;
        Code = code;
    }

    /// <summary>The HTTP status, or <see langword="null"/> when no answer came.</summary>
    public int? Status { get; }

    /// <summary>The service's own code for the refusal, such as <c>unbound_peer</c> or <c>MODEL_NOT_LOADED</c>.</summary>
    public string? Code { get; }

    /// <summary>
    /// Reads whichever of the service's error shapes the route answered with:
    /// the OpenAI family's <c>{"error": {"message", "type": code, "code": status}}</c>,
    /// the Responses shape <c>{"error": {"message", "type", "param", "code": code}}</c>,
    /// the Messages shape <c>{"type": "error", "error": {"type", "message", "code": code}}</c>
    /// and the typed routes' <c>{"error": message, "code": CODE}</c>.
    /// </summary>
    internal static AntinetException FromBody(int status, string? reason, string text)
    {
        JsonElement body;
        try
        {
            using var document = JsonDocument.Parse(text);
            body = document.RootElement.Clone();
        }
        catch (JsonException)
        {
            return new AntinetException(status, null, text.Length > 0 ? text : reason ?? $"status {status}");
        }
        if (body.ValueKind != JsonValueKind.Object || !body.TryGetProperty("error", out var error))
        {
            return new AntinetException(status, null, text);
        }
        if (error.ValueKind == JsonValueKind.String)
        {
            return new AntinetException(status, TextOf(body, "code"), error.GetString()!);
        }
        if (error.ValueKind == JsonValueKind.Object)
        {
            var message = TextOf(error, "message") ?? reason ?? $"status {status}";
            return new AntinetException(status, TextOf(error, "code") ?? TextOf(error, "type"), message);
        }
        return new AntinetException(status, null, text);
    }

    private static string? TextOf(JsonElement element, string name) =>
        element.TryGetProperty(name, out var value) && value.ValueKind == JsonValueKind.String ? value.GetString() : null;
}
