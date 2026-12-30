using System.Text.Json;

namespace Antinet;

/// <summary>An operator's action on a decision.</summary>
public enum DecisionAction
{
    /// <summary>The decision was right.</summary>
    Confirm,

    /// <summary>The decision was wrong.</summary>
    Dismiss,

    /// <summary>Someone else takes the case.</summary>
    Reassign,
}

/// <summary>
/// A decision model's answer to one case of a task. <c>ToPerson</c> is true
/// when the confidence was below the threshold, so the case goes to a person
/// with an explanation, and false when the answer is advice.
/// </summary>
public sealed record Decision(
    string Id,
    string Task,
    string Time,
    string Label,
    JsonElement? Attributes,
    string? Assignee,
    double Confidence,
    double Threshold,
    bool ToPerson,
    string ModelDigest,
    long ModelVersion,
    string RuntimeDigest);

/// <summary>The local language model's explanation of a decision sent to a person: written with its text, or failed with the error.</summary>
public sealed record Explanation(string Id, bool Written, string? Text, string? Error);

/// <summary>The kind of a typed question.</summary>
public enum QuestionType
{
    /// <summary>Answered by one of the named options.</summary>
    Choice,

    /// <summary>Answered by a level, lowest first.</summary>
    Score,

    /// <summary>A yes-or-no question, answered with how true it is, from 0 to 1.</summary>
    Noul,
}

/// <summary>
/// One question's answer: <see cref="Label"/> for a choice, and
/// <see cref="Number"/> for a score's level or a yes-or-no's truth from 0 to
/// 1. Exactly one of them is set.
/// </summary>
public sealed record TypedAnswer(
    string Question,
    QuestionType Type,
    string? Label,
    double? Number,
    double? Confidence,
    IReadOnlyDictionary<string, double>? Probabilities,
    JsonElement? Legend,
    string DecisionId);

/// <summary>A typed model's answers to the questions of one request.</summary>
public sealed record TypedDecision(
    string Model,
    IReadOnlyDictionary<string, TypedAnswer> Answers,
    bool StateTruncated,
    long InputTokens);

/// <summary>
/// Reads the service's answers strictly (specs/0057, CS-7): a field the
/// service always sends is required, and one it may leave out is null when
/// it does.
/// </summary>
internal static class Read
{
    internal static Decision Decision(JsonElement body)
    {
        var answer = Object(body, "answer");
        var model = Object(body, "model");
        var route = Text(body, "route");
        if (route is not ("advice" or "to_person"))
        {
            throw new FormatException($"the service answered an unknown route {route}");
        }
        return new Decision(
            Text(body, "id"),
            Text(body, "task"),
            Text(body, "time"),
            Text(answer, "label"),
            OptionalValue(answer, "attributes", value => value.ValueKind == JsonValueKind.Object
                ? value.Clone()
                : throw new FormatException("the service answered attributes that are not an object")),
            OptionalObject(answer, "assignee", value => TextValue(value, "assignee")),
            Number(body, "confidence"),
            Number(body, "threshold"),
            route == "to_person",
            Text(model, "digest"),
            Integer(model, "version"),
            Text(body, "runtime_digest"));
    }

    internal static Explanation Explanation(JsonElement body) => Text(body, "outcome") switch
    {
        "written" => new Explanation(Text(body, "id"), true, Text(body, "text"), null),
        "failed" => new Explanation(Text(body, "id"), false, null, Text(body, "error")),
        var outcome => throw new FormatException($"the service answered an unknown outcome {outcome}"),
    };

    internal static TypedDecision TypedDecision(JsonElement body)
    {
        var decisions = Object(body, "decisions");
        var answers = new Dictionary<string, TypedAnswer>();
        foreach (var answer in Object(body, "answers").EnumerateObject())
        {
            answers[answer.Name] = TypedAnswer(answer.Name, answer.Value, Text(decisions, answer.Name));
        }
        return new TypedDecision(
            Text(body, "model"),
            answers,
            Flag(body, "state_truncated"),
            Integer(Object(body, "usage"), "input_tokens"));
    }

    internal static Reranked Reranked(JsonElement body)
    {
        var results = Required(body, "results");
        if (results.ValueKind != JsonValueKind.Array)
        {
            throw new FormatException("the service answered results that are not a list");
        }
        var usage = Object(body, "usage");
        return new Reranked(
            Text(body, "model"),
            [.. results.EnumerateArray().Select(RerankResult)],
            new RerankUsage(Integer(usage, "prompt_tokens"), Integer(usage, "total_tokens"), Integer(usage, "truncated_documents")));
    }

    private static RerankResult RerankResult(JsonElement body) => new(
        Position(body, "index"),
        Number(body, "relevance_score"),
        Flag(body, "truncated"),
        OptionalObject(body, "document", document => Text(document, "text")));

    private static TypedAnswer TypedAnswer(string question, JsonElement body, string decisionId)
    {
        var type = Text(body, "type") switch
        {
            "choice" => QuestionType.Choice,
            "score" => QuestionType.Score,
            "noul" => QuestionType.Noul,
            var unknown => throw new FormatException($"the service answered an unknown question type {unknown}"),
        };
        return new TypedAnswer(
            question,
            type,
            type == QuestionType.Choice ? Text(body, "choice") : null,
            type == QuestionType.Choice ? null : Number(body, type == QuestionType.Score ? "score" : "noul"),
            OptionalValue(body, "confidence", value => NumberValue(value, "confidence")),
            OptionalObject<IReadOnlyDictionary<string, double>>(body, "probabilities", Probabilities),
            OptionalValue(body, "legend", value => value.Clone()),
            decisionId);
    }

    private static Dictionary<string, double> Probabilities(JsonElement value)
    {
        if (value.ValueKind != JsonValueKind.Object)
        {
            throw new FormatException("the service answered probabilities that are not an object");
        }
        return value.EnumerateObject().ToDictionary(entry => entry.Name, entry => NumberValue(entry.Value, entry.Name));
    }

    internal static JsonElement Object(JsonElement body, string name)
    {
        var value = Required(body, name);
        return value.ValueKind == JsonValueKind.Object
            ? value
            : throw new FormatException($"the service answered {name} that is not an object");
    }

    internal static string Text(JsonElement body, string name) => TextValue(Required(body, name), name);

    private static string TextValue(JsonElement value, string name) => value.ValueKind == JsonValueKind.String
        ? value.GetString()!
        : throw new FormatException($"the service answered without the text field {name}");

    private static double Number(JsonElement body, string name) => NumberValue(Required(body, name), name);

    private static double NumberValue(JsonElement value, string name) => value.ValueKind == JsonValueKind.Number
        ? value.GetDouble()
        : throw new FormatException($"the service answered without the number field {name}");

    private static long Integer(JsonElement body, string name)
    {
        var value = Required(body, name);
        return value.ValueKind == JsonValueKind.Number && value.TryGetInt64(out var integer)
            ? integer
            : throw new FormatException($"the service answered without the whole-number field {name}");
    }

    private static int Position(JsonElement body, string name)
    {
        var value = Required(body, name);
        return value.ValueKind == JsonValueKind.Number && value.TryGetInt32(out var position) && position >= 0
            ? position
            : throw new FormatException($"the service answered without the list-position field {name}");
    }

    private static bool Flag(JsonElement body, string name) => Required(body, name).ValueKind switch
    {
        JsonValueKind.True => true,
        JsonValueKind.False => false,
        _ => throw new FormatException($"the service answered without the true-or-false field {name}"),
    };

    private static JsonElement Required(JsonElement body, string name) =>
        body.ValueKind == JsonValueKind.Object && body.TryGetProperty(name, out var value)
            ? value
            : throw new FormatException($"the service answered without the field {name}");

    private static bool Present(JsonElement body, string name, out JsonElement value) =>
        body.TryGetProperty(name, out value) && value.ValueKind != JsonValueKind.Null;

    // Two readers of optional fields, because `default` of a value type is
    // not null: a missing confidence must read as null, never as 0.
    private static T? OptionalValue<T>(JsonElement body, string name, Func<JsonElement, T> read)
        where T : struct => Present(body, name, out var value) ? read(value) : null;

    private static T? OptionalObject<T>(JsonElement body, string name, Func<JsonElement, T> read)
        where T : class => Present(body, name, out var value) ? read(value) : null;
}
