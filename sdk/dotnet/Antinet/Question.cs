using System.Text.Json.Nodes;

namespace Antinet;

/// <summary>Builds the three question types the typed-decision route accepts (specs/0057, CS-6).</summary>
public static class Question
{
    /// <summary>A question answered by one of the named options, each with a description (<c>refund: "Wants money back"</c>).</summary>
    public static JsonObject Choice(IReadOnlyDictionary<string, string> criteria, string? instructions = null, bool? ordinal = null)
    {
        var described = new JsonObject();
        foreach (var (name, description) in criteria)
        {
            described[name] = description;
        }
        return ChoiceOf(described, instructions, ordinal);
    }

    /// <summary>A question answered by one of the named options.</summary>
    public static JsonObject Choice(IEnumerable<string> options, string? instructions = null, bool? ordinal = null) =>
        ChoiceOf(List(options), instructions, ordinal);

    /// <summary>A question answered by a level, lowest first (<c>["calm", "angry"]</c>).</summary>
    public static JsonObject Score(IEnumerable<string> levels, string? instructions = null) =>
        With(new JsonObject { ["type"] = "score", ["criteria"] = List(levels) }, instructions);

    /// <summary>
    /// A yes-or-no question, answered with how true it is, from 0 to 1;
    /// <paramref name="whenTrue"/> and <paramref name="whenFalse"/> optionally describe the two ends.
    /// </summary>
    public static JsonObject YesOrNo(string? instructions = null, string? whenTrue = null, string? whenFalse = null)
    {
        if ((whenTrue is null) != (whenFalse is null))
        {
            throw new ArgumentException("describe both answers, true and false, or neither");
        }
        var question = With(new JsonObject { ["type"] = "noul" }, instructions);
        if (whenTrue is not null)
        {
            question["criteria"] = new JsonObject { ["true"] = whenTrue, ["false"] = whenFalse };
        }
        return question;
    }

    private static JsonObject ChoiceOf(JsonNode criteria, string? instructions, bool? ordinal)
    {
        var question = With(new JsonObject { ["type"] = "choice", ["criteria"] = criteria }, instructions);
        if (ordinal is not null)
        {
            question["ordinal"] = ordinal;
        }
        return question;
    }

    private static JsonObject With(JsonObject question, string? instructions)
    {
        if (instructions is not null)
        {
            question["instructions"] = instructions;
        }
        return question;
    }

    private static JsonArray List(IEnumerable<string> values) => new([.. values.Select(value => JsonValue.Create(value))]);
}
