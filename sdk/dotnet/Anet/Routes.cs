using System.Text.Json;
using System.Text.Json.Nodes;

namespace Anet;

/// <summary>One request to the service and how its answer is read.</summary>
internal sealed record Call<T>(HttpMethod Method, string Path, JsonObject? Body, Func<JsonElement?, T> Read);

/// <summary>Every route the SDK calls, once (specs/0057, Design).</summary>
internal static class Routes
{
    internal static Call<string> Login(string name, string password) =>
        new(HttpMethod.Post, "v1/login", new JsonObject { ["name"] = name, ["password"] = password }, body => Anet.Read.Text(Answer(body), "token"));

    internal static Call<bool> Logout() => new(HttpMethod.Post, "v1/logout", null, Nothing);

    internal static Call<IReadOnlyList<JsonElement>> Models() => new(HttpMethod.Get, "v1/models", null, Listed);

    internal static Call<JsonElement> LoadModel(string name) =>
        new(HttpMethod.Post, "v1/models/load", new JsonObject { ["model"] = name }, Answer);

    internal static Call<JsonElement> UnloadModel(string name) =>
        new(HttpMethod.Post, "v1/models/unload", new JsonObject { ["model"] = name }, Answer);

    internal static Call<JsonElement> Status() => new(HttpMethod.Get, "v1/status", null, Answer);

    internal static Call<IReadOnlyList<JsonElement>> Tasks() => new(HttpMethod.Get, "v1/tasks", null, Listed);

    internal static Call<JsonElement> LoadTask(string task) => new(HttpMethod.Post, $"v1/tasks/{Segment(task)}/load", null, Answer);

    internal static Call<JsonElement> UnloadTask(string task) => new(HttpMethod.Post, $"v1/tasks/{Segment(task)}/unload", null, Answer);

    internal static Call<Decision> Decide(string task, JsonObject item) =>
        new(HttpMethod.Post, $"v1/tasks/{Segment(task)}/decisions", new JsonObject { ["case"] = item }, body => Anet.Read.Decision(Answer(body)));

    internal static Call<Explanation> Explanation(string task, string decisionId) =>
        new(HttpMethod.Get, $"v1/tasks/{Segment(task)}/decisions/{Segment(decisionId)}/explanation", null, body => Anet.Read.Explanation(Answer(body)));

    internal static Call<bool> Act(string task, string decisionId, DecisionAction action, string? assignee, string? comment) =>
        new(HttpMethod.Post, $"v1/tasks/{Segment(task)}/decisions/{Segment(decisionId)}/actions", ActionBody(action, assignee, comment), Nothing);

    internal static Call<JsonElement> Records(long? fromSeq, long? toSeq)
    {
        var query = new List<string>();
        if (fromSeq is not null)
        {
            query.Add($"from_seq={fromSeq}");
        }
        if (toSeq is not null)
        {
            query.Add($"to_seq={toSeq}");
        }
        var suffix = query.Count > 0 ? "?" + string.Join('&', query) : "";
        return new(HttpMethod.Get, $"v1/records{suffix}", null, Answer);
    }

    internal static Call<IReadOnlyList<JsonElement>> TypedModels() => new(HttpMethod.Get, "v1/typed/models", null, Listed);

    internal static Call<JsonElement> LoadTyped(string name) => new(HttpMethod.Post, $"v1/typed/models/{Segment(name)}/load", null, Answer);

    internal static Call<JsonElement> UnloadTyped(string name) => new(HttpMethod.Post, $"v1/typed/models/{Segment(name)}/unload", null, Answer);

    internal static Call<TypedDecision> DecideTyped(string model, JsonNode state, IReadOnlyDictionary<string, JsonObject> questions)
    {
        var asked = new JsonObject();
        foreach (var (name, question) in questions)
        {
            asked[name] = question.DeepClone();
        }
        var body = new JsonObject { ["model"] = model, ["state"] = state.DeepClone(), ["questions"] = asked };
        return new(HttpMethod.Post, "v1/typed/decide", body, answer => Anet.Read.TypedDecision(Answer(answer)));
    }

    internal static Call<bool> ActTyped(string model, string decisionId, DecisionAction action, string? assignee, string? comment)
    {
        var body = new JsonObject { ["model"] = model };
        foreach (var (name, value) in ActionBody(action, assignee, comment))
        {
            body[name] = value?.DeepClone();
        }
        return new(HttpMethod.Post, $"v1/typed/decisions/{Segment(decisionId)}/actions", body, Nothing);
    }

    internal static Call<Reranked> Rerank(RerankRequest request)
    {
        ArgumentNullException.ThrowIfNull(request);
        ArgumentNullException.ThrowIfNull(request.Query, nameof(request.Query));
        ArgumentNullException.ThrowIfNull(request.Documents, nameof(request.Documents));
        if (request.TopN is < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(request), request.TopN, "TopN must be at least 1");
        }
        if (request.MaxTokensPerDoc is < 1)
        {
            throw new ArgumentOutOfRangeException(nameof(request), request.MaxTokensPerDoc, "MaxTokensPerDoc must be at least 1");
        }
        var body = new JsonObject();
        if (request.Model is not null)
        {
            body["model"] = request.Model;
        }
        body["query"] = request.Query;
        body["documents"] = new JsonArray([.. request.Documents.Select(document => JsonValue.Create(document))]);
        if (request.TopN is not null)
        {
            body["top_n"] = request.TopN;
        }
        body["return_documents"] = request.ReturnDocuments;
        if (request.MaxTokensPerDoc is not null)
        {
            body["max_tokens_per_doc"] = request.MaxTokensPerDoc;
        }
        body["truncate"] = !request.RefuseLongDocuments;
        return new(HttpMethod.Post, "v1/rerank", body, answer => Anet.Read.Reranked(Answer(answer)));
    }

    /// <summary>An operator's action, checked before anything is sent (CS-9).</summary>
    internal static JsonObject ActionBody(DecisionAction action, string? assignee, string? comment)
    {
        var name = action switch
        {
            DecisionAction.Confirm => "confirm",
            DecisionAction.Dismiss => "dismiss",
            DecisionAction.Reassign => "reassign",
            _ => throw new ArgumentOutOfRangeException(nameof(action), action, "action must be Confirm, Dismiss or Reassign"),
        };
        if (action == DecisionAction.Reassign && string.IsNullOrEmpty(assignee))
        {
            throw new ArgumentException("Reassign needs the assignee who takes the case", nameof(assignee));
        }
        if (action != DecisionAction.Reassign && assignee is not null)
        {
            throw new ArgumentException($"{action} takes no assignee; only Reassign does", nameof(assignee));
        }
        var body = new JsonObject { ["action"] = name };
        if (assignee is not null)
        {
            body["assignee"] = assignee;
        }
        if (comment is not null)
        {
            body["comment"] = comment;
        }
        return body;
    }

    private static string Segment(string name) => Uri.EscapeDataString(name);

    private static JsonElement Answer(JsonElement? body) =>
        body ?? throw new FormatException("the service answered with no body where one was expected");

    private static bool Nothing(JsonElement? body) => true;

    private static IReadOnlyList<JsonElement> Listed(JsonElement? body)
    {
        var answer = Answer(body);
        if (answer.ValueKind != JsonValueKind.Object
            || !answer.TryGetProperty("data", out var data)
            || data.ValueKind != JsonValueKind.Array)
        {
            throw new FormatException("the service answered a list without its data");
        }
        return [.. data.EnumerateArray()];
    }
}
