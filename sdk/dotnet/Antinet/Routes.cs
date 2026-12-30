using System.Text.Json;
using System.Text.Json.Nodes;

namespace Antinet;

/// <summary>One request to the service and how its answer is read.</summary>
internal sealed record Call<T>(HttpMethod Method, string Path, JsonObject? Body, Func<JsonElement?, T> Read);

/// <summary>Every route the SDK calls, once (specs/0057, Design).</summary>
internal static class Routes
{
    internal static Call<string> Login(string name, string password) =>
        new(HttpMethod.Post, "v1/login", new JsonObject { ["name"] = name, ["password"] = password }, body => Antinet.Read.Text(Answer(body), "token"));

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
        new(HttpMethod.Post, $"v1/tasks/{Segment(task)}/decisions", new JsonObject { ["case"] = item }, body => Antinet.Read.Decision(Answer(body)));

    internal static Call<Explanation> Explanation(string task, string decisionId) =>
        new(HttpMethod.Get, $"v1/tasks/{Segment(task)}/decisions/{Segment(decisionId)}/explanation", null, body => Antinet.Read.Explanation(Answer(body)));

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
        return new(HttpMethod.Post, "v1/typed/decide", body, answer => Antinet.Read.TypedDecision(Answer(answer)));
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
        return new(HttpMethod.Post, "v1/rerank", body, answer => Antinet.Read.Reranked(Answer(answer)));
    }

    internal static Call<JsonElement> UnloadIdleModel(string name) =>
        new(HttpMethod.Post, "v1/models/unload", new JsonObject { ["model"] = name, ["only_when_idle"] = true }, Answer);

    internal static Call<JsonElement> RemoveModel(string name) => new(HttpMethod.Delete, $"v1/models/{Segment(name)}", null, Answer);

    internal static Call<JsonElement> JudgeModelContext(string name, int contextTokens)
    {
        ArgumentOutOfRangeException.ThrowIfNegative(contextTokens);
        return new(HttpMethod.Get, $"v1/models/{Segment(name)}/limits/{contextTokens}", null, Answer);
    }

    internal static Call<JsonElement> SetModelLimits(string name, ModelLimits limits)
    {
        ArgumentNullException.ThrowIfNull(limits);
        var body = new JsonObject
        {
            ["context_tokens"] = limits.ContextTokens,
            ["max_response_tokens"] = limits.MaxResponseTokens,
            ["max_messages"] = limits.MaxMessages,
            ["max_tools"] = limits.MaxTools,
        };
        return new(HttpMethod.Put, $"v1/models/{Segment(name)}/limits", body, Answer);
    }

    internal static Call<JsonElement> ResetModelLimits(string name) => new(HttpMethod.Delete, $"v1/models/{Segment(name)}/limits", null, Answer);

    internal static Call<IReadOnlyList<JsonElement>> Connections() => new(HttpMethod.Get, "v1/connections", null, Listed);

    internal static Call<JsonElement> ConnectPath(string name, string path, ConnectionUsers? users)
    {
        ArgumentNullException.ThrowIfNull(path);
        return Connection(name, new JsonObject { ["path"] = path }, users);
    }

    internal static Call<JsonElement> ConnectProgram(string name, IReadOnlyList<string> command, IReadOnlyList<string>? reads, ConnectionUsers? users)
    {
        ArgumentNullException.ThrowIfNull(command);
        var wanted = new JsonObject { ["command"] = Texts(command) };
        if (reads is not null)
        {
            wanted["reads"] = Texts(reads);
        }
        return Connection(name, wanted, users);
    }

    private static Call<JsonElement> Connection(string name, JsonObject wanted, ConnectionUsers? users)
    {
        if (users is not null)
        {
            wanted["users"] = users.ToJson();
        }
        return new(HttpMethod.Put, $"v1/connections/{Segment(name)}", wanted, Answer);
    }

    internal static Call<JsonElement> ConnectedProgram(string name) => new(HttpMethod.Get, $"v1/connections/{Segment(name)}/program", null, Answer);

    internal static Call<JsonElement> ApproveConnection(string name, string fingerprint) =>
        new(HttpMethod.Post, $"v1/connections/{Segment(name)}/approve", new JsonObject { ["fingerprint"] = fingerprint }, Answer);

    internal static Call<JsonElement> RemoveConnection(string name) => new(HttpMethod.Delete, $"v1/connections/{Segment(name)}", null, Answer);

    internal static Call<IReadOnlyList<JsonElement>> People() => new(HttpMethod.Get, "v1/people", null, Listed);

    internal static Call<bool> AddPerson(string name, string password, IReadOnlyList<string> roles)
    {
        ArgumentNullException.ThrowIfNull(roles);
        return new(HttpMethod.Post, "v1/people", new JsonObject { ["name"] = name, ["password"] = password, ["roles"] = Texts(roles) }, Nothing);
    }

    internal static Call<bool> SetPersonRoles(string name, IReadOnlyList<string> roles)
    {
        ArgumentNullException.ThrowIfNull(roles);
        return new(HttpMethod.Put, $"v1/people/{Segment(name)}/roles", new JsonObject { ["roles"] = Texts(roles) }, Nothing);
    }

    internal static Call<bool> RemovePerson(string name) => new(HttpMethod.Delete, $"v1/people/{Segment(name)}", null, Nothing);

    internal static Call<IReadOnlyList<JsonElement>> Programs() => new(HttpMethod.Get, "v1/programs", null, Listed);

    internal static Call<bool> AddProgram(string name, JsonObject account)
    {
        ArgumentNullException.ThrowIfNull(account);
        return new(HttpMethod.Post, "v1/programs", new JsonObject { ["name"] = name, ["account"] = account.DeepClone() }, Nothing);
    }

    internal static Call<bool> RemoveProgram(string name) => new(HttpMethod.Delete, $"v1/programs/{Segment(name)}", null, Nothing);

    internal static Call<JsonElement> OpenEditorAddress(int? port, bool newKey)
    {
        var wanted = new JsonObject { ["new_key"] = newKey };
        if (port is not null)
        {
            wanted["port"] = port;
        }
        return new(HttpMethod.Put, "v1/editor", wanted, Answer);
    }

    internal static Call<bool> CloseEditorAddress() =>
        new(HttpMethod.Delete, "v1/editor", null, body => Answer(body).GetProperty("closed").GetBoolean());

    private static JsonArray Texts(IReadOnlyList<string> texts) => new([.. texts.Select(text => JsonValue.Create(text))]);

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
