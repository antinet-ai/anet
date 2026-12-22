using System.ClientModel;
using System.ClientModel.Primitives;
using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Extensions.AI;
using OpenAI;

namespace Anet;

/// <summary>
/// One connection to the local service (specs/0057, CS-1 to CS-6).
/// </summary>
/// <remarks>
/// Without <see cref="LoginAsync"/>, the service knows the caller by its
/// operating-system account, which the site binds to a program. After it,
/// every request through this client, including those of the OpenAI and
/// Microsoft.Extensions.AI clients it hands out, is the person's. Requests on
/// one client take turns on its connection; open more clients for parallel
/// calls.
/// </remarks>
public sealed class AnetClient : IDisposable, IAsyncDisposable
{
    private readonly Credentials _credentials = new();
    private readonly HttpClient _http;

    private AnetClient(AnetClientOptions options)
    {
        Options = options;
        Socket = Transport.ResolveSocket(options.Socket);
        _http = Transport.Open(Socket, _credentials, options);
    }

    /// <summary>The pipe or socket this client is connected to.</summary>
    public string Socket { get; }

    /// <summary>The options this client was made with.</summary>
    public AnetClientOptions Options { get; }

    /// <summary>A client of the service at <paramref name="socket"/>, else <c>ANET_SOCKET</c>, else this account's personal site where one is running, else the platform's default pipe or socket.</summary>
    public static AnetClient Connect(string? socket = null) => new(new AnetClientOptions { Socket = socket });

    /// <summary>A client made with the given options.</summary>
    public static AnetClient Connect(AnetClientOptions options) => new(options);

    /// <summary>Logs the person in on this client's connection.</summary>
    public async Task LoginAsync(string name, string password, CancellationToken cancellationToken = default) =>
        _credentials.Token = await SendAsync(Routes.Login(name, password), cancellationToken).ConfigureAwait(false);

    /// <summary>Ends the person's session; the token is forgotten whatever the service answers.</summary>
    public async Task LogoutAsync(CancellationToken cancellationToken = default)
    {
        try
        {
            await SendAsync(Routes.Logout(), cancellationToken).ConfigureAwait(false);
        }
        finally
        {
            _credentials.Token = null;
        }
    }

    /// <summary>The official OpenAI client over this connection, with retries off; its placeholder key never leaves the process.</summary>
    public OpenAIClient OpenAI() => new(new ApiKeyCredential(Transport.PlaceholderKey), new OpenAIClientOptions
    {
        Endpoint = new Uri(Transport.BaseAddress, "v1"),
        Transport = new HttpClientPipelineTransport(_http),
        RetryPolicy = new ClientRetryPolicy(maxRetries: 0),
        NetworkTimeout = Options.RequestTimeout,
    });

    /// <summary>A chat model of the service, as Microsoft.Extensions.AI's chat client.</summary>
    public IChatClient ChatClient(string model) => OpenAI().GetChatClient(model).AsIChatClient();

    /// <summary>An embedding model of the service, as Microsoft.Extensions.AI's embedding generator.</summary>
    public IEmbeddingGenerator<string, Embedding<float>> EmbeddingGenerator(string model) =>
        OpenAI().GetEmbeddingClient(model).AsIEmbeddingGenerator();

    /// <summary>Each document's score against the query from a reranker of the site, best first (specs/0149).</summary>
    public Task<Reranked> RerankAsync(RerankRequest request, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.Rerank(request), cancellationToken);

    /// <summary>The models of the site.</summary>
    public Task<IReadOnlyList<JsonElement>> ModelsAsync(CancellationToken cancellationToken = default) =>
        SendAsync(Routes.Models(), cancellationToken);

    /// <summary>Loads a model.</summary>
    public Task<JsonElement> LoadModelAsync(string name, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.LoadModel(name), cancellationToken);

    /// <summary>Unloads a model.</summary>
    public Task<JsonElement> UnloadModelAsync(string name, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.UnloadModel(name), cancellationToken);

    /// <summary>The service's status.</summary>
    public Task<JsonElement> StatusAsync(CancellationToken cancellationToken = default) =>
        SendAsync(Routes.Status(), cancellationToken);

    /// <summary>The decision tasks of the site.</summary>
    public Task<IReadOnlyList<JsonElement>> TasksAsync(CancellationToken cancellationToken = default) =>
        SendAsync(Routes.Tasks(), cancellationToken);

    /// <summary>Loads a decision task.</summary>
    public Task<JsonElement> LoadTaskAsync(string task, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.LoadTask(task), cancellationToken);

    /// <summary>Unloads a decision task.</summary>
    public Task<JsonElement> UnloadTaskAsync(string task, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.UnloadTask(task), cancellationToken);

    /// <summary>The task's decision on one case.</summary>
    public Task<Decision> DecideAsync(string task, JsonObject item, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.Decide(task, item), cancellationToken);

    /// <summary>Waits until the explanation of a decision sent to a person is written or has failed.</summary>
    public Task<Explanation> ExplanationAsync(string task, string decisionId, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.Explanation(task, decisionId), cancellationToken);

    /// <summary>A person's action on a decision; <paramref name="assignee"/> is required for Reassign and refused otherwise.</summary>
    public Task ActAsync(
        string task,
        string decisionId,
        DecisionAction action,
        string? assignee = null,
        string? comment = null,
        CancellationToken cancellationToken = default) =>
        SendAsync(Routes.Act(task, decisionId, action, assignee, comment), cancellationToken);

    /// <summary>The decision records, from and to the given sequence numbers.</summary>
    public Task<JsonElement> RecordsAsync(long? fromSeq = null, long? toSeq = null, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.Records(fromSeq, toSeq), cancellationToken);

    /// <summary>The typed-decision models of the site.</summary>
    public Task<IReadOnlyList<JsonElement>> TypedModelsAsync(CancellationToken cancellationToken = default) =>
        SendAsync(Routes.TypedModels(), cancellationToken);

    /// <summary>Loads a typed-decision model.</summary>
    public Task<JsonElement> LoadTypedAsync(string name, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.LoadTyped(name), cancellationToken);

    /// <summary>Unloads a typed-decision model.</summary>
    public Task<JsonElement> UnloadTypedAsync(string name, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.UnloadTyped(name), cancellationToken);

    /// <summary>The typed model's answers to the questions about one state; build questions with <see cref="Question"/>.</summary>
    public Task<TypedDecision> DecideTypedAsync(
        string model,
        JsonNode state,
        IReadOnlyDictionary<string, JsonObject> questions,
        CancellationToken cancellationToken = default) =>
        SendAsync(Routes.DecideTyped(model, state, questions), cancellationToken);

    /// <summary>A person's action on one typed answer; <paramref name="assignee"/> is required for Reassign and refused otherwise.</summary>
    public Task ActTypedAsync(
        string model,
        string decisionId,
        DecisionAction action,
        string? assignee = null,
        string? comment = null,
        CancellationToken cancellationToken = default) =>
        SendAsync(Routes.ActTyped(model, decisionId, action, assignee, comment), cancellationToken);

    private async Task<T> SendAsync<T>(Call<T> call, CancellationToken cancellationToken)
    {
        using var bounded = CancellationTokenSource.CreateLinkedTokenSource(cancellationToken);
        bounded.CancelAfter(Options.RequestTimeout);
        using var request = new HttpRequestMessage(call.Method, call.Path);
        if (call.Body is not null)
        {
            request.Content = JsonContent.Create(call.Body);
        }
        int status;
        string? reason;
        string text;
        try
        {
            using var response = await _http.SendAsync(request, bounded.Token).ConfigureAwait(false);
            status = (int)response.StatusCode;
            reason = response.ReasonPhrase;
            text = await response.Content.ReadAsStringAsync(bounded.Token).ConfigureAwait(false);
        }
        catch (HttpRequestException error) when (error.InnerException is AnetException { Code: Credentials.SessionEnded } ended)
        {
            throw ended;
        }
        catch (HttpRequestException error)
        {
            throw new AnetException(null, null, $"could not reach the service at {Socket}: {error.Message}", error);
        }
        // The handler reports its connect timeout as a cancellation too.
        catch (OperationCanceledException error) when (error.InnerException is TimeoutException && !cancellationToken.IsCancellationRequested)
        {
            throw new AnetException(null, null, $"could not reach the service at {Socket}: nothing accepted the connection within {Options.ConnectTimeout}", error);
        }
        catch (OperationCanceledException error) when (!cancellationToken.IsCancellationRequested)
        {
            throw new AnetException(null, null, $"the service at {Socket} did not answer within {Options.RequestTimeout}", error);
        }
        if (status is < 200 or > 299)
        {
            throw AnetException.FromBody(status, reason, text);
        }
        if (text.Length == 0)
        {
            return call.Read(null);
        }
        using var document = JsonDocument.Parse(text);
        return call.Read(document.RootElement.Clone());
    }

    /// <summary>Closes the connection, which ends a logged-in person's session.</summary>
    public void Dispose() => _http.Dispose();

    /// <inheritdoc cref="Dispose"/>
    public ValueTask DisposeAsync()
    {
        Dispose();
        return ValueTask.CompletedTask;
    }
}
