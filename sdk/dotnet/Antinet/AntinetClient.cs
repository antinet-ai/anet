using System.ClientModel;
using System.ClientModel.Primitives;
using System.Net.Http.Json;
using System.Text.Json;
using System.Text.Json.Nodes;
using Microsoft.Extensions.AI;
using OpenAI;

namespace Antinet;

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
public sealed class AntinetClient : IDisposable, IAsyncDisposable
{
    private readonly Credentials _credentials = new();
    private readonly HttpClient _http;

    private AntinetClient(AntinetClientOptions options)
    {
        Options = options;
        Socket = Transport.ResolveSocket(options.Socket);
        _http = Transport.Open(Socket, _credentials, options);
    }

    /// <summary>The pipe or socket this client is connected to.</summary>
    public string Socket { get; }

    /// <summary>The options this client was made with.</summary>
    public AntinetClientOptions Options { get; }

    /// <summary>A client of the service at <paramref name="socket"/>, else <c>ANET_SOCKET</c>, else this account's personal site where one is running, else the platform's default pipe or socket.</summary>
    public static AntinetClient Connect(string? socket = null) => new(new AntinetClientOptions { Socket = socket });

    /// <summary>A client made with the given options.</summary>
    public static AntinetClient Connect(AntinetClientOptions options) => new(options);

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

    /// <summary>Unloads the model unless it is answering a request, which the service refuses with 409 <c>model_answering</c>.</summary>
    public Task<JsonElement> UnloadIdleModelAsync(string name, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.UnloadIdleModel(name), cancellationToken);

    /// <summary>Removes every stored version of the model.</summary>
    public Task<JsonElement> RemoveModelAsync(string name, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.RemoveModel(name), cancellationToken);

    /// <summary>What the model would take of the site's memory with this context: <c>estimated_bytes</c> beside <c>budget_bytes</c>. Changes nothing.</summary>
    public Task<JsonElement> JudgeModelContextAsync(string name, int contextTokens, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.JudgeModelContext(name, contextTokens), cancellationToken);

    /// <summary>Gives the model limits of its own from its next load on; the answer holds the <c>earlier</c> ones.</summary>
    public Task<JsonElement> SetModelLimitsAsync(string name, ModelLimits limits, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.SetModelLimits(name, limits), cancellationToken);

    /// <summary>Goes back to the site's limits for the model.</summary>
    public Task<JsonElement> ResetModelLimitsAsync(string name, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.ResetModelLimits(name), cancellationToken);

    /// <summary>The folders, database files and programs the site's models answer from.</summary>
    public Task<IReadOnlyList<JsonElement>> ConnectionsAsync(CancellationToken cancellationToken = default) =>
        SendAsync(Routes.Connections(), cancellationToken);

    /// <summary>Connects a folder or a database file by its whole path on the service's machine. Without <paramref name="users"/>, a new connection is the caller's alone and an earlier one keeps its users.</summary>
    public Task<JsonElement> ConnectPathAsync(string name, string path, ConnectionUsers? users = null, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.ConnectPath(name, path, users), cancellationToken);

    /// <summary>Connects a program by its command with whole paths, and the folders it reads. It answers nothing until it is approved.</summary>
    public Task<JsonElement> ConnectProgramAsync(
        string name,
        IReadOnlyList<string> command,
        IReadOnlyList<string>? reads = null,
        ConnectionUsers? users = null,
        CancellationToken cancellationToken = default) =>
        SendAsync(Routes.ConnectProgram(name, command, reads, users), cancellationToken);

    /// <summary>Starts a connected program and answers what it is now: its <c>fingerprint</c>, its <c>tools</c> and the <c>changes</c> since its approval.</summary>
    public Task<JsonElement> ConnectedProgramAsync(string name, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.ConnectedProgram(name), cancellationToken);

    /// <summary>Approves a connected program as it was shown under <paramref name="fingerprint"/>.</summary>
    public Task<JsonElement> ApproveConnectionAsync(string name, string fingerprint, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.ApproveConnection(name, fingerprint), cancellationToken);

    /// <summary>Removes a connection.</summary>
    public Task<JsonElement> RemoveConnectionAsync(string name, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.RemoveConnection(name), cancellationToken);

    /// <summary>The people of a company site and the roles each holds.</summary>
    public Task<IReadOnlyList<JsonElement>> PeopleAsync(CancellationToken cancellationToken = default) =>
        SendAsync(Routes.People(), cancellationToken);

    /// <summary>Adds a person; <paramref name="roles"/> are <c>operator</c>, <c>engineer</c>, <c>admin</c> or the standard role names.</summary>
    public Task AddPersonAsync(string name, string password, IReadOnlyList<string> roles, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.AddPerson(name, password, roles), cancellationToken);

    /// <summary>Replaces the roles the person holds.</summary>
    public Task SetPersonRolesAsync(string name, IReadOnlyList<string> roles, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.SetPersonRoles(name, roles), cancellationToken);

    /// <summary>Removes a person.</summary>
    public Task RemovePersonAsync(string name, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.RemovePerson(name), cancellationToken);

    /// <summary>The programs of a company site and the accounts that sign in as each.</summary>
    public Task<IReadOnlyList<JsonElement>> ProgramsAsync(CancellationToken cancellationToken = default) =>
        SendAsync(Routes.Programs(), cancellationToken);

    /// <summary>Whatever runs as <paramref name="account"/>, <c>{"os": "unix", "uid": 1000}</c> or <c>{"os": "windows", "sid": "S-1-..."}</c>, signs in as the program.</summary>
    public Task AddProgramAsync(string name, JsonObject account, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.AddProgram(name, account), cancellationToken);

    /// <summary>Removes a program.</summary>
    public Task RemoveProgramAsync(string name, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.RemoveProgram(name), cancellationToken);

    /// <summary>Opens the address for editors on a personal site's machine, moves it to <paramref name="port"/> or replaces its key; the answer holds the <c>key</c> when one was made.</summary>
    public Task<JsonElement> OpenEditorAddressAsync(int? port = null, bool newKey = false, CancellationToken cancellationToken = default) =>
        SendAsync(Routes.OpenEditorAddress(port, newKey), cancellationToken);

    /// <summary>Closes the address and forgets its key. Answers whether it was open.</summary>
    public Task<bool> CloseEditorAddressAsync(CancellationToken cancellationToken = default) =>
        SendAsync(Routes.CloseEditorAddress(), cancellationToken);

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
        catch (HttpRequestException error) when (error.InnerException is AntinetException { Code: Credentials.SessionEnded } ended)
        {
            throw ended;
        }
        catch (HttpRequestException error)
        {
            throw new AntinetException(null, null, $"could not reach the service at {Socket}: {error.Message}", error);
        }
        // The handler reports its connect timeout as a cancellation too.
        catch (OperationCanceledException error) when (error.InnerException is TimeoutException && !cancellationToken.IsCancellationRequested)
        {
            throw new AntinetException(null, null, $"could not reach the service at {Socket}: nothing accepted the connection within {Options.ConnectTimeout}", error);
        }
        catch (OperationCanceledException error) when (!cancellationToken.IsCancellationRequested)
        {
            throw new AntinetException(null, null, $"the service at {Socket} did not answer within {Options.RequestTimeout}", error);
        }
        if (status is < 200 or > 299)
        {
            throw AntinetException.FromBody(status, reason, text);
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
