using System.Net;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Antinet.Tests;

/// <summary>
/// The parts of the SDK that need no service (specs/0057, CS-1, CS-2, CS-6
/// to CS-9, CS-11, CS-15): the error shapes, as the service's own tests
/// record them, the strict readers, the action checks, the question builders,
/// the credentials and where the socket is found (and specs/0151, QIN-4,
/// QIN-9, QIN-10);
/// and the rerank request and answer (specs/0149, RRK-15).
/// </summary>
[Trait("Category", "unit")]
public sealed class UnitTests
{
    [Fact]
    public void EveryErrorShapeGivesTheServiceCodeAndMessage()
    {
        var openAiFamily = AntinetException.FromBody(401, "Unauthorized", """{"error": {"message": "no binding", "type": "unbound_peer", "code": 401}}""");
        Assert.Equal((401, "unbound_peer", "no binding"), (openAiFamily.Status, openAiFamily.Code, openAiFamily.Message));
        var responses = AntinetException.FromBody(400, "Bad Request", """{"error": {"message": "too long", "type": "invalid_request_error", "param": "input", "code": "bound"}}""");
        Assert.Equal(("bound", "too long"), (responses.Code, responses.Message));
        var messages = AntinetException.FromBody(403, "Forbidden", """{"type": "error", "error": {"type": "permission_error", "message": "refused", "code": "refused"}}""");
        Assert.Equal((403, "refused"), (messages.Status, messages.Code));
        var typed = AntinetException.FromBody(409, "Conflict", """{"error": "largha:v1 is not loaded", "code": "MODEL_NOT_LOADED"}""");
        Assert.Equal(("MODEL_NOT_LOADED", "largha:v1 is not loaded"), (typed.Code, typed.Message));
        var plain = AntinetException.FromBody(502, "Bad Gateway", "bad gateway");
        Assert.Equal((502, (string?)null, "bad gateway"), (plain.Status, plain.Code, plain.Message));
    }

    [Fact]
    public void ActionsAreCheckedBeforeAnythingIsSent()
    {
        Assert.Contains("needs the assignee", Assert.Throws<ArgumentException>(() => Routes.Act("task", "id", DecisionAction.Reassign, null, null)).Message);
        Assert.Contains("takes no assignee", Assert.Throws<ArgumentException>(() => Routes.Act("task", "id", DecisionAction.Confirm, "night shift", null)).Message);
        Assert.Throws<ArgumentOutOfRangeException>(() => Routes.Act("task", "id", (DecisionAction)7, null, null));
        var call = Routes.ActTyped("largha:v1", "abc", DecisionAction.Reassign, "night shift", "check the seal");
        Assert.Equal("v1/typed/decisions/abc/actions", call.Path);
        Assert.Equal("""{"model":"largha:v1","action":"reassign","assignee":"night shift","comment":"check the seal"}""", call.Body!.ToJsonString());
    }

    [Fact]
    public void NamesInPathsAreEscaped()
    {
        Assert.Equal("v1/typed/models/largha%3Av1/load", Routes.LoadTyped("largha:v1").Path);
        Assert.Equal("v1/tasks/a%2Fb/decisions", Routes.Decide("a/b", []).Path);
        Assert.Equal("v1/records?from_seq=3", Routes.Records(3, null).Path);
        Assert.Equal("v1/records", Routes.Records(null, null).Path);
    }

    [Fact]
    public void QuestionsAreBuiltAsTheServiceReadsThem()
    {
        var described = new Dictionary<string, string> { ["refund"] = "Wants money back" };
        Assert.Equal("""{"type":"choice","criteria":{"refund":"Wants money back"},"instructions":"What is wanted?"}""",
            Question.Choice(described, "What is wanted?").ToJsonString());
        Assert.Equal("""{"type":"score","criteria":["calm","angry"]}""", Question.Score(["calm", "angry"]).ToJsonString());
        Assert.Equal("""{"type":"noul","instructions":"Urgent?"}""", Question.YesOrNo("Urgent?").ToJsonString());
        Assert.Equal("""{"type":"noul","criteria":{"true":"it is","false":"it is not"}}""", Question.YesOrNo(whenTrue: "it is", whenFalse: "it is not").ToJsonString());
        Assert.Throws<ArgumentException>(() => Question.YesOrNo(whenTrue: "it is"));
    }

    [Fact]
    public void AnswersMissingAFieldOrNamingAnUnknownValueAreRefused()
    {
        JsonElement Parse(string text) => JsonDocument.Parse(text).RootElement;
        const string decision = """{"id": "d", "task": "t", "time": "now", "answer": {"label": "ok"}, "confidence": 0.4, "threshold": 0.5, "route": "to_person", "model": {"digest": "m", "version": 1}, "runtime_digest": "r"}""";
        var read = Read.Decision(Parse(decision));
        Assert.True(read.ToPerson);
        Assert.Null(read.Assignee);
        Assert.Null(read.Attributes);
        Assert.Contains("unknown route", Assert.Throws<FormatException>(() => Read.Decision(Parse(decision.Replace("to_person", "elsewhere", StringComparison.Ordinal)))).Message);
        Assert.Contains("number field confidence", Assert.Throws<FormatException>(() => Read.Decision(Parse(decision.Replace("0.4", "\"high\"", StringComparison.Ordinal)))).Message);
        Assert.Contains("unknown outcome", Assert.Throws<FormatException>(() => Read.Explanation(Parse("""{"id": "d", "outcome": "pending"}"""))).Message);
        Assert.Throws<FormatException>(() => Read.Explanation(Parse("""{"id": "d", "outcome": "written"}""")));
        const string typed = """{"model": "largha:v1", "answers": {"urgent": {"type": "noul", "noul": 0.8}}, "decisions": {"urgent": "abc"}, "state_truncated": false, "usage": {"input_tokens": 12}}""";
        var answer = Read.TypedDecision(Parse(typed)).Answers["urgent"];
        Assert.Equal((QuestionType.Noul, (string?)null, (double?)0.8, (double?)null), (answer.Type, answer.Label, answer.Number, answer.Confidence));
        Assert.Contains("unknown question type", Assert.Throws<FormatException>(() => Read.TypedDecision(Parse(typed.Replace("\"noul\", \"noul\"", "\"rank\", \"rank\"", StringComparison.Ordinal)))).Message);
        Assert.Throws<FormatException>(() => Read.TypedDecision(Parse(typed.Replace("{\"urgent\": \"abc\"}", "{}", StringComparison.Ordinal))));
    }

    [Fact]
    public void ARerankRequestSendsOnlyWhatWasSet()
    {
        var plain = Routes.Rerank(new RerankRequest("seal", ["a", "b"]));
        Assert.Equal((HttpMethod.Post, "v1/rerank"), (plain.Method, plain.Path));
        Assert.Equal("""{"query":"seal","documents":["a","b"],"return_documents":false,"truncate":true}""", plain.Body!.ToJsonString());
        var full = Routes.Rerank(new RerankRequest("seal", ["a"])
        {
            Model = "bge",
            TopN = 3,
            ReturnDocuments = true,
            MaxTokensPerDoc = 128,
            RefuseLongDocuments = true,
        });
        Assert.Equal("""{"model":"bge","query":"seal","documents":["a"],"top_n":3,"return_documents":true,"max_tokens_per_doc":128,"truncate":false}""", full.Body!.ToJsonString());
        Assert.Contains("TopN", Assert.Throws<ArgumentOutOfRangeException>(() => Routes.Rerank(new RerankRequest("seal", ["a"]) { TopN = 0 })).Message);
        Assert.Contains("MaxTokensPerDoc", Assert.Throws<ArgumentOutOfRangeException>(() => Routes.Rerank(new RerankRequest("seal", ["a"]) { MaxTokensPerDoc = -1 })).Message);
        Assert.Throws<ArgumentNullException>(() => Routes.Rerank(new RerankRequest("seal", null!)));
    }

    [Fact]
    public void ARerankAnswerIsReadWithTextOnlyWhereItWasReturned()
    {
        JsonElement Parse(string text) => JsonDocument.Parse(text).RootElement;
        const string answer = """{"object": "list", "model": "bge", "results": [{"index": 1, "relevance_score": 0.9, "truncated": false, "document": {"text": "b"}}, {"index": 0, "relevance_score": 0.1, "truncated": true}], "usage": {"prompt_tokens": 20, "total_tokens": 20, "truncated_documents": 1}}""";
        var reranked = Read.Reranked(Parse(answer));
        Assert.Equal("bge", reranked.Model);
        Assert.Equal(new RerankResult(1, 0.9, false, "b"), reranked.Results[0]);
        Assert.Equal(new RerankResult(0, 0.1, true, null), reranked.Results[1]);
        Assert.Equal(new RerankUsage(20, 20, 1), reranked.Usage);
        Assert.Contains("number field relevance_score", Assert.Throws<FormatException>(() => Read.Reranked(Parse(answer.Replace("0.9", "\"high\"", StringComparison.Ordinal)))).Message);
        Assert.Contains("list-position field index", Assert.Throws<FormatException>(() => Read.Reranked(Parse(answer.Replace("\"index\": 1", "\"index\": -1", StringComparison.Ordinal)))).Message);
        Assert.Contains("field text", Assert.Throws<FormatException>(() => Read.Reranked(Parse(answer.Replace("\"text\": \"b\"", "\"content\": \"b\"", StringComparison.Ordinal)))).Message);
        Assert.Contains("not a list", Assert.Throws<FormatException>(() => Read.Reranked(Parse("""{"model": "bge", "results": {}, "usage": {"prompt_tokens": 0, "total_tokens": 0, "truncated_documents": 0}}"""))).Message);
    }

    /// <summary>
    /// Runs <paramref name="check"/> with <c>HOME</c> and
    /// <c>USERPROFILE</c> set to a new empty folder, <c>ANET_SOCKET</c> unset
    /// and the platform's data folder inside that folder; hands it the folder and the
    /// default site home there, and restores the variables.
    /// </summary>
    private static void InEmptyAccountHome(Action<string, string> check)
    {
        string[] names = ["HOME", "USERPROFILE", "XDG_DATA_HOME", "LOCALAPPDATA", "ANET_SOCKET"];
        var saved = names.Select(Environment.GetEnvironmentVariable).ToArray();
        var accountHome = Directory.CreateTempSubdirectory("anet-home-").FullName;
        try
        {
            Environment.SetEnvironmentVariable("HOME", accountHome);
            Environment.SetEnvironmentVariable("USERPROFILE", accountHome);
            Environment.SetEnvironmentVariable("LOCALAPPDATA", Path.Combine(accountHome, "local"));
            Environment.SetEnvironmentVariable("ANET_SOCKET", null);
            string siteHome;
            if (OperatingSystem.IsMacOS())
            {
                siteHome = Path.Combine(accountHome, "Library", "Application Support", "anet", "site");
            }
            else
            {
                Environment.SetEnvironmentVariable("XDG_DATA_HOME", Path.Combine(accountHome, "data"));
                siteHome = Path.Combine(accountHome, "data", "anet", "site");
            }
            check(accountHome, siteHome);
        }
        finally
        {
            for (var index = 0; index < names.Length; index++)
            {
                Environment.SetEnvironmentVariable(names[index], saved[index]);
            }
            Directory.Delete(accountHome, recursive: true);
        }
    }

    [Fact]
    public void TheSocketIsTheArgumentThenTheVariableThenTheDefault()
    {
        InEmptyAccountHome((_, _) =>
        {
            Environment.SetEnvironmentVariable("ANET_SOCKET", "/run/from-variable.sock");
            Assert.Equal("/run/given.sock", Transport.ResolveSocket("/run/given.sock"));
            Assert.Equal("/run/from-variable.sock", Transport.ResolveSocket(null));
            Environment.SetEnvironmentVariable("ANET_SOCKET", null);
            Assert.Equal(OperatingSystem.IsWindows() ? @"\\.\pipe\anet" : "/var/run/anet/anet.sock", Transport.ResolveSocket(null));
        });
    }

    [Fact]
    public void APersonalSitesSocketComesAfterTheArgumentAndTheVariable()
    {
        Assert.SkipWhen(OperatingSystem.IsWindows(), "a pipe is in no folder; its tests are below");
        InEmptyAccountHome((accountHome, siteHome) =>
        {
            var olderSite = Directory.CreateDirectory(Path.Combine(accountHome, ".anet")).FullName;
            File.WriteAllBytes(Path.Combine(olderSite, "anet.sock"), []);
            Assert.Equal(Path.Combine(olderSite, "anet.sock"), Transport.ResolveSocket(null));

            Directory.CreateDirectory(siteHome);
            Assert.Equal("/var/run/anet/anet.sock", Transport.ResolveSocket(null));
            File.WriteAllBytes(Path.Combine(siteHome, "anet.sock"), []);
            Assert.Equal(Path.Combine(siteHome, "anet.sock"), Transport.ResolveSocket(null));

            Assert.Equal("/run/given.sock", Transport.ResolveSocket("/run/given.sock"));
            Environment.SetEnvironmentVariable("ANET_SOCKET", "/run/from-variable.sock");
            Assert.Equal("/run/from-variable.sock", Transport.ResolveSocket(null));
        });
    }

    [Fact]
    public void APersonalSitesPipeIsNamedByTheFileInItsHome()
    {
        InEmptyAccountHome((accountHome, _) =>
        {
            var data = Path.Combine(accountHome, "local");
            var olderSite = Path.Combine(accountHome, ".anet");
            var site = Path.Combine(data, "anet", "site");
            Assert.Null(PersonalPipe.Find(data, accountHome));
            Assert.Null(PersonalPipe.Find(null, null));
            Assert.Null(PersonalPipe.Find("relative", "relative"));

            Directory.CreateDirectory(olderSite);
            File.WriteAllText(Path.Combine(olderSite, "anet.pipe"), @"\\.\pipe\anet-older");
            Assert.Equal(@"\\.\pipe\anet-older", PersonalPipe.Find(data, accountHome));
            Assert.Equal(@"\\.\pipe\anet-older", PersonalPipe.Find(null, accountHome));

            Directory.CreateDirectory(site);
            Assert.Null(PersonalPipe.Find(data, accountHome));
            File.WriteAllText(Path.Combine(site, "anet.pipe"), @"\\.\PIPE\anet-S-1-5-21-7");
            Assert.Equal(@"\\.\PIPE\anet-S-1-5-21-7", PersonalPipe.Find(data, accountHome));
        });
    }

    [Fact]
    public void AFileThatNamesNoLocalPipeIsAnErrorNamingIt()
    {
        InEmptyAccountHome((accountHome, _) =>
        {
            var site = Directory.CreateDirectory(Path.Combine(accountHome, "anet", "site")).FullName;
            byte[][] damaged =
            [
                [],
                "anet"u8.ToArray(),
                @"\\server\pipe\anet"u8.ToArray(),
                @"\\.\pipe\"u8.ToArray(),
                @"\\.\pipe\.."u8.ToArray(),
                @"\\.\pipe\..\UNC\server\pipe\anet"u8.ToArray(),
                @"\\.\pipe\a/../b"u8.ToArray(),
                "\\\\.\\pipe\\anet\n"u8.ToArray(),
                "\ufeff\\\\.\\pipe\\anet"u8.ToArray(),
                [.. @"\\.\pipe\"u8, 0xff],
                [.. @"\\.\pipe\"u8, .. Enumerable.Repeat((byte)'a', 1024)],
            ];
            foreach (var contents in damaged)
            {
                File.WriteAllBytes(Path.Combine(site, "anet.pipe"), contents);
                Assert.Contains("anet.pipe", Assert.Throws<AntinetException>(() => PersonalPipe.Find(accountHome, null)).Message);
            }
        });
    }

    [Fact]
    public void TheXdgVariableCountsOnlyWhenAbsolute()
    {
        Assert.SkipWhen(OperatingSystem.IsWindows(), "the XDG folders are read only on Linux and other Unix");
        Assert.Equal("/data", Transport.XdgDataFolder("/data", "/home/person"));
        Assert.Equal("/home/person/.local/share", Transport.XdgDataFolder("relative", "/home/person"));
        Assert.Equal("/home/person/.local/share", Transport.XdgDataFolder(null, "/home/person"));
    }

    [Fact]
    public void OnlyTheLoggedInPersonsTokenReachesTheWire()
    {
        var credentials = new Credentials();
        using var request = new HttpRequestMessage(HttpMethod.Get, "http://anet/v1/models");
        request.Headers.Add("Authorization", "Bearer anet");
        request.Headers.Add("x-api-key", "anet");
        CredentialHandler.Authorise(request, credentials);
        Assert.Null(request.Headers.Authorization);
        Assert.False(request.Headers.Contains("x-api-key"));
        credentials.Token = "abc";
        CredentialHandler.Authorise(request, credentials);
        Assert.Equal("Bearer abc", request.Headers.Authorization!.ToString());
    }

    [Fact]
    public void TheBoundsDefaultToThoseOfTheOtherSdks()
    {
        var options = new AntinetClientOptions();
        Assert.Equal(TimeSpan.FromSeconds(600), options.RequestTimeout);
        Assert.Equal(TimeSpan.FromSeconds(10), options.ConnectTimeout);
    }

    [Fact]
    public async Task AMissingSocketIsAnAntinetExceptionNamingIt()
    {
        var missing = Path.Combine(Directory.CreateTempSubdirectory("anet-").FullName, "missing.sock");
        await using var client = AntinetClient.Connect(missing);
        var refused = await Assert.ThrowsAsync<AntinetException>(() => client.StatusAsync(TestContext.Current.CancellationToken));
        Assert.Null(refused.Status);
        Assert.Contains($"could not reach the service at {missing}", refused.Message, StringComparison.Ordinal);
        Assert.IsType<HttpRequestException>(refused.InnerException);
    }

    [Fact]
    public async Task AMissingPipeIsReportedWithTheConnectTimeout()
    {
        Assert.SkipUnless(OperatingSystem.IsWindows(), "named pipes are the Windows transport");
        var missing = $@"\\.\pipe\anet-missing-{Guid.NewGuid():N}";
        await using var client = AntinetClient.Connect(new AntinetClientOptions { Socket = missing, ConnectTimeout = TimeSpan.FromSeconds(1) });
        var refused = await Assert.ThrowsAsync<AntinetException>(() => client.StatusAsync(TestContext.Current.CancellationToken));
        Assert.Null(refused.Status);
        Assert.Contains($"could not reach the service at {missing}", refused.Message, StringComparison.Ordinal);
        Assert.Contains("00:00:01", refused.Message, StringComparison.Ordinal);
    }
}
