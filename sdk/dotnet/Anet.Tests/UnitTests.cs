using System.Net;
using System.Text.Json;
using System.Text.Json.Nodes;

namespace Anet.Tests;

/// <summary>
/// The parts of the SDK that need no service (specs/0057, CS-1, CS-2, CS-6
/// to CS-9, CS-11, CS-15): the error shapes, as the service's own tests
/// record them, the strict readers, the action checks, the question builders,
/// the credentials and where the socket is found.
/// </summary>
[Trait("Category", "unit")]
public sealed class UnitTests
{
    [Fact]
    public void EveryErrorShapeGivesTheServiceCodeAndMessage()
    {
        var openAiFamily = AnetException.FromBody(401, "Unauthorized", """{"error": {"message": "no binding", "type": "unbound_peer", "code": 401}}""");
        Assert.Equal((401, "unbound_peer", "no binding"), (openAiFamily.Status, openAiFamily.Code, openAiFamily.Message));
        var responses = AnetException.FromBody(400, "Bad Request", """{"error": {"message": "too long", "type": "invalid_request_error", "param": "input", "code": "bound"}}""");
        Assert.Equal(("bound", "too long"), (responses.Code, responses.Message));
        var messages = AnetException.FromBody(403, "Forbidden", """{"type": "error", "error": {"type": "permission_error", "message": "refused", "code": "refused"}}""");
        Assert.Equal((403, "refused"), (messages.Status, messages.Code));
        var typed = AnetException.FromBody(409, "Conflict", """{"error": "largha:v1 is not loaded", "code": "MODEL_NOT_LOADED"}""");
        Assert.Equal(("MODEL_NOT_LOADED", "largha:v1 is not loaded"), (typed.Code, typed.Message));
        var plain = AnetException.FromBody(502, "Bad Gateway", "bad gateway");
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
    public void TheSocketIsTheArgumentThenTheVariableThenTheDefault()
    {
        var saved = Environment.GetEnvironmentVariable("ANET_SOCKET");
        try
        {
            Environment.SetEnvironmentVariable("ANET_SOCKET", "/run/from-variable.sock");
            Assert.Equal("/run/given.sock", Transport.ResolveSocket("/run/given.sock"));
            Assert.Equal("/run/from-variable.sock", Transport.ResolveSocket(null));
            Environment.SetEnvironmentVariable("ANET_SOCKET", null);
            Assert.Equal(OperatingSystem.IsWindows() ? @"\\.\pipe\anet" : "/var/run/anet/anet.sock", Transport.ResolveSocket(null));
        }
        finally
        {
            Environment.SetEnvironmentVariable("ANET_SOCKET", saved);
        }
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
        var options = new AnetClientOptions();
        Assert.Equal(TimeSpan.FromSeconds(600), options.RequestTimeout);
        Assert.Equal(TimeSpan.FromSeconds(10), options.ConnectTimeout);
    }

    [Fact]
    public async Task AMissingSocketIsAnAnetExceptionNamingIt()
    {
        var missing = Path.Combine(Directory.CreateTempSubdirectory("anet-").FullName, "missing.sock");
        await using var client = AnetClient.Connect(missing);
        var refused = await Assert.ThrowsAsync<AnetException>(() => client.StatusAsync(TestContext.Current.CancellationToken));
        Assert.Null(refused.Status);
        Assert.Contains($"could not reach the service at {missing}", refused.Message, StringComparison.Ordinal);
        Assert.IsType<HttpRequestException>(refused.InnerException);
    }
}
