using Microsoft.Extensions.AI;
using OpenAI.Chat;
using AiChatMessage = Microsoft.Extensions.AI.ChatMessage;
using ChatFinishReason = Microsoft.Extensions.AI.ChatFinishReason;

namespace Antinet.Tests;

/// <summary>
/// Chat through Microsoft.Extensions.AI and the OpenAI client over the
/// socket (specs/0057, CS-1, CS-2, CS-4, CS-8, CS-11, CS-15), as the bound
/// program and as a logged-in person.
/// </summary>
/// <remarks>
/// These tests cannot ask the test model not to think, as the Python and
/// Node tests do, because the .NET clients set extra request fields only
/// through an experimental API. They check what reaches the service and
/// comes back, not what the model says.
/// </remarks>
[Trait("Category", "chat")]
public sealed class ChatTests
{
    private const string Question = "Describe a boiler feed pump in one sentence.";

    private static CancellationToken Cancellation => TestContext.Current.CancellationToken;

    private static string Model => Settings.Get("ANET_TEST_MODEL_NAME");

    [Fact]
    public async Task TheProgramChatsStreamsAndCallsAToolThroughTheChatClient()
    {
        await using var client = AntinetClient.Connect();
        var chat = client.ChatClient(Model);
        var options = new ChatOptions { MaxOutputTokens = 64, Temperature = 0 };

        var answered = await chat.GetResponseAsync(Question, options, Cancellation);
        Assert.False(string.IsNullOrWhiteSpace(answered.Text));
        Assert.True(answered.Usage?.OutputTokenCount <= 64);

        var streamed = new System.Text.StringBuilder();
        ChatFinishReason? finish = null;
        await foreach (var update in chat.GetStreamingResponseAsync(Question, options, Cancellation))
        {
            streamed.Append(update.Text);
            finish = update.FinishReason ?? finish;
        }
        Assert.False(string.IsNullOrWhiteSpace(streamed.ToString()));
        Assert.True(finish == ChatFinishReason.Stop || finish == ChatFinishReason.Length, $"finish was {finish}");

        // The chat client cannot turn the test model's thinking off, as the
        // other SDKs' tests do, so the call gets room to think first: on an
        // x86 CPU 64 tokens ended inside the thinking.
        var weather = AIFunctionFactory.Create((string city) => $"Sunny in {city}", "get_weather", "The current weather in a city");
        var called = await chat.GetResponseAsync(
            [new AiChatMessage(ChatRole.User, "What is the weather in Izmir?")],
            new ChatOptions { Tools = [weather], ToolMode = ChatToolMode.RequireAny, MaxOutputTokens = 512, Temperature = 0 },
            Cancellation);
        var call = called.Messages.SelectMany(message => message.Contents).OfType<FunctionCallContent>().First();
        Assert.Equal("get_weather", call.Name);
        Assert.True(call.Arguments?.ContainsKey("city"));
    }

    [Fact]
    public async Task TheOpenAiClientCompletesWithItsPlaceholderKeyStripped()
    {
        await using var client = AntinetClient.Connect();
        ChatCompletion completion = await client.OpenAI().GetChatClient(Model).CompleteChatAsync(
            [new UserChatMessage(Question)],
            new ChatCompletionOptions { MaxOutputTokenCount = 8 },
            Cancellation);
        Assert.NotEmpty(completion.Content);
    }

    [Fact]
    public async Task APersonsSessionOutlivesAnIdleConnection()
    {
        await using var client = AntinetClient.Connect();
        await client.LoginAsync(Settings.Get("ANET_TEST_PERSON"), Settings.Get("ANET_TEST_PASSWORD"), Cancellation);
        Assert.True((await client.StatusAsync(Cancellation)).GetProperty("threads").GetInt32() >= 1);
        // .NET drops an idle pooled connection after one minute by default,
        // which would end the person's session.
        await Task.Delay(TimeSpan.FromSeconds(61), Cancellation);
        Assert.True((await client.StatusAsync(Cancellation)).GetProperty("threads").GetInt32() >= 1);
        var answered = await client.ChatClient(Model).GetResponseAsync(Question, new ChatOptions { MaxOutputTokens = 4 }, Cancellation);
        Assert.NotEmpty(answered.Messages);
        await client.LogoutAsync(Cancellation);
    }

    [Fact]
    public async Task RefusalsAreAntinetExceptionsWithTheServiceCode()
    {
        await using var client = AntinetClient.Connect();
        var wrongPassword = await Assert.ThrowsAsync<AntinetException>(
            () => client.LoginAsync(Settings.Get("ANET_TEST_PERSON"), "not the password", Cancellation));
        Assert.Equal(401, wrongPassword.Status);
        var unknownTask = await Assert.ThrowsAsync<AntinetException>(() => client.LoadTaskAsync("no-such-task", Cancellation));
        Assert.Contains(unknownTask.Status, new int?[] { 404, 503 });
        Assert.False(string.IsNullOrEmpty(unknownTask.Code));
    }

    // CS-10: the service keeps one free pipe instance on Windows, so clients
    // that connect together find every instance busy and must wait for the
    // next one; every one must still be served.
    [Fact]
    public async Task ClientsThatFindEveryPipeInstanceBusyAreStillServed()
    {
        var answers = await Task.WhenAll(Enumerable.Range(0, 24).Select(async _ =>
        {
            await using var client = AntinetClient.Connect();
            return await client.StatusAsync(Cancellation);
        }));
        Assert.Equal(24, answers.Length);
        Assert.All(answers, answer => Assert.True(answer.GetProperty("threads").GetInt64() >= 1));
    }

    [Fact]
    public async Task ARequestPastItsBoundIsAnAntinetException()
    {
        // A load of the unloaded model takes about a second. A status answer
        // can come back before a 1 ms bound fires on Windows, whose timers
        // tick about every 15.6 ms.
        await using (var unloading = AntinetClient.Connect())
        {
            await unloading.UnloadModelAsync(Model, Cancellation);
        }
        await using var client = AntinetClient.Connect(new AntinetClientOptions { RequestTimeout = TimeSpan.FromMilliseconds(1) });
        var late = await Assert.ThrowsAsync<AntinetException>(() => client.LoadModelAsync(Model, Cancellation));
        Assert.Contains("did not answer within", late.Message, StringComparison.Ordinal);
    }
}
