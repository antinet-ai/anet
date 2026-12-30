using System.Net.Sockets;
using System.Text;

namespace Antinet.Tests;

/// <summary>
/// A logged-in session lives on one connection (specs/0144, LCF-17): when the
/// service closes that connection, the client drops the token instead of
/// sending it on the next connection, and <see cref="AntinetClient.LogoutAsync"/>
/// forgets the token whatever the service answers. A Unix socket that answers
/// what each test scripts stands in for the service.
/// </summary>
[Trait("Category", "unit")]
public sealed class SessionTests
{
    private sealed record Answer(int Status, string Body, bool Close);

    /// <summary>Answers each request with the next scripted answer and records each request's head, per connection.</summary>
    private sealed class ScriptedService : IDisposable
    {
        private readonly Socket _listener = new(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified);
        private readonly Queue<Answer> _answers;
        private readonly Task _serving;

        public ScriptedService(params Answer[] answers)
        {
            _answers = new Queue<Answer>(answers);
            var folder = Directory.CreateTempSubdirectory("anet");
            Path = System.IO.Path.Combine(folder.FullName, "s.sock");
            _listener.Bind(new UnixDomainSocketEndPoint(Path));
            _listener.Listen();
            _serving = Task.Run(ServeAsync);
        }

        public string Path { get; }

        public List<List<string>> Connections { get; } = [];

        private async Task ServeAsync()
        {
            while (_answers.Count > 0)
            {
                using var connection = await _listener.AcceptAsync();
                var heads = new List<string>();
                lock (Connections)
                {
                    Connections.Add(heads);
                }
                var received = new StringBuilder();
                var buffer = new byte[4096];
                while (_answers.Count > 0)
                {
                    var text = received.ToString();
                    var headEnd = text.IndexOf("\r\n\r\n", StringComparison.Ordinal);
                    var requestEnd = headEnd < 0 ? -1 : RequestEnd(text, headEnd);
                    if (requestEnd < 0)
                    {
                        var count = await connection.ReceiveAsync(buffer);
                        if (count == 0)
                        {
                            break;
                        }
                        received.Append(Encoding.Latin1.GetString(buffer, 0, count));
                        continue;
                    }
                    var head = text[..headEnd].ToLowerInvariant();
                    received.Remove(0, requestEnd);
                    lock (Connections)
                    {
                        heads.Add(head);
                    }
                    var answer = _answers.Dequeue();
                    var payload = Encoding.UTF8.GetBytes(answer.Body);
                    await connection.SendAsync(Encoding.ASCII.GetBytes(
                        $"HTTP/1.1 {answer.Status} X\r\ncontent-type: application/json\r\ncontent-length: {payload.Length}\r\n\r\n"));
                    await connection.SendAsync(payload);
                    if (answer.Close)
                    {
                        break;
                    }
                }
            }
        }

        /// <summary>Where the request whose head ends at <paramref name="headEnd"/> ends, or -1 while its body is incomplete; a JSON body is sent chunked.</summary>
        private static int RequestEnd(string text, int headEnd)
        {
            var head = text[..headEnd];
            var bodyStart = headEnd + 4;
            if (head.Contains("transfer-encoding: chunked", StringComparison.OrdinalIgnoreCase))
            {
                var lastChunk = text.IndexOf("0\r\n\r\n", bodyStart, StringComparison.Ordinal);
                return lastChunk < 0 ? -1 : lastChunk + 5;
            }
            var end = bodyStart + ContentLength(head);
            return text.Length < end ? -1 : end;
        }

        private static int ContentLength(string head)
        {
            foreach (var line in head.Split("\r\n"))
            {
                if (line.StartsWith("content-length:", StringComparison.OrdinalIgnoreCase))
                {
                    return int.Parse(line["content-length:".Length..].Trim(), System.Globalization.CultureInfo.InvariantCulture);
                }
            }
            return 0;
        }

        public void Dispose() => _listener.Dispose();
    }

    [Fact]
    public async Task AReconnectDropsTheTokenAndRefusesTheRequestThatNeededIt()
    {
        Assert.SkipWhen(OperatingSystem.IsWindows(), "the stand-in service listens on a Unix socket");
        using var service = new ScriptedService(
            new Answer(200, """{"token": "abc"}""", Close: true),
            new Answer(200, """{"status": "ok"}""", Close: false));
        await using var client = AntinetClient.Connect(service.Path);
        await client.LoginAsync("ana", "password", TestContext.Current.CancellationToken);
        // The service's close reaches the client before its next request.
        await Task.Delay(50, TestContext.Current.CancellationToken);
        var refused = await Assert.ThrowsAsync<AntinetException>(() => client.StatusAsync(TestContext.Current.CancellationToken));
        Assert.Equal("session_ended", refused.Code);
        var status = await client.StatusAsync(TestContext.Current.CancellationToken);
        Assert.Equal("ok", status.GetProperty("status").GetString());
        lock (service.Connections)
        {
            Assert.Equal(2, service.Connections.Count);
            Assert.DoesNotContain("authorization", service.Connections[1][0]);
        }
    }

    [Fact]
    public async Task ARefusedLogoutStillForgetsTheToken()
    {
        Assert.SkipWhen(OperatingSystem.IsWindows(), "the stand-in service listens on a Unix socket");
        using var service = new ScriptedService(
            new Answer(200, """{"token": "abc"}""", Close: false),
            new Answer(401, """{"error": {"message": "the session has ended", "type": "session_ended", "code": 401}}""", Close: false),
            new Answer(200, """{"status": "ok"}""", Close: false));
        await using var client = AntinetClient.Connect(service.Path);
        await client.LoginAsync("ana", "password", TestContext.Current.CancellationToken);
        var refused = await Assert.ThrowsAsync<AntinetException>(() => client.LogoutAsync(TestContext.Current.CancellationToken));
        Assert.Equal("session_ended", refused.Code);
        await client.StatusAsync(TestContext.Current.CancellationToken);
        lock (service.Connections)
        {
            Assert.Contains("authorization: bearer abc", service.Connections[0][1]);
            Assert.DoesNotContain("authorization", service.Connections[0][2]);
        }
    }
}
