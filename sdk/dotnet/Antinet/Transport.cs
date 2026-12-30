using System.IO.Pipes;
using System.Net.Http.Headers;
using System.Net.Sockets;
using System.Security.Principal;

namespace Antinet;

/// <summary>The token of the person logged in on a client's connection.</summary>
internal sealed class Credentials
{
    internal const string SessionEnded = "session_ended";

    public volatile string? Token;

    /// <summary>
    /// Called as a connection opens: a token belongs to an earlier one, whose
    /// close ended the person's session, so it is dropped and the request that
    /// asked for the connection is refused (specs/0144, LCF-17).
    /// </summary>
    internal AntinetException? EndSessionForNewConnection()
    {
        if (Interlocked.Exchange(ref Token, null) is null)
        {
            return null;
        }
        return new AntinetException(
            null,
            SessionEnded,
            "the connection that held the logged-in session closed, and the session ended with it; log in again");
    }
}

/// <summary>
/// The last code before the wire (specs/0057, CS-2): it strips whatever
/// <c>Authorization</c> or <c>x-api-key</c> a caller added, and sends the
/// logged-in person's token, or nothing, so the service knows a program by
/// its account.
/// </summary>
internal sealed class CredentialHandler(Credentials credentials, HttpMessageHandler inner) : DelegatingHandler(inner)
{
    internal static void Authorise(HttpRequestMessage request, Credentials credentials)
    {
        request.Headers.Authorization = null;
        request.Headers.Remove("x-api-key");
        var token = credentials.Token;
        if (token is not null)
        {
            request.Headers.Authorization = new AuthenticationHeaderValue("Bearer", token);
        }
    }

    protected override HttpResponseMessage Send(HttpRequestMessage request, CancellationToken cancellationToken)
    {
        Authorise(request, credentials);
        return base.Send(request, cancellationToken);
    }

    protected override Task<HttpResponseMessage> SendAsync(HttpRequestMessage request, CancellationToken cancellationToken)
    {
        Authorise(request, credentials);
        return base.SendAsync(request, cancellationToken);
    }
}

internal static class Transport
{
    internal const string UnixSocket = "/var/run/anet/anet.sock";
    internal const string WindowsPipe = @"\\.\pipe\anet";

    internal static readonly Uri BaseAddress = new("http://anet/");

    // The OpenAI client refuses to start without a key; this one never
    // leaves the process, because CredentialHandler removes it (CS-15).
    internal const string PlaceholderKey = "anet";

    internal const string PersonalSocket = "anet.sock";

    // Where personal sites lived before specs/0151.
    private const string OlderSiteFolder = ".anet";

    /// <summary>
    /// <paramref name="socket"/>, else <c>ANET_SOCKET</c>, else the personal
    /// site's socket or pipe where its default home has one, else the
    /// platform's default (specs/0151, QIN-4, QIN-9).
    /// </summary>
    internal static string ResolveSocket(string? socket)
    {
        if (!string.IsNullOrEmpty(socket))
        {
            return socket;
        }
        var fromEnvironment = Environment.GetEnvironmentVariable("ANET_SOCKET");
        if (!string.IsNullOrEmpty(fromEnvironment))
        {
            return fromEnvironment;
        }
        if (OperatingSystem.IsWindows())
        {
            return PersonalPipe.Find(
                Environment.GetEnvironmentVariable("LOCALAPPDATA"),
                Environment.GetEnvironmentVariable("USERPROFILE")) ?? WindowsPipe;
        }
        return FindPersonalSocket() ?? UnixSocket;
    }

    private static string? FindPersonalSocket()
    {
        // On Unix this is $HOME, else the account's entry in the password
        // database, else empty.
        var accountHome = Environment.GetFolderPath(Environment.SpecialFolder.UserProfile);
        if (string.IsNullOrEmpty(accountHome))
        {
            return null;
        }
        var socket = Path.Combine(DefaultSiteHome(accountHome), PersonalSocket);
        return Path.Exists(socket) ? socket : null;
    }

    /// <summary>
    /// Where a personal site lives when nothing names it (specs/0151, QIN-1,
    /// QIN-2): <c>anet/site</c> in the platform's folder for program data,
    /// unless only an older <c>~/.anet</c> holds a site.
    /// </summary>
    private static string DefaultSiteHome(string accountHome)
    {
        var current = Path.Combine(PlatformDataFolder(accountHome), "anet", "site");
        var older = Path.Combine(accountHome, OlderSiteFolder);
        if (!Directory.Exists(current) && Directory.Exists(older))
        {
            return older;
        }
        return current;
    }

    private static string PlatformDataFolder(string accountHome) =>
        OperatingSystem.IsMacOS()
            ? Path.Combine(accountHome, "Library", "Application Support")
            : XdgDataFolder(Environment.GetEnvironmentVariable("XDG_DATA_HOME"), accountHome);

    /// <summary><c>XDG_DATA_HOME</c> when it is absolute, else <c>~/.local/share</c>, as the XDG Base Directory Specification says.</summary>
    internal static string XdgDataFolder(string? variable, string accountHome) =>
        !string.IsNullOrEmpty(variable) && Path.IsPathFullyQualified(variable)
            ? variable
            : Path.Combine(accountHome, ".local", "share");

    /// <summary>
    /// One connection that the client never closes for being idle, because
    /// the service binds a person's session to the connection that logged in.
    /// </summary>
    internal static HttpClient Open(string socket, Credentials credentials, AntinetClientOptions options)
    {
        var connection = new SocketsHttpHandler
        {
            MaxConnectionsPerServer = 1,
            PooledConnectionIdleTimeout = Timeout.InfiniteTimeSpan,
            PooledConnectionLifetime = Timeout.InfiniteTimeSpan,
            ConnectTimeout = options.ConnectTimeout,
            UseProxy = false,
            UseCookies = false,
            AllowAutoRedirect = false,
            ConnectCallback = (_, cancellationToken) =>
                credentials.EndSessionForNewConnection() is { } ended
                    ? ValueTask.FromException<Stream>(ended)
                    : ConnectAsync(socket, cancellationToken),
        };
        // HttpClient's own 100 s limit would cut off a long stream; each path
        // sets its own bound instead (CS-11).
        return new HttpClient(new CredentialHandler(credentials, connection))
        {
            BaseAddress = BaseAddress,
            Timeout = Timeout.InfiniteTimeSpan,
        };
    }

    private static async ValueTask<Stream> ConnectAsync(string socket, CancellationToken cancellationToken)
    {
        if (OperatingSystem.IsWindows())
        {
            if (!socket.StartsWith(PersonalPipe.LocalPrefix, StringComparison.OrdinalIgnoreCase))
            {
                throw new ArgumentException($"a Windows service address is a local pipe ({PersonalPipe.LocalPrefix}name), not {socket}");
            }
            // Whoever serves the pipe learns which account called and cannot
            // act as it (specs/0151, QIN-12).
            var pipe = new NamedPipeClientStream(
                ".",
                socket[PersonalPipe.LocalPrefix.Length..],
                PipeDirection.InOut,
                PipeOptions.Asynchronous,
                TokenImpersonationLevel.Identification);
            try
            {
                // Waits while every instance of the pipe is busy, until the
                // handler's connect timeout cancels (CS-10).
                await pipe.ConnectAsync(cancellationToken).ConfigureAwait(false);
                return pipe;
            }
            catch
            {
                await pipe.DisposeAsync().ConfigureAwait(false);
                throw;
            }
        }
        var unixSocket = new Socket(AddressFamily.Unix, SocketType.Stream, ProtocolType.Unspecified);
        try
        {
            await unixSocket.ConnectAsync(new UnixDomainSocketEndPoint(socket), cancellationToken).ConfigureAwait(false);
            return new NetworkStream(unixSocket, ownsSocket: true);
        }
        catch
        {
            unixSocket.Dispose();
            throw;
        }
    }
}
