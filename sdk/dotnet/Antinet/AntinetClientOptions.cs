namespace Antinet;

/// <summary>How a client reaches the service (specs/0057, CS-1, CS-11).</summary>
public sealed record AntinetClientOptions
{
    /// <summary>The service's pipe or socket; else <c>ANET_SOCKET</c>, else this account's personal site where one is running, else the platform's default.</summary>
    public string? Socket { get; init; }

    /// <summary>
    /// How long a request may take. Generation and blocking explanations can
    /// take minutes on the CPU floor.
    /// </summary>
    public TimeSpan RequestTimeout { get; init; } = TimeSpan.FromSeconds(600);

    /// <summary>How long opening the pipe or socket may take; connecting locally never should take long.</summary>
    public TimeSpan ConnectTimeout { get; init; } = TimeSpan.FromSeconds(10);
}
