using System.Text.Json.Nodes;

namespace Antinet;

/// <summary>One model's own limits; all four are set together (specs/0179, SDR-1).</summary>
public sealed record ModelLimits(int ContextTokens, int MaxResponseTokens, int MaxMessages, int MaxTools);

/// <summary>Who a connection answers for (specs/0179, SDR-2).</summary>
public sealed class ConnectionUsers
{
    private readonly IReadOnlyList<string>? _names;

    private ConnectionUsers(IReadOnlyList<string>? names) => _names = names;

    /// <summary>Everyone of the site.</summary>
    public static ConnectionUsers Everyone { get; } = new(null);

    /// <summary>Only the people and programs named.</summary>
    public static ConnectionUsers Named(params string[] names)
    {
        ArgumentNullException.ThrowIfNull(names);
        return new([.. names]);
    }

    internal JsonNode ToJson() =>
        _names is null ? JsonValue.Create("everyone") : new JsonArray([.. _names.Select(name => JsonValue.Create(name))]);
}
