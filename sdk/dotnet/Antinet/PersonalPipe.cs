using System.Text;

namespace Antinet;

/// <summary>
/// How the SDK finds a personal site's pipe on Windows (specs/0151, QIN-8 to
/// QIN-10): the site's service leaves the pipe's name in a file in the site's
/// home, because the name itself holds the account's SID. Nothing here
/// depends on Windows, so the rules are tested on every platform.
/// </summary>
internal static class PersonalPipe
{
    internal const string NameFile = "anet.pipe";
    internal const string LocalPrefix = @"\\.\pipe\";

    // Windows limits a pipe's whole name to 256 characters, which fit in
    // this many bytes in any script.
    private const int LongestFile = 1024;

    private static readonly UTF8Encoding StrictUtf8 = new(encoderShouldEmitUTF8Identifier: false, throwOnInvalidBytes: true);

    /// <summary>
    /// The pipe named in the personal site's home, which is <c>anet\site</c>
    /// under <paramref name="localAppData"/>, or <c>.anet</c> under
    /// <paramref name="userProfile"/> where only that one exists;
    /// <see langword="null"/> when no service has started there.
    /// </summary>
    internal static string? Find(string? localAppData, string? userProfile)
    {
        var current = Under(localAppData, "anet", "site");
        var older = Under(userProfile, ".anet");
        if (older is not null && Directory.Exists(older) && !Directory.Exists(current))
        {
            return ReadName(older);
        }
        return current is null ? null : ReadName(current);
    }

    private static string? Under(string? folder, params string[] parts) =>
        !string.IsNullOrEmpty(folder) && Path.IsPathFullyQualified(folder) ? Path.Combine([folder, .. parts]) : null;

    private static string? ReadName(string siteHome)
    {
        var path = Path.Combine(siteHome, NameFile);
        var contents = new byte[LongestFile + 1];
        int length;
        try
        {
            using var file = new FileStream(path, FileMode.Open, FileAccess.Read, FileShare.ReadWrite | FileShare.Delete);
            length = file.ReadAtLeast(contents, contents.Length, throwOnEndOfStream: false);
        }
        catch (Exception error) when (error is FileNotFoundException or DirectoryNotFoundException)
        {
            return null;
        }
        catch (Exception error) when (error is IOException or UnauthorizedAccessException)
        {
            throw Refusal(path, error.Message, error);
        }
        if (length > LongestFile)
        {
            throw Refusal(path, "it is longer than a pipe's name can be");
        }
        string name;
        try
        {
            name = StrictUtf8.GetString(contents, 0, length);
        }
        catch (DecoderFallbackException error)
        {
            throw Refusal(path, "it is not UTF-8", error);
        }
        if (!name.StartsWith(LocalPrefix, StringComparison.OrdinalIgnoreCase))
        {
            throw Refusal(path, $"it does not name a pipe on this machine ({LocalPrefix}<name>)");
        }
        var ownName = name[LocalPrefix.Length..];
        if (ownName is "" or "." or ".." || ownName.Any(character => character is '\\' or '/' || char.IsControl(character)))
        {
            throw Refusal(path, $"what follows {LocalPrefix} is not a pipe's name");
        }
        return name;
    }

    private static AntinetException Refusal(string path, string reason, Exception? cause = null) =>
        new(null, null, $"could not read the name of the personal site's pipe from {path}: {reason}", cause);
}
