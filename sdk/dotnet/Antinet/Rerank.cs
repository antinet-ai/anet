namespace Antinet;

/// <summary>
/// One rerank call (specs/0149, RRK-15). Only the query and the documents are
/// needed: with no <see cref="Model"/> the site's one reranker answers, a long
/// document is cut from its end to fit and its result says so, and the
/// results leave the documents' text out.
/// </summary>
public sealed record RerankRequest(string Query, IReadOnlyList<string> Documents)
{
    /// <summary>The reranker; needed only when the site holds several.</summary>
    public string? Model { get; init; }

    /// <summary>Keep only the best this many results.</summary>
    public int? TopN { get; init; }

    /// <summary>Put each document's text in its result.</summary>
    public bool ReturnDocuments { get; init; }

    /// <summary>Cut each document to at most this many tokens.</summary>
    public int? MaxTokensPerDoc { get; init; }

    /// <summary>Refuse a document that does not fit instead of cutting it.</summary>
    public bool RefuseLongDocuments { get; init; }
}

/// <summary>
/// One document's result: its place in the request, how well it answers the
/// query from 0 to 1, whether it was cut from its end to fit, and its text
/// when <see cref="RerankRequest.ReturnDocuments"/> asked for it.
/// </summary>
public sealed record RerankResult(int Index, double RelevanceScore, bool Truncated, string? Document);

/// <summary>The tokens the reranker read and how many documents were cut to fit.</summary>
public sealed record RerankUsage(long PromptTokens, long TotalTokens, long TruncatedDocuments);

/// <summary>The reranker that answered and its results, best first.</summary>
public sealed record Reranked(string Model, IReadOnlyList<RerankResult> Results, RerankUsage Usage);
