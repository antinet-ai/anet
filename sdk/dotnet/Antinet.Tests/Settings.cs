namespace Antinet.Tests;

/// <summary>
/// Settings the service's suites hand to these tests (specs/0057, CS-13);
/// each area's tests run only from the Rust test that starts its service.
/// </summary>
internal static class Settings
{
    public static string Get(string name)
    {
        var value = Environment.GetEnvironmentVariable(name);
        return string.IsNullOrEmpty(value)
            ? throw new InvalidOperationException($"{name} is not set; these tests are run by the service's Rust suites")
            : value;
    }

    public static double Cosine(ReadOnlySpan<float> left, ReadOnlySpan<float> right)
    {
        Assert.Equal(left.Length, right.Length);
        double dot = 0, leftSquares = 0, rightSquares = 0;
        for (var index = 0; index < left.Length; index++)
        {
            dot += left[index] * right[index];
            leftSquares += left[index] * left[index];
            rightSquares += right[index] * right[index];
        }
        return dot / (Math.Sqrt(leftSquares) * Math.Sqrt(rightSquares));
    }
}
