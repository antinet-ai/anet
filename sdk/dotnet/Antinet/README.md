**Local AI agents in .NET.** Chat, tool calls, embeddings and answers from your files, on open weight models. Works with Microsoft.Extensions.AI and the OpenAI client.

## get started

```bash
curl -fsSL https://antinet.co/install.sh | bash
anet pull qwen3:4b
dotnet add package Antinet
```

```csharp
using Antinet;
using Microsoft.Extensions.AI;

await using var client = AntinetClient.Connect();
IChatClient chat = client.ChatClient("qwen3-4b");
Console.WriteLine(await chat.GetResponseAsync("Write a haiku about rain."));
```

## ask your files

```csharp
await client.ConnectPathAsync("contracts", "/home/sam/contracts");
Console.WriteLine(await chat.GetResponseAsync("When does the office lease end?"));
```

## build agents with tools

```bash
dotnet add package Microsoft.Extensions.AI
```

```csharp
var stock = AIFunctionFactory.Create(
    (string part) => part == "bearing" ? 12 : 0,
    "stock",
    "How many of a part are in the warehouse");

var agent = new ChatClientBuilder(chat).UseFunctionInvocation().Build();
Console.WriteLine(await agent.GetResponseAsync(
    "Do we have any seals left?",
    new ChatOptions { Tools = [stock] }));
```

## stream

```csharp
await foreach (var update in chat.GetStreamingResponseAsync("Plan a week in Izmir."))
{
    Console.Write(update.Text);
}
```

## rank documents

```bash
anet pull reranker
```

```csharp
var ranked = await client.RerankAsync(new RerankRequest(
    "How often is the oil filter replaced?",
    ["Every 1,000 hours.", "The frame is welded steel."]));
Console.WriteLine($"{ranked.Results[0].Index} {ranked.Results[0].RelevanceScore}");
```

## demos

![a local model turns eight invoices into a table](https://raw.githubusercontent.com/antinet-ai/anet/main/docs/images/demo-invoices.svg)

## benchmarks

| LFM2 8B CPU | anet | Ollama |
|---|---|---|
| Single request | **59 t/s** | 33 t/s |
| Batch requests | **60 t/s** | 31 t/s |
| Prompt latency | **11 s** | 37 s |
| Batch latency | **65 s** | 163 s |

- [documentation](https://antinet.co/docs)
- [all SDKs](https://github.com/antinet-ai/anet/blob/main/docs/sdks.md)
- [anet, the engine](https://github.com/antinet-ai/anet)
