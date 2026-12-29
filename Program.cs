
using OllamaSharp;
using Microsoft.Extensions.AI;
using System.Numerics.Tensors;
using System.Text;

Console.OutputEncoding = Encoding.UTF8;
Console.InputEncoding = Encoding.UTF8;

IChatClient chat = new OllamaApiClient(new Uri("http://localhost:11434"), "llama3.2");
IEmbeddingGenerator<string, Embedding<float>> embedder = new OllamaApiClient(new Uri("http://localhost:11434"), "nomic-embed-text");

string document = "Dimart Employee Policy. Office hours are from 10AM to 7 PM, Monday to Saturday. " +
                  "Every Employee gets 24 paid leaves in one year. Maternity leave is 26 days with full salary. " +
                  "Employee can work from home on Fridays after manager approval. Salary is credited on the 1st of every month.";

// Chunking
var withoutOverlap = ChunkText(document, chunkSize: 9, overlap: 0);
var withOverlap = ChunkText(document, chunkSize: 9, overlap: 3);

PrintChunk("Without Overlap", withoutOverlap);
PrintChunk("With Overlap", withOverlap); // Fixed: was printing withoutOverlap

Console.WriteLine("---------------------------Embedding-------------------------------------\n");

var vectorA = await EmbedAllAsync(withoutOverlap);
var vectorB = await EmbedAllAsync(withOverlap);

Console.WriteLine("---------------Ready-------------------------------------------");

while (true)
{
    Console.Write("\n? Question (exit or quit): ");
    var question = Console.ReadLine();

    if (string.IsNullOrWhiteSpace(question)) continue;

    var normalized = question.Trim().ToLower();
    if (normalized is "exit" or "quit") break;

    var questionVector = (await embedder.GenerateVectorAsync(question)).ToArray();

    await AnswerAsync("Without Overlap", question, questionVector, withoutOverlap, vectorA);
    await AnswerAsync("With Overlap", question, questionVector, withOverlap, vectorB);
}

static List<string> ChunkText(string text, int chunkSize, int overlap)
{
    if (overlap >= chunkSize)
        throw new ArgumentException("Overlap must be smaller than chunkSize.");

    var words = text.Split(' ', StringSplitOptions.RemoveEmptyEntries);
    var chunks = new List<string>();
    int step = chunkSize - overlap;

    // Fixed: increment by 'step' instead of 'start'
    for (int start = 0; start < words.Length; start += step)
    {
        chunks.Add(string.Join(" ", words.Skip(start).Take(chunkSize)));
        if (start + chunkSize >= words.Length) break;
    }
    return chunks;
}

static void PrintChunk(string title, List<string> chunks)
{
    Console.WriteLine($"\n{title}");
    for (int i = 0; i < chunks.Count; i++)
        Console.WriteLine($"Unit {i + 1}: \"{chunks[i]}\"");
}

async Task<List<float[]>> EmbedAllAsync(List<string> chunks)
{
    var list = new List<float[]>();
    foreach (var c in chunks)
    {
        list.Add((await embedder.GenerateVectorAsync(c)).ToArray());
    }
    return list;
}

async Task AnswerAsync(string title, string question, float[] questionVector, List<string> chunks, List<float[]> vectors)
{
    var best = chunks
        .Select((text, i) => (Text: text, Score: TensorPrimitives.CosineSimilarity(questionVector, vectors[i])))
        .OrderByDescending(x => x.Score)
        .First();

    Console.WriteLine($"\n{title}");
    Console.WriteLine($"Best match: \"{best.Text}\" (score: {best.Score:F2})");

    var messages = new List<ChatMessage>
    {
        new(ChatRole.System, "Answer ONLY from the given context. If the full answer is not in the context, " +
                             "reply exactly: \"Context not proper information.\" Answer in one short line."),
        new(ChatRole.User, $"Context: {best.Text}\n\nQuestion: {question}")
    };

    var response = await chat.GetResponseAsync(messages, new ChatOptions { Temperature = 0f });
    Console.WriteLine($"AI: {response.Text}");
}
