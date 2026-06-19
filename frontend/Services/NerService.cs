using System.Net.Http.Json;
using System.Text.Json.Serialization;

namespace LowResourceNer.Frontend.Services;

/// <summary>Typed client for the Python FastAPI NER backend.</summary>
public class NerService
{
    private readonly HttpClient _http;

    public NerService(HttpClient http) => _http = http;

    public async Task<AnnotateResponse?> AnnotateAsync(string text)
    {
        var resp = await _http.PostAsJsonAsync("/annotate", new AnnotateRequest(text));
        resp.EnsureSuccessStatusCode();
        return await resp.Content.ReadFromJsonAsync<AnnotateResponse>();
    }

    public async Task<InfoResponse?> GetInfoAsync()
        => await _http.GetFromJsonAsync<InfoResponse>("/info");
}

public record AnnotateRequest([property: JsonPropertyName("text")] string Text);

public class AnnotateResponse
{
    [JsonPropertyName("text")] public string Text { get; set; } = "";
    [JsonPropertyName("entities")] public List<Entity> Entities { get; set; } = new();
}

public class Entity
{
    [JsonPropertyName("start")] public int Start { get; set; }
    [JsonPropertyName("end")] public int End { get; set; }
    [JsonPropertyName("label")] public string Label { get; set; } = "";
    [JsonPropertyName("text")] public string Text { get; set; } = "";
}

public class InfoResponse
{
    [JsonPropertyName("description")] public string Description { get; set; } = "";
    [JsonPropertyName("entity_types")] public List<string> EntityTypes { get; set; } = new();
    [JsonPropertyName("metrics")] public Metrics? Metrics { get; set; }
    [JsonPropertyName("model_loaded")] public bool ModelLoaded { get; set; }
}

public class Metrics
{
    [JsonPropertyName("baseline")] public Score? Baseline { get; set; }
    [JsonPropertyName("transfer")] public Score? Transfer { get; set; }
}

public class Score
{
    [JsonPropertyName("precision")] public double Precision { get; set; }
    [JsonPropertyName("recall")] public double Recall { get; set; }
    [JsonPropertyName("f1")] public double F1 { get; set; }
}
