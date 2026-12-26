using System.Globalization;
using System.Text;
using System.Text.RegularExpressions;
using DirectDiffusion.Images;
using DirectDiffusion.Sampling;
using DirectDiffusion.Text;
using DirectDiffusion.Weights;

namespace DirectDiffusion.Pipeline;

/// <summary>The settings behind an image, laid out the way A1111 writes them and
/// every metadata reader in the ecosystem parses them. <see cref="PngText"/>
/// puts the result in the file.
///
/// English throughout, whatever the display language: what reads these back is
/// another program, and A1111 is what it will have been written against. The
/// numbers are invariant for the same reason — a comma decimal would split a
/// value in two at the reader's comma.</summary>
public static partial class A1111Parameters
{
    /// <summary>Everything a run needs to be repeated. The family says which
    /// extra files have a key in the convention — the VAE does — and those
    /// are written by name, as the model is; and whether clip skip means
    /// anything for it. The version names the program that made the image.</summary>
    public static string Format(GenerationOptions options, int seed, IModelFamily family,
        string version = "DirectDiffusion")
    {
        options = options.For(family);
        var text = new StringBuilder(options.Prompt);
        // A1111 applies a LoRA from a tag in the prompt, and that is where
        // every reader looks for which ones an image used — so the prompt
        // is written as it would have been typed over there.
        foreach (LoraSpec lora in options.Loras)
        {
            text.Append(text.Length > 0 ? " " : "")
                .Append(LoraTags.Format(Path.GetFileNameWithoutExtension(lora.Path), lora.Weight));
        }
        if (options.Negative.Length > 0)
        {
            text.Append("\nNegative prompt: ").Append(options.Negative);
        }
        return text
            .Append($"\nSteps: {options.Steps}")
            .Append($", Sampler: {Name(options.Sampler)}")
            .Append($", Schedule type: {Name(options.ResolvedSchedule)}")
            .Append(Invariant($", CFG scale: {options.Guidance:0.##}"))
            .Append($", Seed: {seed}")
            .Append($", Size: {options.Width}x{options.Height}")
            .Append($", Model: {Quoted(Path.GetFileNameWithoutExtension(options.CheckpointPath))}")
            .Append(NamedComponents(options, family.Components))
            .Append(options.VariationStrength > 0
                ? Invariant($", Variation seed: {options.VariationSeed}, Variation seed strength: {options.VariationStrength:0.###}")
                : "")
            // Written even at 2: it is the default here and not in A1111,
            // and a reader that sees no key assumes 1. Not written for a
            // family whose text side has no such setting.
            .Append(family.MaxClipSkip > 0 ? $", Clip skip: {options.ClipSkip}" : "")
            // A1111's key for the image-to-image strength. The reference image
            // itself is not recorded, as it is not there either.
            .Append(options.ReferenceImage is null
                ? ""
                : Invariant($", Denoising strength: {options.Strength:0.##}"))
            .Append($", Version: {version}")
            .ToString();
    }

    private static string NamedComponents(GenerationOptions options,
        IReadOnlyList<ModelComponent> components)
    {
        var text = new StringBuilder();
        foreach (ModelComponent component in components)
        {
            if (component.ParametersKey is string key
                && options.ComponentPath(component.Id) is string path)
            {
                text.Append($", {key}: {Quoted(Path.GetFileNameWithoutExtension(path))}");
            }
        }
        return text.ToString();
    }

    /// <summary>A name with a comma or a colon in it goes in quotes, as A1111
    /// writes one: a reader would end the value there.</summary>
    private static string Quoted(string name) =>
        name.AsSpan().IndexOfAny(",:\n") < 0
            ? name
            : "\"" + name.Replace("\\", "\\\\").Replace("\"", "\\\"") + "\"";

    private static string Invariant(FormattableString text) =>
        text.ToString(CultureInfo.InvariantCulture);

    /// <summary>Read a parameters block back: this library's own, A1111's, or
    /// any that follows the convention. Null for a text without the settings
    /// line, which is what tells a block from a plain prompt. A value this
    /// library has no equivalent for — a sampler it does not have — is left
    /// null and stays readable under <see cref="ParsedParameters.Settings"/>.</summary>
    public static ParsedParameters? Parse(string text)
    {
        // A lone return is how a WinUI text box ends its lines.
        string[] lines = text.Replace("\r\n", "\n").Replace('\r', '\n').Split('\n');
        int last = Array.FindLastIndex(lines, line => line.TrimStart().StartsWith("Steps: ", StringComparison.Ordinal));
        if (last < 0)
        {
            return null;
        }

        var settings = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (Match match in Setting().Matches(lines[last]))
        {
            string value = match.Groups[2].Value.Trim();
            if (value.Length > 1 && value[0] == '"' && value[^1] == '"')
            {
                value = value[1..^1].Replace("\\\"", "\"").Replace("\\\\", "\\");
            }
            settings.TryAdd(match.Groups[1].Value.Trim(), value);
        }

        const string NegativeLabel = "Negative prompt:";
        int negativeAt = Array.FindIndex(lines, 0, last,
            line => line.StartsWith(NegativeLabel, StringComparison.Ordinal));
        string typed = string.Join('\n', lines[..(negativeAt < 0 ? last : negativeAt)]).Trim();
        string negative = negativeAt < 0
            ? ""
            : string.Join('\n', lines[negativeAt..last])[NegativeLabel.Length..].Trim();

        string? sampler = settings.GetValueOrDefault("Sampler");
        string? schedule = settings.GetValueOrDefault("Schedule type");
        // Before A1111 split the two, the schedule was the sampler's suffix.
        if (schedule is null && sampler is not null)
        {
            foreach (string suffix in new[] { "Karras", "Exponential" })
            {
                if (sampler.EndsWith(" " + suffix, StringComparison.OrdinalIgnoreCase))
                {
                    sampler = sampler[..^(suffix.Length + 1)];
                    schedule = suffix;
                }
            }
        }

        string[] size = settings.GetValueOrDefault("Size", "").Split('x');
        return new ParsedParameters
        {
            Prompt = LoraTags.Extract(typed, out IReadOnlyList<LoraTag> loras),
            Negative = negative,
            Loras = loras,
            Settings = settings,
            Steps = Integer(settings.GetValueOrDefault("Steps")),
            Sampler = Named(sampler, Enum.GetValues<SamplerKind>(), Name),
            Schedule = Named(schedule, Enum.GetValues<ScheduleKind>(), Name),
            Guidance = Real(settings.GetValueOrDefault("CFG scale")),
            Seed = Integer(settings.GetValueOrDefault("Seed")),
            Width = size.Length == 2 ? Integer(size[0]) : null,
            Height = size.Length == 2 ? Integer(size[1]) : null,
            Model = settings.GetValueOrDefault("Model"),
            VariationSeed = Integer(settings.GetValueOrDefault("Variation seed")),
            VariationStrength = Real(settings.GetValueOrDefault("Variation seed strength")),
            ClipSkip = Integer(settings.GetValueOrDefault("Clip skip")),
            Strength = Real(settings.GetValueOrDefault("Denoising strength")),
        };
    }

    // A value is quoted when it holds a comma; the key never is.
    [GeneratedRegex("""\s*(\w[\w \-/]*):\s*("(?:\\.|[^\\"])*"|[^,]*)(?:,|$)""", RegexOptions.CultureInvariant)]
    private static partial Regex Setting();

    private static int? Integer(string? text) =>
        int.TryParse(text, NumberStyles.None, CultureInfo.InvariantCulture, out int value) ? value : null;

    private static float? Real(string? text) =>
        float.TryParse(text, NumberStyles.Float, CultureInfo.InvariantCulture, out float value)
        && float.IsFinite(value) ? value : null;

    private static T? Named<T>(string? text, T[] kinds, Func<T, string> name) where T : struct
    {
        foreach (T kind in kinds)
        {
            if (string.Equals(name(kind), text, StringComparison.OrdinalIgnoreCase))
            {
                return kind;
            }
        }
        return null;
    }

    private static string Name(SamplerKind sampler) => sampler switch
    {
        SamplerKind.Euler => "Euler",
        SamplerKind.EulerAncestral => "Euler a",
        SamplerKind.DpmPlusPlus2M => "DPM++ 2M",
        SamplerKind.DpmPlusPlus2MSde => "DPM++ 2M SDE",
        _ => sampler.ToString(),
    };

    /// <summary>"Automatic" is the convention's name for the schedule a sampler
    /// comes with, which for us is Leading.</summary>
    private static string Name(ScheduleKind schedule) => schedule switch
    {
        ScheduleKind.Leading => "Automatic",
        ScheduleKind.Linspace => "Normal",
        ScheduleKind.Karras => "Karras",
        ScheduleKind.Exponential => "Exponential",
        ScheduleKind.AlignYourSteps => "Align Your Steps",
        _ => schedule.ToString(),
    };
}

/// <summary>A parameters block as read back: the prompt with its LoRA tags
/// taken out, and each setting this library knows, null where the block has
/// none or names something this library does not have.</summary>
public sealed record ParsedParameters
{
    public string Prompt { get; init; } = "";
    public string Negative { get; init; } = "";
    public IReadOnlyList<LoraTag> Loras { get; init; } = Array.Empty<LoraTag>();
    public int? Steps { get; init; }
    public SamplerKind? Sampler { get; init; }
    public ScheduleKind? Schedule { get; init; }
    public float? Guidance { get; init; }
    public int? Seed { get; init; }
    public int? Width { get; init; }
    public int? Height { get; init; }

    /// <summary>The checkpoint's file name without its extension.</summary>
    public string? Model { get; init; }
    public int? VariationSeed { get; init; }
    public float? VariationStrength { get; init; }
    public int? ClipSkip { get; init; }

    /// <summary>The image-to-image strength, only in a block of such an image.</summary>
    public float? Strength { get; init; }

    /// <summary>Every setting as written, by its key.</summary>
    public IReadOnlyDictionary<string, string> Settings { get; init; } = new Dictionary<string, string>();
}
