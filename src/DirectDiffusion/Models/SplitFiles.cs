using DirectDiffusion.Weights;

namespace DirectDiffusion.Models;

/// <summary>What tells one family's three files — the transformer's
/// checkpoint, a Qwen3 text encoder and a Wan-family VAE — from every other
/// file, and what their tensors and LoRAs are called.
/// <see cref="SplitWeights"/> reads the files by it and
/// <see cref="SplitFileFamily"/> answers for them by it.</summary>
/// <param name="Checkpoint">What the checkpoint is, for a refusal: "an Anima checkpoint".</param>
/// <param name="Prefix">The prefix the transformer sits under in a file, or
/// null when the file is not this family's checkpoint.</param>
/// <param name="TextEncoder">What the text encoder is: "the Qwen3-0.6B text encoder".</param>
/// <param name="IsTextEncoder">Whether a file is that text encoder.</param>
/// <param name="Vae">What the VAE is: "the Wan 2.1 VAE".</param>
/// <param name="IsVae">Whether a file is that VAE.</param>
/// <param name="Loras">How the family's LoRAs name what they change, under
/// the towers <see cref="Dit"/> and <see cref="Te"/>.</param>
/// <param name="TextEncoderWrapper">ComfyUI's name for the text encoder,
/// which its generic LoRA keys carry.</param>
public sealed record SplitFiles(
    string Checkpoint, Func<SafetensorsFile, string?> Prefix,
    string TextEncoder, Func<SafetensorsFile, bool> IsTextEncoder,
    string Vae, Func<SafetensorsFile, bool> IsVae,
    LoraLayout Loras, string TextEncoderWrapper)
{
    /// <summary>The LoRA towers every such family has: the transformer, with
    /// whatever of the text side its file carries, and the text encoder.</summary>
    public const string Dit = "dit";
    public const string Te = "te";

    /// <summary>The prefixes of the tensors in the checkpoint that the text
    /// side runs on the CPU and the graphs never see. To a LoRA they are
    /// part of the transformer.</summary>
    public IReadOnlyList<string> TextSide { get; init; } = Array.Empty<string>();

    /// <summary>What the text side's own code leaves off those names.</summary>
    public string TextSideRoot { get; init; } = "";

    /// <summary>The other names a transformer weight goes by in a LoRA.</summary>
    public Func<string, IEnumerable<string>>? DitAliases { get; init; }

    /// <summary>The names a LoRA has for parts of a transformer weight,
    /// given the weight's name and its rows.</summary>
    public Func<string, int, IEnumerable<LoraRows>>? DitParts { get; init; }

    public bool IsTextSide(string name) =>
        TextSide.Any(prefix => name.StartsWith(prefix, StringComparison.Ordinal));

    /// <summary>The other names a text encoder weight goes by in a LoRA,
    /// for a file keyed <c>model.layers.…</c>: kohya drops the
    /// <c>model.</c>, and ComfyUI's generic names put its wrapper,
    /// <c>qwen3_06b.transformer.</c> say, in front — or only
    /// <c>transformer.</c>.</summary>
    public IEnumerable<string> TextEncoderAliases(string key)
    {
        if (key.StartsWith("model.", StringComparison.Ordinal))
        {
            yield return key["model.".Length..];
        }
        yield return "transformer." + key;
        yield return $"{TextEncoderWrapper}.transformer." + key;
    }

    /// <summary>The refusals of SDXL's two CLIP towers, by name: a file that
    /// also changes the UNet would otherwise be refused only for its UNet
    /// half, with a less useful reason.</summary>
    public static Dictionary<string, string> RefuseClip(string family, string encoder)
    {
        string reason = "was trained for SDXL, whose text encoders are two CLIP towers " +
                        $"where {family} has {encoder}";
        return new Dictionary<string, string> { ["te1"] = reason, ["te2"] = reason };
    }
}
