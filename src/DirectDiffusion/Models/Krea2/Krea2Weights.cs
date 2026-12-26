namespace DirectDiffusion.Models.Krea2;

/// <summary>Where Krea 2's tensors come from: three files — the transformer
/// with its text fusion, the Qwen3-VL-4B text encoder, and the VAE — mapped
/// and owned by <see cref="SplitWeights"/>, read a model at a time.</summary>
public sealed class Krea2Weights(string checkpointPath, string? textEncoderPath = null, string? vaePath = null)
    : SplitWeights(Files, checkpointPath, textEncoderPath, vaePath)
{
    /// <summary>The text side is the fusion and the projection after it.</summary>
    public static readonly SplitFiles Files = new(
        "a Krea 2 checkpoint", Krea2Checkpoint.DitPrefix,
        "the Qwen3-VL-4B text encoder", Krea2Checkpoint.IsTextEncoder,
        "the Wan 2.1 VAE", Krea2Checkpoint.IsVae,
        Krea2Loras.Layout, "qwen3vl_4b")
    {
        TextSide = new[] { Krea2Checkpoint.FusionPrefix, Krea2Checkpoint.TextInputPrefix },
        DitAliases = Krea2Loras.DitAliases,
    };
}
