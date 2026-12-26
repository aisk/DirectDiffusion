namespace DirectDiffusion.Models.Anima;

/// <summary>Where Anima's tensors come from: three files — the transformer
/// with its text adapter, the Qwen3 text encoder, and the Wan-family VAE —
/// mapped and owned by <see cref="SplitWeights"/>, read a model at a time.</summary>
public sealed class AnimaWeights(string checkpointPath, string? textEncoderPath = null, string? vaePath = null)
    : SplitWeights(Files, checkpointPath, textEncoderPath, vaePath)
{
    /// <summary>The text side is the adapter, which reads its own bare names.</summary>
    public static readonly SplitFiles Files = new(
        "an Anima checkpoint", AnimaCheckpoint.DitPrefix,
        "the Qwen3-0.6B text encoder", AnimaCheckpoint.IsTextEncoder,
        "the Wan 2.1 VAE", AnimaCheckpoint.IsVae,
        AnimaLoras.Layout, "qwen3_06b")
    {
        TextSide = new[] { AnimaCheckpoint.AdapterPrefix },
        TextSideRoot = AnimaCheckpoint.AdapterPrefix,
    };
}
