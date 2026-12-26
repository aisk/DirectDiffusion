namespace DirectDiffusion.Models.QwenImage;

/// <summary>Where Qwen-Image 2.1's tensors come from: three files — the
/// transformer, the Qwen3-VL text encoder, and the VAE — mapped and owned
/// by <see cref="SplitWeights"/>, read a model at a time.</summary>
public sealed class QwenImageWeights(string checkpointPath, string? textEncoderPath = null, string? vaePath = null)
    : SplitWeights(Files, checkpointPath, textEncoderPath, vaePath)
{
    public static readonly SplitFiles Files = new(
        "a Qwen-Image 2.1 checkpoint", QwenImageCheckpoint.DitPrefix,
        "the Qwen3-VL-8B text encoder", QwenImageCheckpoint.IsTextEncoder,
        "the Qwen-Image 2.1 VAE", QwenImageCheckpoint.IsVae,
        QwenImageLoras.Layout, "qwen3vl_8b")
    {
        DitParts = QwenImageLoras.FusedHalves,
    };
}
