using DirectDiffusion.Weights;

namespace DirectDiffusion.Models.QwenImage;

/// <summary>How Qwen-Image 2.1's LoRAs name the two models they change, as
/// ComfyUI's <c>lora.py</c> maps them: the transformer as kohya's
/// <c>lora_unet_…</c>, the generic <c>diffusion_model.…</c> that ai-toolkit
/// and ComfyUI write, diffusers' <c>transformer.…</c>, or the bare
/// <c>transformer_blocks.…</c> of DiffSynth, and the Qwen3-VL text encoder
/// as kohya's single <c>lora_te_…</c> or the generic
/// <c>text_encoders.…</c>. SDXL's two CLIP towers are refused on their
/// names. A LoRA for the earlier Qwen-Image shares some of this
/// transformer's names at another width, and is refused on its shapes.</summary>
public static class QwenImageLoras
{
    public static readonly LoraLayout Layout = new("Qwen-Image 2.1",
        new[]
        {
            new LoraTower(SplitFiles.Dit, "transformer", "unet", "diffusion_model", "transformer", ""),
            new LoraTower(SplitFiles.Te, "Qwen3-VL text encoder", "te", "text_encoders"),
        },
        SplitFiles.RefuseClip("Qwen-Image", "Qwen3-VL"));

    /// <summary>The names a LoRA has for the two halves of a fused
    /// feed-forward projection: a checkpoint that stores [gate; up] as one
    /// matrix is still trained on as <c>gate_layer</c> and <c>proj</c>, the
    /// first half of the rows and the second. Nothing for any other weight.</summary>
    public static IEnumerable<LoraRows> FusedHalves(string key, int rows)
    {
        if (!key.EndsWith("." + QwenImageCheckpoint.FusedGateUp, StringComparison.Ordinal))
        {
            yield break;
        }
        string block = key[..^QwenImageCheckpoint.FusedGateUp.Length];
        yield return new LoraRows(block + QwenImageCheckpoint.GateProjection, 0, rows / 2);
        yield return new LoraRows(block + QwenImageCheckpoint.UpProjection, rows / 2, rows / 2);
    }
}
