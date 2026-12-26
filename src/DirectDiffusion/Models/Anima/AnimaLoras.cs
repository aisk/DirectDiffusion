using DirectDiffusion.Weights;

namespace DirectDiffusion.Models.Anima;

/// <summary>How Anima's LoRAs name the two models they change, as ComfyUI's
/// <c>lora.py</c> maps them: the transformer — its text adapter included —
/// as kohya's <c>lora_unet_…</c> or the generic <c>diffusion_model.…</c>
/// that ai-toolkit and ComfyUI write, and the Qwen3 text encoder as kohya's
/// single <c>lora_te_…</c> or the generic <c>text_encoders.…</c>. SDXL's
/// two CLIP towers are refused on their names, since a file that also
/// changes the UNet would otherwise be refused only for its UNet half, with
/// a less useful reason.</summary>
public static class AnimaLoras
{
    public static readonly LoraLayout Layout = new("Anima",
        new[]
        {
            new LoraTower(SplitFiles.Dit, "transformer", "unet", "diffusion_model"),
            new LoraTower(SplitFiles.Te, "Qwen3 text encoder", "te", "text_encoders"),
        },
        SplitFiles.RefuseClip("Anima", "Qwen3"));
}
