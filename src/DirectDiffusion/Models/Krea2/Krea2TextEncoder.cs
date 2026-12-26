using DirectDiffusion.Pipeline;
using DirectDiffusion.Text.Qwen;
using DirectDiffusion.Weights;

namespace DirectDiffusion.Models.Krea2;

/// <summary>Krea 2's whole text side, prompt in and the transformer's text
/// rows out: the chat template around the prompt through Qwen3-VL-4B's
/// language model on the CPU, its stream taken as it enters every third
/// layer from the second (twelve taps, none through the final norm), the
/// rows before the prompt dropped, and the taps through the checkpoint's
/// text fusion (<see cref="Krea2TextFusion"/>) to the model width.</summary>
public sealed class Krea2TextEncoder(string checkpointPath, string textEncoderPath,
    IReadOnlyList<LoraSpec>? loras = null)
    : SplitTextEncoder(new Krea2Weights(checkpointPath, textEncoderPath), loras)
{
    public const int Width = 2560;

    /// <summary>The layers whose input the fusion reads, as the reference
    /// taps them: hidden_states[2, 5, …, 35].</summary>
    public static readonly int[] TapLayers = { 2, 5, 8, 11, 14, 17, 20, 23, 26, 29, 32, 35 };

    /// <summary>The transformer's text rows for a prompt, [rows, model
    /// width]. The trace gets the taps they are fused from,
    /// [rows, 12 × 2560] as the reference lays them out.</summary>
    public override float[][] Encode(PromptRequest request, IEncoderTrace? trace = null)
    {
        (int[] ids, int drop) = Krea2Prompt.Tokenize(request.Text, Qwen2Tokenizer.Shared);
        trace?.Tokens($"{drop} before the prompt,", ids);
        int width = TapLayers.Length * Width, rows = ids.Length - drop;
        float[] taps = DropRows(
            Qwen3TextModel.Taps(TextEncoder, ids, Qwen3TextModel.Config.Qwen3Vl_4B, TapLayers), drop, width);
        trace?.Hidden("taps", taps, width);
        float[] fused = Krea2TextFusion.Forward(TextSide, taps, rows);
        trace?.Output("fused", fused, fused.Length / rows);
        return new[] { fused };
    }
}
