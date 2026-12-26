using DirectDiffusion.Pipeline;
using DirectDiffusion.Text.Qwen;
using DirectDiffusion.Weights;

namespace DirectDiffusion.Models.QwenImage;

/// <summary>Qwen-Image 2.1's whole text side, prompt in and context rows
/// out: the chat template around the prompt through Qwen3-VL-8B's language
/// model on the CPU, read at its last layer before the final norm, with the
/// system turn's rows dropped. The weights are 16 GiB of bfloat16 read a row
/// at a time, so a prompt takes some five seconds and the first one after a
/// cold start waits on the disk as well.</summary>
public sealed class QwenImageTextEncoder(string checkpointPath, string textEncoderPath,
    IReadOnlyList<LoraSpec>? loras = null)
    : SplitTextEncoder(new QwenImageWeights(checkpointPath, textEncoderPath), loras)
{
    public const int Width = 4096;

    /// <summary>The transformer's context for a prompt: the hidden states
    /// past the system turn. The trace gets every token's.</summary>
    public override float[][] Encode(PromptRequest request, IEncoderTrace? trace = null)
    {
        (int[] ids, int drop) = QwenImagePrompt.Tokenize(request.Text, Qwen2Tokenizer.Shared);
        trace?.Tokens($"{drop} of the system turn,", ids);
        float[] hidden = Qwen3TextModel.Forward(TextEncoder, ids, Qwen3TextModel.Config.Qwen3Vl_8B, finalNorm: false);
        trace?.Hidden("hidden", hidden, Width);
        float[] context = DropRows(hidden, drop, Width);
        trace?.Output("context", context, Width);
        return new[] { context };
    }
}
