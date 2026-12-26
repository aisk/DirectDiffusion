using DirectDiffusion.Pipeline;
using DirectDiffusion.Text.Qwen;
using DirectDiffusion.Text.T5;
using DirectDiffusion.Weights;

namespace DirectDiffusion.Models.Anima;

/// <summary>Anima's whole text side, prompt in and transformer context out:
/// the prompt cut for both tokenizers, Qwen3 over its ids, the adapter over
/// the T5 ids against those hidden states, the prompt's weights multiplied
/// onto the adapter's rows, and the result padded with zeros to the context
/// length the transformer expects.</summary>
public sealed class AnimaTextEncoder(string checkpointPath, string textEncoderPath,
    IReadOnlyList<LoraSpec>? loras = null)
    : SplitTextEncoder(new AnimaWeights(checkpointPath, textEncoderPath), loras)
{
    /// <summary>The adapter's output for a prompt, [T5 tokens, 1024], the
    /// prompt's weights applied and nothing padded.</summary>
    private float[] AdapterOutput(AnimaTokens tokens, float[] hiddenStates)
    {
        float[] output = LlmAdapter.Forward(TextSide, tokens.T5, hiddenStates, tokens.Qwen.Length);
        for (int row = 0; row < tokens.T5.Length; row++)
        {
            float weight = tokens.T5Weights[row];
            if (weight == 1f)
            {
                continue;
            }
            for (int i = row * LlmAdapter.Width; i < (row + 1) * LlmAdapter.Width; i++)
            {
                output[i] *= weight;
            }
        }
        return output;
    }

    /// <summary>How many context rows a prompt takes once padded: the
    /// context length, or the prompt's own T5 length past it.</summary>
    public static int ContextRows(string prompt) => Math.Max(AnimaPrompt.ContextLength,
        AnimaPrompt.Tokenize(prompt, Qwen2Tokenizer.Shared, T5Tokenizer.Shared).T5.Length);

    /// <summary>The transformer's context for a prompt: the adapter output
    /// padded with zero rows to the request's length, which is at least
    /// <see cref="ContextRows"/> of this prompt.</summary>
    public override float[][] Encode(PromptRequest request, IEncoderTrace? trace = null)
    {
        AnimaTokens tokens = AnimaPrompt.Tokenize(request.Text, Qwen2Tokenizer.Shared, T5Tokenizer.Shared);
        if (request.Length < tokens.T5.Length)
        {
            throw new ArgumentException($"{request.Length} context rows cannot hold {tokens.T5.Length} tokens");
        }
        trace?.Tokens("qwen", tokens.Qwen);
        trace?.Tokens("t5", tokens.T5);
        float[] hidden = Qwen3TextModel.Forward(TextEncoder, tokens.Qwen, Qwen3TextModel.Config.Qwen3_0_6B);
        trace?.Hidden("qwen hidden", hidden, LlmAdapter.Width);
        float[] output = AdapterOutput(tokens, hidden);
        var context = new float[request.Length * LlmAdapter.Width];
        Array.Copy(output, context, output.Length);
        trace?.Output("context", context, LlmAdapter.Width);
        return new[] { context };
    }
}
