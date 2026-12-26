using DirectDiffusion.Pipeline;
using DirectDiffusion.Tensors;
using DirectDiffusion.Weights;

namespace DirectDiffusion.Models.Anima;

/// <summary>What Anima's transformer cross-attends to: one context sequence
/// per classifier-free-guidance branch, negative first, under the name
/// <see cref="AnimaDit"/> reads it by.</summary>
public sealed class AnimaConditioning : SequenceConditioning
{
    /// <param name="contexts">Each branch's rows, [rows, width] packed, negative first.</param>
    /// <param name="width">The rows' width, the adapter's.</param>
    /// <param name="rows">The length every branch is padded to: 512, or a
    /// longer prompt's own.</param>
    public AnimaConditioning(IReadOnlyList<float[]> contexts, int width, int rows)
        : base(contexts, width, _ => rows, (_, _) => new Dictionary<string, HostTensor>())
    {
    }
}

/// <summary>Anima's prompt encoding: Qwen3 and the adapter over the prompt
/// and the negative prompt, on the CPU.</summary>
public sealed class AnimaConditioner : SplitFileConditioner
{
    protected override IPromptEncoder Open(string checkpointPath, string textEncoderPath,
        IReadOnlyList<LoraSpec> loras) => new AnimaTextEncoder(checkpointPath, textEncoderPath, loras);

    /// <summary>Past 512 tokens a prompt sets the context length; the other
    /// branch is padded to match, so both attend against the same graphs.</summary>
    public override IReadOnlyList<PromptRequest> Requests(GenerationOptions options, int branches)
    {
        string[] prompts = Conditioners.Prompts(options, branches);
        int rows = prompts.Max(AnimaTextEncoder.ContextRows);
        return prompts.Select(prompt => new PromptRequest(prompt, rows)).ToArray();
    }

    public override Conditioning Condition(GenerationOptions options, IReadOnlyList<float[][]> encoded) =>
        new AnimaConditioning(encoded.Select(context => context[0]).ToArray(), LlmAdapter.Width,
            encoded[0][0].Length / LlmAdapter.Width);

    /// <summary>One branch from the adapter's rows, padded with zeros to
    /// the context length as the encoder pads its own.</summary>
    public override Conditioning FromContextRows(GenerationOptions options, float[] values) =>
        new AnimaConditioning(new[] { values }, LlmAdapter.Width,
            Math.Max(AnimaPrompt.ContextLength, SequenceConditioning.CountRows(values, LlmAdapter.Width)));
}
