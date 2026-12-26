using DirectDiffusion.Pipeline;
using DirectDiffusion.Tensors;
using DirectDiffusion.Weights;

namespace DirectDiffusion.Models;

/// <summary>What a transformer reads for each branch of the guidance: one
/// sequence of context rows, padded to one length since every branch goes
/// through the same compiled graphs, and whatever else the family's
/// transformer reads beside it. The prompt's branch is last; with the
/// guidance off it is the only one.</summary>
public abstract class SequenceConditioning : Conditioning
{
    public const string ContextName = "context";

    private readonly IReadOnlyDictionary<string, HostTensor>[] _branches;

    /// <param name="contexts">Each branch's rows, [rows, width] packed, negative first.</param>
    /// <param name="width">The rows' width.</param>
    /// <param name="length">The length every branch is padded to, from the
    /// longest branch's own.</param>
    /// <param name="beside">What a branch reads beside its context, from the
    /// branch's real rows and the padded length.</param>
    protected SequenceConditioning(IReadOnlyList<float[]> contexts, int width, Func<int, int> length,
        Func<int, int, Dictionary<string, HostTensor>> beside)
    {
        int[] real = contexts.Select(context => CountRows(context, width)).ToArray();
        Rows = length(real.Max());
        _branches = contexts.Select((context, branch) =>
        {
            var padded = new float[Rows * width];
            Array.Copy(context, padded, context.Length);
            Dictionary<string, HostTensor> tensors = beside(real[branch], Rows);
            tensors[ContextName] = HostTensor.FromFloats(padded, 1, 1, Rows, width);
            return (IReadOnlyDictionary<string, HostTensor>)tensors;
        }).ToArray();
    }

    /// <summary>The context length the graphs are compiled for.</summary>
    public int Rows { get; }

    public override int Branches => _branches.Length;

    public override IReadOnlyDictionary<string, HostTensor> Branch(int index) => _branches[index];

    public override string Specialization => Rows.ToString();

    /// <summary>How many rows of <paramref name="width"/> the values are;
    /// refused when they are not whole rows.</summary>
    public static int CountRows(float[] context, int width) =>
        context.Length > 0 && context.Length % width == 0
            ? context.Length / width
            : throw new ArgumentException($"{context.Length} values is not a whole number of rows of {width}");
}

/// <summary>What the transformer families' prompt encoding shares: a text
/// encoder in a file of its own, and a conditioning that is rows, which can
/// come from a file instead.</summary>
public abstract class SplitFileConditioner : IConditioner
{
    public IPromptEncoder Open(GenerationOptions options) => Open(options.CheckpointPath,
        options.ComponentPath(SplitFileFamily.TextEncoderComponent.Id)
            ?? throw new ArgumentException("a text encoder file is required"),
        options.Loras);

    protected abstract IPromptEncoder Open(string checkpointPath, string textEncoderPath,
        IReadOnlyList<LoraSpec> loras);

    /// <summary>Each prompt is encoded at its own length; the branches are
    /// padded to one another when the conditioning is put together.</summary>
    public virtual IReadOnlyList<PromptRequest> Requests(GenerationOptions options, int branches) =>
        Conditioners.Prompts(options, branches).Select(prompt => new PromptRequest(prompt, 0)).ToArray();

    public abstract Conditioning Condition(GenerationOptions options, IReadOnlyList<float[][]> encoded);

    public bool TakesContextRows => true;

    public abstract Conditioning FromContextRows(GenerationOptions options, float[] values);
}
