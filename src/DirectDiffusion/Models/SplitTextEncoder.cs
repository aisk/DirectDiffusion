using DirectDiffusion.Pipeline;
using DirectDiffusion.Text;
using DirectDiffusion.Weights;

namespace DirectDiffusion.Models;

/// <summary>A transformer family's text side with its weights open: the
/// Qwen3 text encoder and whatever of the checkpoint the text side runs
/// after it, with any LoRA's deltas folded in as they are read. All of it on
/// the CPU, off the mapped files, which stay open for the life of this
/// object.</summary>
public abstract class SplitTextEncoder : IPromptEncoder
{
    private readonly SplitWeights _weights;
    private readonly TowerWeights _textEncoder;
    private readonly TowerWeights _textSide;

    /// <summary>Takes over <paramref name="weights"/>, and disposes them if
    /// they do not load.</summary>
    protected SplitTextEncoder(SplitWeights weights, IReadOnlyList<LoraSpec>? loras)
    {
        _weights = weights;
        try
        {
            _textEncoder = new TowerWeights(weights.LoadTextEncoder(loras));
            _textSide = new TowerWeights(weights.LoadTextSide(loras));
        }
        catch
        {
            weights.Dispose();
            throw;
        }
    }

    /// <summary>The language model's weights.</summary>
    protected TowerWeights TextEncoder => _textEncoder;

    /// <summary>The checkpoint's own part of the text side; empty for a
    /// family that has none.</summary>
    protected TowerWeights TextSide => _textSide;

    public abstract float[][] Encode(PromptRequest request, IEncoderTrace? trace = null);

    /// <summary>The rows past the first <paramref name="drop"/>: a chat
    /// template's opening is encoded with the prompt and not handed on.</summary>
    protected static float[] DropRows(float[] rows, int drop, int width) => rows[(drop * width)..];

    public void Dispose()
    {
        _textEncoder.Clear();
        _textSide.Clear();
        _weights.Dispose();
    }
}
