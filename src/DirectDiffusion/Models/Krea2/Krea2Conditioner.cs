using DirectDiffusion.Graph;
using DirectDiffusion.Pipeline;
using DirectDiffusion.Tensors;
using DirectDiffusion.Text;
using DirectDiffusion.Vae;
using DirectDiffusion.Weights;

namespace DirectDiffusion.Models.Krea2;

/// <summary>What Krea 2's transformer reads for one branch of the guidance,
/// under the names <see cref="Krea2Dit"/> reads them by: the text fusion's
/// rows at the model width, padded with zeros to the longer branch's length
/// since both branches go through the same compiled graphs, and the count of
/// keys every query may read — the image's tokens and this branch's real
/// text. The prompt's branch is last; with the guidance off it is the only
/// one. With the blocks computing at half precision the padding also brings
/// the whole sequence to a multiple of <see cref="Transformer.HalfComputeAlignment"/>
/// rows; the count of real keys closes over it.</summary>
public sealed class Krea2Conditioning : SequenceConditioning
{
    public const string KeyLengthName = "key_length";

    /// <param name="contexts">Each branch's rows, [rows, width] packed, negative first.</param>
    /// <param name="width">The rows' width, the model's.</param>
    /// <param name="imageTokens">The image's tokens.</param>
    /// <param name="alignment">What the sequence's length is padded to a
    /// multiple of; 1 pads only the shorter branch.</param>
    public Krea2Conditioning(IReadOnlyList<float[]> contexts, int width, int imageTokens, int alignment = 1)
        : base(contexts, width, longest => Transformer.PaddedRows(imageTokens, longest, alignment),
            (real, _) => new Dictionary<string, HostTensor>
            {
                [KeyLengthName] = HostTensor.FromInt32(new[] { imageTokens + real }, 1, 1, 1, 1),
            })
    {
    }
}

/// <summary>Krea 2's prompt encoding: Qwen3-VL-4B over the prompt, and over
/// the negative prompt when the guidance is on, then the checkpoint's text
/// fusion, all on the CPU. The cached rows are the fusion's, at the model
/// width — the twelve taps before it are five times larger.</summary>
public sealed class Krea2Conditioner : SplitFileConditioner
{
    protected override IPromptEncoder Open(string checkpointPath, string textEncoderPath,
        IReadOnlyList<LoraSpec> loras) => new Krea2TextEncoder(checkpointPath, textEncoderPath, loras);

    public override Conditioning Condition(GenerationOptions options, IReadOnlyList<float[][]> encoded)
    {
        float[][] rows = encoded.Select(prompt => prompt[0]).ToArray();
        int width;
        using (var checkpoint = new SafetensorsFile(options.CheckpointPath))
        {
            width = ModelWidth(checkpoint);
        }
        return Conditioning(rows, width, options);
    }

    /// <summary>One branch from the text encoder's taps past the dropped
    /// rows — [rows, depths × width] as the reference flattens them — through
    /// this checkpoint's own text fusion, so a small transformer of the real
    /// layout is fed as the reference feeds it.</summary>
    public override Conditioning FromContextRows(GenerationOptions options, float[] values)
    {
        int depths, width, modelWidth;
        using (var checkpoint = new SafetensorsFile(options.CheckpointPath))
        {
            (depths, width) = Krea2Checkpoint.ContextShape(checkpoint);
            modelWidth = ModelWidth(checkpoint);
        }
        int count = SequenceConditioning.CountRows(values, depths * width);
        using var weights = new Krea2Weights(options.CheckpointPath);
        Dictionary<string, HostTensor> fusion = weights.LoadTextSide(options.Loras);
        float[] rows = Krea2TextFusion.Forward(new TowerWeights(fusion), values, count);
        return Conditioning(new[] { rows }, modelWidth, options);
    }

    private static int ModelWidth(SafetensorsFile checkpoint)
    {
        string prefix = Krea2Checkpoint.DitPrefix(checkpoint)
            ?? throw new InvalidDataException("not a Krea 2 checkpoint");
        return checkpoint.TryGetInfo(prefix + "first.weight", out _, out int[] shape) && shape.Length == 2
            ? shape[0]
            : throw new InvalidDataException("the image embedding has an unexpected shape");
    }

    private static Krea2Conditioning Conditioning(IReadOnlyList<float[]> contexts, int width,
        GenerationOptions options)
    {
        int scale = WanVae.Latent.ScaleFactor * Krea2Dit.Patch;
        return new Krea2Conditioning(contexts, width, options.Height / scale * (options.Width / scale),
            Transformer.SequenceAlignment(options.ResolvedCompute));
    }
}
