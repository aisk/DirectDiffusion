using DirectDiffusion.Graph;
using DirectDiffusion.Pipeline;
using DirectDiffusion.Tensors;
using DirectDiffusion.Vae;
using DirectDiffusion.Weights;

namespace DirectDiffusion.Models.QwenImage;

/// <summary>What Qwen-Image 2.1's transformer reads for one branch of the
/// guidance, under the names <see cref="QwenImageDit"/> reads them by: the
/// text encoder's rows padded with zeros to the longer branch's length,
/// since both branches go through the same compiled graphs; the causal
/// table the text rows attend under, closed over the padding; the count of
/// keys the image rows may read, its own tokens plus the real text; and
/// the rotary tables, whose image rows are placed after this branch's own
/// text length, as the reference places them with no padding at all. The
/// prompt's branch is last; with the guidance off it is the only one.
/// With the blocks computing at half precision the padding also brings
/// the whole sequence to a multiple of
/// <see cref="Transformer.HalfComputeAlignment"/> rows; it changes
/// nothing the model reads, since the count of real keys and the causal
/// table close over it.</summary>
public sealed class QwenImageConditioning : SequenceConditioning
{
    public const string TextMaskName = "text_mask";
    public const string KeyLengthName = "key_length";
    public const string CosName = "cos";
    public const string SinName = "sin";

    public static readonly string[] Names = { ContextName, TextMaskName, KeyLengthName, CosName, SinName };

    /// <param name="contexts">Each branch's rows, [rows, width] packed, negative first.</param>
    /// <param name="width">The rows' width, the text encoder's.</param>
    /// <param name="latentRows">The latent's height in cells.</param>
    /// <param name="latentColumns">And its width.</param>
    /// <param name="alignment">What the sequence's length — the image's
    /// tokens and the rows — is padded to a multiple of; 1 pads only the
    /// shorter branch.</param>
    public QwenImageConditioning(IReadOnlyList<float[]> contexts, int width, int latentRows, int latentColumns,
        int alignment = 1)
        : base(contexts, width,
            longest => Transformer.PaddedRows(latentRows * latentColumns, longest, alignment),
            (real, rows) => Beside(latentRows, latentColumns, real, rows))
    {
    }

    private static Dictionary<string, HostTensor> Beside(int latentRows, int latentColumns, int real, int rows)
    {
        (HostTensor cos, HostTensor sin) = QwenImageDit.RopeTables(latentRows, latentColumns, real, rows);
        return new Dictionary<string, HostTensor>
        {
            [TextMaskName] = HostTensor.FromInt32(CausalTable(real, rows), 1, 1, rows, rows),
            [KeyLengthName] = HostTensor.FromInt32(new[] { latentRows * latentColumns + real }, 1, 1, 1, 1),
            [CosName] = cos,
            [SinName] = sin,
        };
    }

    /// <summary>The boolean table the text rows attend under: row i may
    /// read key j where j ≤ i and j is a real token — the causal triangle,
    /// closed over the padding rows past <paramref name="real"/>. A padding
    /// row's own query reads the real tokens, which keeps its softmax
    /// finite; nothing reads the row back.</summary>
    public static int[] CausalTable(int real, int rows)
    {
        var mask = new int[rows * rows];
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j <= i && j < real; j++)
            {
                mask[i * rows + j] = 1;
            }
        }
        return mask;
    }

}

/// <summary>Qwen-Image 2.1's prompt encoding: Qwen3-VL over the prompt, and
/// over the negative prompt when the guidance is on, on the CPU.</summary>
public sealed class QwenImageConditioner : SplitFileConditioner
{
    protected override IPromptEncoder Open(string checkpointPath, string textEncoderPath,
        IReadOnlyList<LoraSpec> loras) => new QwenImageTextEncoder(checkpointPath, textEncoderPath, loras);

    public override Conditioning Condition(GenerationOptions options, IReadOnlyList<float[][]> encoded) =>
        Conditioning(encoded.Select(rows => rows[0]).ToArray(), QwenImageTextEncoder.Width, options);

    /// <summary>One branch from rows at the width this checkpoint's text
    /// input projects, read off its header — a small transformer of the
    /// real shape has a small width.</summary>
    public override Conditioning FromContextRows(GenerationOptions options, float[] values)
    {
        int width;
        using (var checkpoint = new SafetensorsFile(options.CheckpointPath))
        {
            width = QwenImageCheckpoint.ContextWidth(checkpoint);
        }
        return Conditioning(new[] { values }, width, options);
    }

    private static QwenImageConditioning Conditioning(IReadOnlyList<float[]> contexts, int width,
        GenerationOptions options)
    {
        int scale = Wan22Vae.Latent.ScaleFactor;
        return new QwenImageConditioning(contexts, width, options.Height / scale, options.Width / scale,
            Transformer.SequenceAlignment(options.ResolvedCompute));
    }
}
