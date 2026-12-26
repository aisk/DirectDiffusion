using DirectDiffusion.Tensors;
using DirectDiffusion.Text;

namespace DirectDiffusion.Models.Krea2;

/// <summary>Krea 2's bridge from the text encoder to the transformer, which
/// lives in the transformer's file: the encoder's hidden states at twelve
/// depths per token, mixed first across the depths — two blocks that attend
/// among a token's own twelve states — then folded to one state by a learned
/// weighting of the depths, then through two blocks that attend across the
/// prompt, and projected to the model's width. Each block is pre-normed
/// self-attention with a norm on every query and key head and a sigmoid gate
/// on its output, then a SwiGLU feed-forward; no positions, no mask. Run on
/// the CPU once per prompt, as the text encoder before it is.
///
/// The norms store their weight less one (the reference's <c>1 + scale</c>),
/// so it goes back on as the weights are read.</summary>
public static class Krea2TextFusion
{
    private const float NormEpsilon = 1e-5f;
    private const int HeadDim = Krea2Checkpoint.HeadDim;

    /// <summary>How many tokens the blocks across the depths take at a time.</summary>
    private const int TokenBatch = 64;

    /// <summary>The transformer's text rows, [rows, model width], from the
    /// encoder's taps, [rows, depths, width] as <see cref="Text.Qwen.Qwen3TextModel.Taps"/>
    /// lays them out.</summary>
    public static float[] Forward(TowerWeights parameters, float[] taps, int rows)
    {
        float[] projector = parameters.Matrix("txtfusion.projector.weight").ToFloats();
        int depths = projector.Length;
        int width = parameters.Vector("txtfusion.layerwise_blocks.0.prenorm.scale").Length;
        if (taps.Length != rows * depths * width)
        {
            throw new ArgumentException(
                $"{taps.Length} values are not {rows} rows of {depths} taps of {width}");
        }

        // Across the depths: each token's twelve states are a sequence of
        // their own, attended among themselves, then weighted into one. A
        // token reads no other here, so they go a batch at a time, which
        // keeps the buffers from growing with the prompt.
        var folded = new float[rows * width];
        for (int start = 0; start < rows; start += TokenBatch)
        {
            int count = Math.Min(TokenBatch, rows - start);
            float[] x = taps[(start * depths * width)..((start + count) * depths * width)];
            for (int block = 0; block < 2; block++)
            {
                Block(parameters, $"txtfusion.layerwise_blocks.{block}", x, count, depths, width);
            }
            for (int m = 0; m < count; m++)
            {
                for (int d = 0; d < depths; d++)
                {
                    float weight = projector[d];
                    int source = (m * depths + d) * width;
                    for (int i = 0; i < width; i++)
                    {
                        folded[(start + m) * width + i] += weight * x[source + i];
                    }
                }
            }
        }

        // Across the prompt.
        for (int block = 0; block < 2; block++)
        {
            Block(parameters, $"txtfusion.refiner_blocks.{block}", folded, 1, rows, width);
        }

        // To the model width: norm, linear, GELU, linear.
        HostTensor first = parameters.Matrix("txtmlp.1.weight");
        int features = first.Shape[0];
        var normed = new float[rows * width];
        CpuMath.RmsNorm(folded, rows, width, Scale(parameters.Vector("txtmlp.0.scale")), normed, NormEpsilon);
        var hidden = new float[rows * features];
        CpuMath.Linear(normed, rows, width, first, parameters.Vector("txtmlp.1.bias"), hidden, features);
        CpuMath.GeluTanh(hidden, hidden.Length);
        var output = new float[rows * features];
        CpuMath.Linear(hidden, rows, features, parameters.Matrix("txtmlp.3.weight"),
            parameters.Vector("txtmlp.3.bias"), output, features);
        return output;
    }

    /// <summary>A stored zero-centred norm scale as the weight it means.</summary>
    private static float[] Scale(float[] stored)
    {
        var weight = new float[stored.Length];
        for (int i = 0; i < stored.Length; i++)
        {
            weight[i] = stored[i] + 1f;
        }
        return weight;
    }

    /// <summary>One block over <paramref name="sequences"/> independent
    /// sequences of <paramref name="length"/> rows each, in place.</summary>
    private static void Block(TowerWeights parameters, string prefix, float[] x, int sequences,
        int length, int width)
    {
        HostTensor Weight(string name) => parameters.Matrix($"{prefix}.{name}.weight");
        float[] Norm(string name) => Scale(parameters.Vector($"{prefix}.{name}.scale"));

        int rows = sequences * length;
        int queryWidth = Weight("attn.wq").Shape[0];
        int keyWidth = Weight("attn.wk").Shape[0];
        int heads = queryWidth / HeadDim;
        int keyHeads = keyWidth / HeadDim;

        var normed = new float[rows * width];
        var query = new float[rows * queryWidth];
        var key = new float[rows * keyWidth];
        var value = new float[rows * keyWidth];
        var gate = new float[rows * width];
        var attended = new float[rows * queryWidth];

        CpuMath.RmsNorm(x, rows, width, Norm("prenorm"), normed, NormEpsilon);
        CpuMath.Linear(normed, rows, width, Weight("attn.wq"), null, query, queryWidth);
        CpuMath.Linear(normed, rows, width, Weight("attn.wk"), null, key, keyWidth);
        CpuMath.Linear(normed, rows, width, Weight("attn.wv"), null, value, keyWidth);
        CpuMath.Linear(normed, rows, width, Weight("attn.gate"), null, gate, width);
        CpuMath.RmsNorm(query, rows * heads, HeadDim, Norm("attn.qknorm.qnorm"), query, NormEpsilon);
        CpuMath.RmsNorm(key, rows * keyHeads, HeadDim, Norm("attn.qknorm.knorm"), key, NormEpsilon);

        CpuMath.Attention(query, key, value, length, length, heads, keyHeads, HeadDim,
            causal: false, attended, sequences);

        // The output gated by the sigmoid of its own projection.
        for (int i = 0; i < attended.Length; i++)
        {
            attended[i] *= 1f / (1f + MathF.Exp(-gate[i]));
        }
        CpuMath.Linear(attended, rows, queryWidth, Weight("attn.wo"), null, normed, width);
        CpuMath.Add(x, normed, x.Length);

        HostTensor up = Weight("mlp.up");
        int mlpWidth = up.Shape[0];
        var mlpGate = new float[rows * mlpWidth];
        var mlpUp = new float[rows * mlpWidth];
        CpuMath.RmsNorm(x, rows, width, Norm("postnorm"), normed, NormEpsilon);
        CpuMath.Linear(normed, rows, width, Weight("mlp.gate"), null, mlpGate, mlpWidth);
        CpuMath.Linear(normed, rows, width, up, null, mlpUp, mlpWidth);
        CpuMath.Silu(mlpGate, mlpGate.Length);
        CpuMath.Multiply(mlpGate, mlpUp, mlpGate.Length);
        CpuMath.Linear(mlpGate, rows, mlpWidth, Weight("mlp.down"), null, normed, width);
        CpuMath.Add(x, normed, x.Length);
    }
}
