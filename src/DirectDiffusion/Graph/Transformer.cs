using DirectDiffusion.Dml;
using DirectDiffusion.Pipeline;
using DirectDiffusion.Tensors;
using Vortice.DirectML;

namespace DirectDiffusion.Graph;

/// <summary>The pieces a diffusion transformer's blocks are made of that
/// no family owns: the sinusoid of the noise level, the per-head norm on
/// queries and keys, rotary positions in the rotate-half layout, and the
/// adaLN modulation of a LayerNorm. Each takes the head layout as numbers
/// so that a family reads them off its weights rather than fixing them;
/// each computes at the precision it is told, since the blocks run wide
/// (see <see cref="Models.Anima.AnimaDit"/>) while the weights stay
/// narrow.</summary>
public static class Transformer
{
    /// <summary>What a single-stream sequence must be a multiple of when
    /// the blocks compute at half precision. A half-precision GEMM whose
    /// weight is a constant of the graph keeps a second, row-aligned copy
    /// of it in the persistent resource when the rows are not a multiple of
    /// 64 — 4121 rows at 1024² double every block's weights and exhaust
    /// video memory — while at single precision the weight passes through a
    /// Cast first and the GEMM never sees a constant.</summary>
    public const int HalfComputeAlignment = 64;

    /// <summary>The text rows a single-stream sequence is compiled for: the
    /// longest branch's, padded so that the image's tokens and the text
    /// together come to a multiple of <paramref name="alignment"/>.</summary>
    public static int PaddedRows(int imageTokens, int longest, int alignment) =>
        (imageTokens + longest + alignment - 1) / alignment * alignment - imageTokens;

    /// <summary>A query or key projection, or its per-head norm, with each
    /// head's features reordered from adjacent pairs (2i, 2i+1) to halves
    /// (i, d/2+i): the references rotate pairs, <see cref="Rotate"/> rotates
    /// halves, and a norm and a dot product do not care which order the
    /// features come in as long as the query and the key agree.</summary>
    public static HostTensor PairsToHalves(HostTensor tensor, int headDim)
    {
        int[] shape = tensor.Shape;
        int half = headDim / 2;
        int rows = shape[0];
        int columns = shape.Length == 2 ? shape[1] : 1;
        float[] wide = tensor.ToFloats();
        var permuted = new float[wide.Length];
        for (int row = 0; row < rows; row++)
        {
            int head = row / headDim, feature = row % headDim;
            int source = head * headDim + (feature < half ? 2 * feature : 2 * (feature - half) + 1);
            Array.Copy(wide, source * columns, permuted, row * columns, columns);
        }
        return HostTensor.FromFloats(permuted, shape).ConvertTo(tensor.DataType);
    }

    /// <summary>A norm's weight stored zero-centred — the weight less one,
    /// as Qwen-Image's text norm and Krea 2's norms keep it — as the weight
    /// it means, at single precision.</summary>
    public static HostTensor ZeroCentred(HostTensor stored)
    {
        float[] weight = stored.ToFloats();
        for (int i = 0; i < weight.Length; i++)
        {
            weight[i] += 1f;
        }
        return HostTensor.FromFloats(weight, weight.Length);
    }

    /// <summary>The sinusoidal embedding of a time: half cosines then half
    /// sines of t × 10000^(−i/half), i from 0, computed in float as the
    /// references do. <paramref name="time"/> is the model's own time —
    /// the level itself for Cosmos, a thousand times it for Flux.</summary>
    public static float[] Sinusoid(float time, int width)
    {
        int half = width / 2;
        var embedding = new float[width];
        for (int i = 0; i < half; i++)
        {
            float frequency = MathF.Exp(-MathF.Log(10000f) * i / half);
            float angle = time * frequency;
            embedding[i] = MathF.Cos(angle);
            embedding[half + i] = MathF.Sin(angle);
        }
        return embedding;
    }

    /// <summary>What a sequence's length is padded to a multiple of when the
    /// blocks compute at <paramref name="compute"/>; 1 pads nothing.</summary>
    public static int SequenceAlignment(ComputePrecision compute) =>
        compute == ComputePrecision.Float16 ? HalfComputeAlignment : 1;

    /// <summary>Three-axis rotary tables as Flux lays them out, one row per
    /// position and one column per pair of head features: the pairs of
    /// <paramref name="axes"/>[a] features turn with the position's
    /// coordinate on axis a, at frequencies theta^(−2k/axes[a]). The angles
    /// are taken in double, as the references take them, and narrowed after.
    /// Returned as [1, positions, 1, pairs] to broadcast over heads.</summary>
    public static (HostTensor Cos, HostTensor Sin) RopeTables(int[] axes, double theta,
        IReadOnlyList<(double First, double Second, double Third)> positions)
    {
        double[] frequencies = axes.SelectMany(axis => Enumerable.Range(0, axis / 2)
            .Select(k => 1.0 / Math.Pow(theta, 2.0 * k / axis))).ToArray();
        int pairs = frequencies.Length;
        var cos = new float[positions.Count * pairs];
        var sin = new float[positions.Count * pairs];
        for (int row = 0; row < positions.Count; row++)
        {
            (double first, double second, double third) = positions[row];
            int pair = 0;
            for (int axis = 0; axis < axes.Length; axis++)
            {
                double position = axis == 0 ? first : axis == 1 ? second : third;
                for (int k = 0; k < axes[axis] / 2; k++, pair++)
                {
                    double angle = position * frequencies[pair];
                    cos[row * pairs + pair] = (float)Math.Cos(angle);
                    sin[row * pairs + pair] = (float)Math.Sin(angle);
                }
            }
        }
        return (HostTensor.FromFloats(cos, 1, positions.Count, 1, pairs),
            HostTensor.FromFloats(sin, 1, positions.Count, 1, pairs));
    }

    /// <summary>A latent [channels, rows × patch, columns × patch] as tokens,
    /// [1, 1, rows × columns, channels × patch²]: a token's features are its
    /// cells' channels, channel-major, then row, then column.</summary>
    public static HostTensor Patchify(float[] latent, int channels, int rows, int columns, int patch)
    {
        var tokens = new float[latent.Length];
        ForEachCell(channels, rows, columns, patch, (token, cell) => tokens[token] = latent[cell]);
        return HostTensor.FromFloats(tokens, 1, 1, rows * columns, channels * patch * patch);
    }

    /// <summary><see cref="Patchify"/> undone: [1, channels, rows × patch,
    /// columns × patch].</summary>
    public static HostTensor Unpatchify(float[] tokens, int channels, int rows, int columns, int patch)
    {
        var latent = new float[tokens.Length];
        ForEachCell(channels, rows, columns, patch, (token, cell) => latent[cell] = tokens[token]);
        return HostTensor.FromFloats(latent, 1, channels, rows * patch, columns * patch);
    }

    private static void ForEachCell(int channels, int rows, int columns, int patch, Action<int, int> visit)
    {
        int height = rows * patch, width = columns * patch, token = 0;
        for (int i = 0; i < rows; i++)
        {
            for (int j = 0; j < columns; j++)
            {
                for (int c = 0; c < channels; c++)
                {
                    for (int p = 0; p < patch; p++)
                    {
                        for (int q = 0; q < patch; q++)
                        {
                            visit(token++, (c * height + i * patch + p) * width + j * patch + q);
                        }
                    }
                }
            }
        }
    }

    /// <summary>How many rows of queries one attention operator takes at a
    /// time (see <see cref="AttendInChunks"/>).</summary>
    private const int QueryChunk = 1024;

    /// <summary>The first <paramref name="rows"/> queries over every key
    /// under a count of real ones, a chunk of rows per link, since a compiled
    /// graph's scratch is the sum of its intermediates and the scores are
    /// most of it. The four names are the chain's; the pieces are set under
    /// the names returned, in row order, for the caller to join and drop,
    /// and the chain is left cut after the last.</summary>
    public static IReadOnlyList<string> AttendInChunks(GraphChain chain, string query, string key, string value,
        string keyLength, int heads, int rows)
    {
        var chunks = new List<string>();
        for (int start = 0; start < rows; start += QueryChunk)
        {
            string name = $"attended{chunks.Count}";
            chain.Set(name, Layers.Attend(
                Layers.Slice(chain.Get(query), 2, start, Math.Min(QueryChunk, rows - start)),
                chain.Get(key), chain.Get(value), heads, chain.Get(keyLength),
                MultiheadAttentionMaskType.KeySequenceLength));
            chunks.Add(name);
            chain.Cut();
        }
        return chunks;
    }

    /// <summary>Each head's query or key normalized on its own: the packed
    /// [1, 1, tokens, width] viewed as [1, tokens, heads, dim], which the
    /// result stays.</summary>
    public static DmlExpression HeadNorm(ModelBuilder model, DmlExpression x, HostTensor weight,
        int heads, int headDim, float epsilon)
    {
        uint tokens = x.Shape[2];
        DmlExpression view = DmlOps.Reinterpret(x, new[] { 1u, tokens, (uint)heads, (uint)headDim });
        return Layers.RmsNorm(model, view, weight, epsilon);
    }

    /// <summary>Rotary positions over [1, tokens, heads, dim] in the
    /// rotate-half layout: the first half of each head's features turned
    /// against the second by the [1, tokens, 1, dim/2] tables, at single
    /// precision as the references apply them, then back at
    /// <paramref name="compute"/>.</summary>
    public static DmlExpression Rotate(DmlExpression heads, DmlExpression cos, DmlExpression sin,
        int headCount, int headDim, HostDataType compute)
    {
        uint[] shape = heads.Shape;
        int half = headDim / 2;
        DmlExpression wide = Layers.Cast(heads, HostDataType.Float32);
        DmlExpression Half(int offset) => DmlOps.Slice(wide, new[] { 0, 0, 0, offset },
            new[] { 1, (int)shape[1], headCount, half }, new[] { 1, 1, 1, 1 });
        uint[] halfShape = { 1, shape[1], (uint)headCount, (uint)half };
        DmlExpression c = Layers.Broadcast(cos, halfShape);
        DmlExpression s = Layers.Broadcast(sin, halfShape);
        DmlExpression low = Half(0), high = Half(half);
        DmlExpression rotated = DmlOps.Join(new[] { low * c - high * s, high * c + low * s }, axis: 3);
        return Layers.Cast(rotated, compute);
    }

    /// <summary>[1, tokens, heads, dim] back to the packed [1, 1, tokens, width].</summary>
    public static DmlExpression Flat(DmlExpression heads, int width) =>
        DmlOps.Reinterpret(heads, new[] { 1u, 1u, heads.Shape[1], (uint)width });

    /// <summary>LayerNorm without an affine, then (1 + scale), at the
    /// precision the block computes at.</summary>
    public static DmlExpression Modulate(DmlExpression x, DmlExpression scale, float epsilon,
        HostDataType compute) =>
        Layers.Cast(Layers.LayerNorm(x, epsilon) * (scale + 1.0f), compute);

    /// <summary>LayerNorm without an affine, then (1 + scale) and shift, at
    /// the precision the block computes at.</summary>
    public static DmlExpression Modulate(DmlExpression x, DmlExpression shift, DmlExpression scale,
        float epsilon, HostDataType compute) =>
        Layers.Cast(Layers.LayerNorm(x, epsilon) * (scale + 1.0f) + shift, compute);
}
