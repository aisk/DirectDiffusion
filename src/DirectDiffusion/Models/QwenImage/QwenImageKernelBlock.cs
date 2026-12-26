using DirectDiffusion.Dml;
using DirectDiffusion.Graph;
using DirectDiffusion.Kernels;
using DirectDiffusion.Tensors;

namespace DirectDiffusion.Models.QwenImage;

/// <summary>One of Qwen-Image's blocks on the hand-written kernels: the
/// same arithmetic as the graph blocks of <see cref="QwenImageDit"/>, in
/// nine dispatches over the whole sequence. The query, key and value
/// projections are one product over a stacked matrix and are normed and
/// rotated in one pass; the image rows' queries attend every real key and
/// the text rows' queries the text keys causally, both counted from the
/// branch's key length, so no mask table is read; the gate and up
/// projections are one product whose epilogue applies SwiGLU; the
/// attention's and the feed-forward's outputs are added into the residual
/// stream by their products' epilogues.</summary>
internal sealed class QwenImageKernelBlock : KernelLink
{
    private readonly int _tokens;
    private readonly int _contextRows;
    private readonly int _width;
    private readonly int _heads;
    private readonly int _mlpWidth;
    private readonly bool _half;
    private readonly float _epsilon;

    private readonly KernelInput _x, _modulation, _keyLength, _cos, _sin;

    public QwenImageKernelBlock(GraphChain chain, bool half,
        int tokens, int contextRows, int heads, float epsilon, string x, string modulation, string keyLength,
        string cos, string sin, QwenImageBlockWeights block)
    {
        (HostTensor gate, HostTensor up) = block.GateAndUp();
        _tokens = tokens;
        _contextRows = contextRows;
        _width = block.Out.Shape[0];
        _heads = heads;
        _mlpWidth = gate.Shape[0];
        _half = half;
        _epsilon = epsilon;
        long rows = tokens + contextRows;
        _x = new KernelInput(x, HostDataType.Float32, rows * _width);
        _modulation = new KernelInput(modulation, HostDataType.Float32, 2 * 4 * _width);
        _keyLength = new KernelInput(keyLength, HostDataType.Int32, 1);
        _cos = new KernelInput(cos, HostDataType.Float32, rows * (_width / heads / 2));
        _sin = _cos with { Name = sin };

        KernelWeightsBuilder builder = chain.KernelWeights(half);
        builder.Linear("qkv", KernelWeightsBuilder.Stack(block.Query, block.Key, block.Value));
        builder.Linear("out", block.Out);
        builder.Linear("gate_up", KernelWeightsBuilder.InterleaveSwiGlu(gate, up));
        builder.Linear("down", block.MlpDown);
        builder.Vector("norms", KernelWeightsBuilder.AtPrecision(
            block.QueryNorm.ToFloats().Concat(block.KeyNorm.ToFloats()), half));
        Weights = chain.Upload(builder);
    }

    public override IReadOnlyList<KernelInput> Reads => new[] { _x, _modulation, _keyLength, _cos, _sin };

    public override void Run(KernelOps ops, Func<string, DeviceTensor> value)
    {
        int t = _tokens, r = _contextRows, n = t + r, w = _width, h = _heads;
        long e = _half ? 2 : 4;
        HostDataType type = _half ? HostDataType.Float16 : HostDataType.Float32;
        GpuView x = _x.View(value);
        GpuView modulation = _modulation.View(value);
        GpuView cos = _cos.View(value);
        GpuView sin = _sin.View(value);
        GpuView keyLength = _keyLength.View(value);

        using DeviceTensor normedTensor = ops.Allocate(type, n, w);
        using DeviceTensor qkvTensor = ops.Allocate(type, n, 3 * w);
        using DeviceTensor attendedTensor = ops.Allocate(type, n, w);
        using DeviceTensor hiddenTensor = ops.Allocate(type, n, _mlpWidth);
        GpuView normed = GpuView.Of(normedTensor), qkv = GpuView.Of(qkvTensor);
        GpuView attended = GpuView.Of(attendedTensor), hidden = GpuView.Of(hiddenTensor);
        KernelWeights.Bound weights = Weights.Bind();

        // The modulation is [2, 4w]: the noise level's row for the image
        // tokens, time zero's for the text; chunks attention scale,
        // attention gate, feed-forward scale, feed-forward gate.
        int Chunk(int row, int chunk) => row * 4 * w + chunk * w;

        ops.Modulate(x, n, w, w, normed, w, _half, _epsilon,
            new RowVectors(modulation, Chunk(0, 0), Chunk(1, 0), t));
        ops.Linear(normed, n, w, weights.Linear("qkv"), qkv, 3 * w, _half);
        ops.HeadNorm(qkv, _half, 3 * w, qkv, _half, 3 * w, n, 2 * h, h, weights.Vector("norms"), _epsilon,
            (cos, sin, 0));

        // Image queries over every real key; text queries over the text keys, causally.
        ops.Attention(qkv, 3 * w, qkv.From(w * e), 3 * w, qkv.From(2 * w * e), 3 * w, attended, w,
            t, n, h, h, _half, limit: new KernelOps.KeyLimit(keyLength, 0, 0));
        long textRow = (long)t * 3 * w * e;
        ops.Attention(qkv.From(textRow), 3 * w, qkv.From(textRow + w * e), 3 * w,
            qkv.From(textRow + 2 * w * e), 3 * w, attended.From((long)t * w * e), w,
            r, r, h, h, _half, causal: true, limit: new KernelOps.KeyLimit(keyLength, 0, t));

        ops.Residual(attended, n, w, weights.Linear("out"), x, w, _half,
            new RowVectors(modulation, Chunk(0, 1), Chunk(1, 1), t));
        ops.Modulate(x, n, w, w, normed, w, _half, _epsilon,
            new RowVectors(modulation, Chunk(0, 2), Chunk(1, 2), t));
        ops.SwiGlu(normed, n, w, weights.Linear("gate_up"), hidden, _mlpWidth, _half);
        ops.Residual(hidden, n, _mlpWidth, weights.Linear("down"), x, w, _half,
            new RowVectors(modulation, Chunk(0, 3), Chunk(1, 3), t));
    }
}
