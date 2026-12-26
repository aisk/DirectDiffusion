using DirectDiffusion.Dml;
using DirectDiffusion.Graph;
using DirectDiffusion.Tensors;
using DirectDiffusion.Weights;
using DirectDiffusion.Vae;

namespace DirectDiffusion.Models.Krea2;

/// <summary>Krea 2's diffusion transformer: a single stream of tokens — the
/// latent in 2×2 patches, one token each, and the text fusion's rows —
/// through twenty-eight identical blocks of self-attention with three-axis
/// rotary positions, grouped-query heads, a norm on every query and key
/// head and a sigmoid gate on the output, then a SwiGLU feed-forward; each
/// half modulated by six vectors, the shared projection of the noise level
/// plus the block's own offsets. The flow the sampler steps along comes out
/// of the image tokens.
///
/// Nothing is masked in the reference: every token sees every other. Here
/// the sequence is laid out image first, then the text and the padding a
/// shorter branch carries (both branches of the guidance go through the
/// same compiled graphs), and a count of real keys closes the padding off.
/// The order changes nothing the model computes: the text sits at position
/// zero on every rotary axis wherever it is in the sequence.
///
/// Built as a chain of graphs, several per block (a compiled graph's
/// scratch is the sum of its intermediates), with the weights stored at
/// half precision, the residual stream, the norms, the rotary positions, the
/// embeddings and the final layer at single precision, and the products and
/// the attention inside the blocks at the precision asked for
/// (<see cref="Pipeline.GenerationOptions.DenoiserCompute"/>).
/// The rotary positions are Flux's, which turn adjacent feature pairs; the
/// query and key projections and their norms are permuted once on the host
/// so the rotate-half form the graph has does the same thing
/// (<see cref="Transformer.PairsToHalves"/>). The key and value heads are repeated
/// across the query heads that share them before the attention.</summary>
public sealed class Krea2Dit : ChainDenoiser
{
    public const int LatentChannels = WanVae.LatentChannels;
    public const int Patch = 2;
    private const int HeadDim = Krea2Checkpoint.HeadDim;
    private const float NormEpsilon = 1e-5f;
    private const double RopeTheta = 1000;

    /// <summary>How many features of a head turn with each rotary axis: the
    /// reference index (always zero here), the row, the column.</summary>
    private static readonly int[] RopeAxes = { 32, 48, 48 };

    // The names values travel under between links.
    private const string Latent = "latent";
    private const string Time = "time";
    private const string Cos = "cos";
    private const string Sin = "sin";
    private const string X = "x";
    private const string Temb = "temb";
    private const string Modulation = "modulation";
    private const string Query = "query";
    private const string Key = "key";
    private const string Value = "value";
    private const string Gate = "gate";
    private const string Out = "out";

    private const HostDataType Narrow = HostDataType.Float16;
    private const HostDataType Wide = HostDataType.Float32;

    private readonly HostDataType _compute;
    private readonly int _cellRows;
    private readonly int _cellColumns;
    private readonly int _contextRows;
    private readonly int _blocks;
    private readonly int _width;
    private readonly int _heads;
    private readonly int _keyHeads;
    private readonly int _timeWidth;
    private readonly bool _kernels;
    private readonly HostTensor _cos;
    private readonly HostTensor _sin;

    /// <param name="contextRows">The text rows every branch is padded to
    /// (<see cref="Krea2Conditioning.Rows"/>).</param>
    public Krea2Dit(DmlDevice device, IReadOnlyDictionary<string, HostTensor> parameters,
        int height, int width, int contextRows, ChainSettings? settings = null)
    {
        settings ??= new ChainSettings();
        _kernels = settings.Kernels;
        _compute = settings.HalfCompute ? HostDataType.Float16 : Wide;
        int scale = WanVae.Latent.ScaleFactor * Patch;
        if (height % scale != 0 || width % scale != 0)
        {
            throw new ArgumentException($"{width}x{height} does not divide into {scale}-pixel tokens");
        }
        _cellRows = height / scale;
        _cellColumns = width / scale;
        _contextRows = contextRows;

        // The widths from the weights themselves, so a small model of the
        // same layout runs through the same graphs.
        int[] embedding = LazyWeights.ShapeOf(parameters, "first.weight");
        if (embedding.Length != 2 || embedding[1] != LatentChannels * Patch * Patch)
        {
            throw new InvalidDataException(
                $"first.weight is [{string.Join(", ", embedding)}], not [width, {LatentChannels * Patch * Patch}]");
        }
        _width = embedding[0];
        _heads = LazyWeights.ShapeOf(parameters, "blocks.0.attn.wq.weight")[0] / HeadDim;
        _keyHeads = LazyWeights.ShapeOf(parameters, "blocks.0.attn.wk.weight")[0] / HeadDim;
        if (_heads * HeadDim != _width || _keyHeads == 0 || _heads % _keyHeads != 0)
        {
            throw new InvalidDataException($"{_heads} query heads over {_keyHeads} key heads do not group");
        }
        _timeWidth = LazyWeights.ShapeOf(parameters, "tmlp.0.weight")[1];
        _blocks = 0;
        while (parameters.ContainsKey($"blocks.{_blocks}.attn.wq.weight"))
        {
            _blocks++;
        }
        (_cos, _sin) = RopeTables(_cellRows, _cellColumns, _contextRows);

        Build(device, Narrow, settings, chain => Build(chain, parameters));
    }

    /// <summary>The image's tokens: one per 2×2 cells of the latent.</summary>
    public int Tokens => _cellRows * _cellColumns;

    /// <summary>The flow at <paramref name="latent"/> for noise level
    /// <paramref name="sigma"/>, under one branch of <see cref="Krea2Conditioning"/>.
    /// The level is this model's time, scaled by a thousand in the embedding.</summary>
    public override HostTensor Predict(HostTensor latent, double timestep, double sigma,
        IReadOnlyDictionary<string, HostTensor> conditioning)
    {
        var inputs = new Dictionary<string, HostTensor>
        {
            [Latent] = Transformer.Patchify(latent.ToFloats(), LatentChannels, _cellRows, _cellColumns, Patch),
            [Time] = HostTensor.FromFloats(Transformer.Sinusoid((float)(sigma * 1000.0), _timeWidth),
                1, 1, 1, _timeWidth),
            [Cos] = _cos,
            [Sin] = _sin,
            [Krea2Conditioning.ContextName] = conditioning[Krea2Conditioning.ContextName],
            [Krea2Conditioning.KeyLengthName] = conditioning[Krea2Conditioning.KeyLengthName],
        };
        return Transformer.Unpatchify(Chain.Run(inputs).ToFloats(), LatentChannels, _cellRows, _cellColumns, Patch);
    }

    // --- CPU-side pieces -----------------------------------------------------

    /// <summary>The rotary tables, one row per token in the order the graph
    /// holds them — the image's tokens in row-major order, then
    /// <paramref name="contextRows"/> text and padding rows — and one column
    /// per pair of head features: the first 16 pairs turn with the first
    /// axis, the next 24 with the second, the last 24 with the third, at
    /// frequencies 1000^(−2k/d) over each axis's d features. An image token
    /// sits at (0, row, column); text sits at (0, 0, 0), which turns
    /// nothing. Returned as [1, tokens, 1, 64] to broadcast over heads.</summary>
    public static (HostTensor Cos, HostTensor Sin) RopeTables(int rows, int columns, int contextRows)
    {
        var positions = new (double, double, double)[rows * columns + contextRows];
        for (int token = 0; token < rows * columns; token++)
        {
            positions[token] = (0, token / columns, token % columns);
        }
        return Transformer.RopeTables(RopeAxes, RopeTheta, positions);
    }

    // --- Graph construction ------------------------------------------------

    private int SequenceLength => Tokens + _contextRows;

    /// <summary>A block's six modulation vectors end to end, for one link:
    /// the shared projection of the time plus the block's own offsets.</summary>
    private DmlExpression Vectors(GraphChain chain, HostTensor offsets) =>
        chain.Get(Modulation) + chain.Current.Constant(offsets, new[] { 1, 1, 1, 6 * _width }, Wide);

    /// <summary>One of <see cref="Vectors"/>, spread over the sequence.</summary>
    private DmlExpression Vector(DmlExpression vectors, int index) =>
        Layers.Broadcast(Layers.Slice(vectors, 3, index * _width, _width),
            new[] { 1u, 1u, (uint)SequenceLength, (uint)_width });

    /// <summary>RMSNorm with the stored scale plus one, then (1 + scale) and
    /// shift, at the precision the block computes at.</summary>
    private DmlExpression Modulate(ModelBuilder model, DmlExpression x, HostTensor norm,
        DmlExpression scale, DmlExpression shift) =>
        Layers.Cast(Layers.RmsNorm(model, x, norm, NormEpsilon) * (scale + 1.0f) + shift, _compute);

    private DmlExpression HeadNorm(ModelBuilder model, DmlExpression x, HostTensor weight, int heads) =>
        Transformer.HeadNorm(model, x, weight, heads, HeadDim, NormEpsilon);

    /// <summary>[1, 1, N, keyHeads × 128] to [1, 1, N, heads × 128], each key
    /// head repeated for the query heads that share it — the reference's
    /// <c>repeat_interleave</c>.</summary>
    private DmlExpression Repeat(DmlExpression packed)
    {
        uint n = packed.Shape[2];
        int group = _heads / _keyHeads;
        if (group == 1)
        {
            return packed;
        }
        DmlExpression view = DmlOps.Reinterpret(packed, new[] { n, (uint)_keyHeads, 1u, (uint)HeadDim });
        DmlExpression repeated = DmlOps.Identity(Layers.Broadcast(view,
            new[] { n, (uint)_keyHeads, (uint)group, (uint)HeadDim }));
        return DmlOps.Reinterpret(repeated, new[] { 1u, 1u, n, (uint)_width });
    }

    /// <summary>The block's attention, cut into links: the projections with
    /// their heads normed and rotated and the gate; then the queries over
    /// every key under the count of real ones, a chunk of rows per link;
    /// then the pieces joined, gated and projected out.</summary>
    private DmlExpression Attention(GraphChain chain, DmlExpression x, Krea2BlockWeights block)
    {
        ModelBuilder model = chain.Current;
        DmlExpression cos = chain.Get(Cos);
        DmlExpression sin = chain.Get(Sin);
        DmlExpression query = Transformer.Rotate(
            HeadNorm(model, Layers.Linear(model, x, block.Query), block.QueryNorm, _heads),
            cos, sin, _heads, HeadDim, _compute);
        DmlExpression key = Transformer.Rotate(
            HeadNorm(model, Layers.Linear(model, x, block.Key), block.KeyNorm, _keyHeads),
            cos, sin, _keyHeads, HeadDim, _compute);
        chain.Set(Query, Transformer.Flat(query, _width));
        chain.Set(Key, Repeat(Transformer.Flat(key, _keyHeads * HeadDim)));
        chain.Set(Value, Repeat(Layers.Linear(model, x, block.Value)));
        chain.Set(Gate, DmlOps.ActivationSigmoid(Layers.Linear(model, x, block.Gate)));
        chain.Cut();

        IReadOnlyList<string> chunks = Transformer.AttendInChunks(chain, Query, Key, Value,
            Krea2Conditioning.KeyLengthName, _heads, SequenceLength);

        model = chain.Current;
        DmlExpression attended = chunks.Count == 1
            ? chain.Get(chunks[0])
            : DmlOps.Join(chunks.Select(chain.Get).ToList(), axis: 2);
        attended *= chain.Get(Gate);
        chain.Drop(Query);
        chain.Drop(Key);
        chain.Drop(Value);
        chain.Drop(Gate);
        foreach (string name in chunks)
        {
            chain.Drop(name);
        }
        return Layers.Linear(model, attended, block.Out);
    }

    /// <summary>SwiGLU: SiLU of the gate projection times the up
    /// projection, down to the width.</summary>
    private static DmlExpression FeedForward(ModelBuilder model, DmlExpression x, Krea2BlockWeights block) =>
        Layers.Linear(model,
            Layers.Silu(Layers.Linear(model, x, block.MlpGate)) * Layers.Linear(model, x, block.MlpUp),
            block.MlpDown);

    /// <summary>One block, over several links (see <see cref="Attention"/>):
    /// the residual stream and the modulation are read again in the link
    /// that adds the attention back and runs the feed-forward.</summary>
    private void Block(GraphChain chain, Krea2BlockWeights block)
    {
        ModelBuilder model = chain.Current;
        DmlExpression vectors = Vectors(chain, block.Offsets);
        DmlExpression normed = Modulate(model, chain.Get(X), block.PreNorm, Vector(vectors, 0), Vector(vectors, 1));
        DmlExpression result = Attention(chain, normed, block);

        model = chain.Current;
        vectors = Vectors(chain, block.Offsets);
        DmlExpression x = chain.Get(X);
        x += Vector(vectors, 2) * Layers.Cast(result, Wide);

        normed = Modulate(model, x, block.PostNorm, Vector(vectors, 3), Vector(vectors, 4));
        result = FeedForward(model, normed, block);
        x += Vector(vectors, 5) * Layers.Cast(result, Wide);
        chain.Set(X, x);
    }

    private void Build(GraphChain chain, IReadOnlyDictionary<string, HostTensor> parameters)
    {
        int tokens = Tokens;
        int length = SequenceLength;
        chain.Input(Latent, new[] { 1, 1, tokens, LatentChannels * Patch * Patch }, Wide);
        chain.Input(Time, new[] { 1, 1, 1, _timeWidth }, Wide);
        chain.Input(Krea2Conditioning.ContextName, new[] { 1, 1, _contextRows, _width }, Wide);
        chain.Input(Krea2Conditioning.KeyLengthName, new[] { 1, 1, 1, 1 }, HostDataType.Int32);
        chain.Input(Cos, new[] { 1, length, 1, HeadDim / 2 }, Wide);
        chain.Input(Sin, new[] { 1, length, 1, HeadDim / 2 }, Wide);

        // The embeddings: the latent's tokens through their projection, the
        // text rows as the fusion made them, into one wide sequence; the
        // time through its two layers, and on to the projection every
        // block's modulation shares.
        ModelBuilder model = chain.Current;
        DmlExpression image = Layers.Linear(model, chain.Get(Latent), parameters["first.weight"],
            parameters["first.bias"]);
        chain.Set(X, DmlOps.Join(new[] { image, chain.Get(Krea2Conditioning.ContextName) }, axis: 2));
        chain.Drop(Latent);
        chain.Drop(Krea2Conditioning.ContextName);

        DmlExpression temb = Layers.Linear(model,
            Layers.GeluTanh(Layers.Linear(model, chain.Get(Time), parameters["tmlp.0.weight"], parameters["tmlp.0.bias"])),
            parameters["tmlp.2.weight"], parameters["tmlp.2.bias"]);
        chain.Set(Temb, temb);
        chain.Set(Modulation, Layers.Linear(model, Layers.GeluTanh(temb), parameters["tproj.1.weight"],
            parameters["tproj.1.bias"]));
        chain.Drop(Time);
        chain.Cut();

        for (int block = 0; block < _blocks; block++)
        {
            if (_kernels)
            {
                chain.AddKernels(new Krea2KernelBlock(chain, _compute == Narrow,
                    length, _heads, _keyHeads, NormEpsilon, X, Modulation, Krea2Conditioning.KeyLengthName,
                    Cos, Sin, new Krea2BlockWeights(parameters, $"blocks.{block}")));
                continue;
            }
            Block(chain, new Krea2BlockWeights(parameters, $"blocks.{block}"));
            chain.Cut();
        }

        // The final layer reads the image rows only, modulated by the time
        // embedding plus its own two offsets.
        model = chain.Current;
        DmlExpression x = Layers.Slice(chain.Get(X), 2, 0, tokens);
        DmlExpression time = chain.Get(Temb);
        DmlExpression offsets = model.Constant(parameters["last.modulation.lin"], new[] { 1, 1, 2, _width }, Wide);
        uint[] spread = { 1u, 1u, (uint)tokens, (uint)_width };
        DmlExpression scale = Layers.Broadcast(time + Layers.Slice(offsets, 2, 0, 1), spread);
        DmlExpression shift = Layers.Broadcast(time + Layers.Slice(offsets, 2, 1, 1), spread);
        DmlExpression normed = Layers.RmsNorm(model, x, Transformer.ZeroCentred(parameters["last.norm.scale"]), NormEpsilon)
                               * (scale + 1.0f) + shift;
        chain.Set(Out, Layers.Linear(model, normed, parameters["last.linear.weight"], parameters["last.linear.bias"]));
        chain.Drop(X);
        chain.Drop(Temb);
        chain.Drop(Modulation);
        chain.Drop(Krea2Conditioning.KeyLengthName);
        chain.Drop(Cos);
        chain.Drop(Sin);
        chain.Finish(Out);
    }

}
