using DirectDiffusion.Graph;
using DirectDiffusion.Tensors;

namespace DirectDiffusion.Models.QwenImage;

/// <summary>One block's weights as a block computes with them, whichever
/// way it is built: the query and key projections and their head norms
/// reordered for the rotate-half form, and the feed-forward's first
/// projection fused or split as the file has it. Each is read off the
/// parameters when asked for, and converted again every time.</summary>
internal sealed class QwenImageBlockWeights(IReadOnlyDictionary<string, HostTensor> parameters, string prefix,
    int headDim)
{
    public HostTensor Query => Reordered(Stored("attn.to_q.weight"));
    public HostTensor Key => Reordered(Stored("attn.to_k.weight"));
    public HostTensor Value => Stored("attn.to_v.weight");
    public HostTensor Out => Stored("attn.to_out.0.weight");
    public HostTensor QueryNorm => Reordered(Stored("attn.norm_q.weight"));
    public HostTensor KeyNorm => Reordered(Stored("attn.norm_k.weight"));
    public HostTensor MlpDown => Stored("img_mlp.out.weight");

    /// <summary>The gate and up projections as the one matrix the file
    /// keeps them in, or null when it keeps two.</summary>
    public HostTensor? FusedGateUp =>
        parameters.TryGetValue($"{prefix}.{QwenImageCheckpoint.FusedGateUp}", out HostTensor? fused) ? fused : null;

    /// <summary>The two projections apart, however the file keeps them.</summary>
    public (HostTensor Gate, HostTensor Up) GateAndUp()
    {
        if (FusedGateUp is not HostTensor fused)
        {
            return (Stored(QwenImageCheckpoint.GateProjection), Stored(QwenImageCheckpoint.UpProjection));
        }
        int rows = fused.Shape[0] / 2;
        return (fused.SliceRows(0, rows), fused.SliceRows(rows, rows));
    }

    private HostTensor Stored(string name) => parameters[$"{prefix}.{name}"];

    private HostTensor Reordered(HostTensor tensor) => Transformer.PairsToHalves(tensor, headDim);
}
