using DirectDiffusion.Graph;
using DirectDiffusion.Tensors;

namespace DirectDiffusion.Models.Krea2;

/// <summary>One block's weights as a block computes with them, whichever
/// way it is built: the query and key projections and their head norms
/// reordered for the rotate-half form, the norms' scales with the one they
/// are stored without. Each is read off the parameters when asked for, and
/// converted again every time.</summary>
internal sealed class Krea2BlockWeights(IReadOnlyDictionary<string, HostTensor> parameters, string prefix)
{
    private const int HeadDim = Krea2Checkpoint.HeadDim;

    public HostTensor Query => Reordered(Stored("attn.wq.weight"));
    public HostTensor Key => Reordered(Stored("attn.wk.weight"));
    public HostTensor Value => Stored("attn.wv.weight");
    public HostTensor Gate => Stored("attn.gate.weight");
    public HostTensor Out => Stored("attn.wo.weight");
    public HostTensor QueryNorm => Reordered(Transformer.ZeroCentred(Stored("attn.qknorm.qnorm.scale")));
    public HostTensor KeyNorm => Reordered(Transformer.ZeroCentred(Stored("attn.qknorm.knorm.scale")));
    public HostTensor PreNorm => Transformer.ZeroCentred(Stored("prenorm.scale"));
    public HostTensor PostNorm => Transformer.ZeroCentred(Stored("postnorm.scale"));

    /// <summary>The block's own six modulation vectors, end to end.</summary>
    public HostTensor Offsets => Stored("mod.lin");

    public HostTensor MlpGate => Stored("mlp.gate.weight");
    public HostTensor MlpUp => Stored("mlp.up.weight");
    public HostTensor MlpDown => Stored("mlp.down.weight");

    private HostTensor Stored(string name) => parameters[$"{prefix}.{name}"];

    private static HostTensor Reordered(HostTensor tensor) => Transformer.PairsToHalves(tensor, HeadDim);
}
