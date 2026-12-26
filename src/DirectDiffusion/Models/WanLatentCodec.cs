using DirectDiffusion.Dml;
using DirectDiffusion.Graph;
using DirectDiffusion.Pipeline;
using DirectDiffusion.Tensors;
using DirectDiffusion.Vae;

namespace DirectDiffusion.Models;

/// <summary>A Wan-family VAE from the file given for it, on one frame, with
/// the per-channel standardization the transformer was trained in on either
/// side. Two layouts share it: Wan 2.1's, sixteen channels at eight pixels
/// a cell, and the Wan 2.2 one of Qwen-Image 2.1, sixty-four at
/// sixteen.</summary>
public sealed class WanLatentCodec : VaeLatentCodec
{
    private delegate ModelBuilder Builder(DmlDevice device,
        IReadOnlyDictionary<string, HostTensor> parameters, int height, int width);

    private readonly Func<string, string, SplitWeights> _open;
    private readonly Builder _encoder, _decoder;

    private WanLatentCodec(Func<string, string, SplitWeights> open, LatentSpace latent,
        Builder encoder, Builder decoder, ulong decoderWeightBytes)
    {
        _open = open;
        _encoder = encoder;
        _decoder = decoder;
        Latent = latent;
        DecoderWeightBytes = decoderWeightBytes;
    }

    /// <summary>Wan 2.1's. Narrower than SDXL's VAE (96 base channels
    /// against 128) but with more blocks; 500 MiB is a round figure above
    /// what its weights take, until measured.</summary>
    /// <param name="open">The family's weights, from the checkpoint's path and the VAE's.</param>
    public static WanLatentCodec Wan21(Func<string, string, SplitWeights> open) =>
        new(open, WanVae.Latent, WanVae.Encoder, WanVae.Decoder, 500UL << 20);

    /// <summary>The Wan 2.2 layout's. The file is 675 MB of bfloat16,
    /// decoder and encoder alike, widened to single precision for the
    /// graph; 900 MiB is a round figure above the decoder's share, until
    /// measured.</summary>
    /// <param name="open">The family's weights, from the checkpoint's path and the VAE's.</param>
    public static WanLatentCodec Wan22(Func<string, string, SplitWeights> open) =>
        new(open, Wan22Vae.Latent, Wan22Vae.Encoder, Wan22Vae.Decoder, 900UL << 20);

    public override LatentSpace Latent { get; }

    protected override ulong DecoderWeightBytes { get; }

    /// <summary>The single-frame graph's tensors at single precision. A
    /// tensor the file already stores that way is a window onto the mapping
    /// rather than a copy, so the mapping goes back with them and stays open
    /// until they are uploaded.</summary>
    protected override (IDisposable? Mapping, Dictionary<string, HostTensor> Parameters) LoadVae(
        GenerationOptions options)
    {
        SplitWeights weights = _open(options.CheckpointPath,
            options.ComponentPath(SplitFileFamily.VaeComponent.Id)
                ?? throw new ArgumentException("a VAE file is required"));
        try
        {
            return (weights, weights.LoadVae());
        }
        catch
        {
            weights.Dispose();
            throw;
        }
    }

    protected override ModelBuilder BuildEncoder(DmlDevice device,
        IReadOnlyDictionary<string, HostTensor> parameters, int height, int width) =>
        _encoder(device, parameters, height, width);

    protected override ModelBuilder BuildDecoder(DmlDevice device,
        IReadOnlyDictionary<string, HostTensor> parameters, int height, int width) =>
        _decoder(device, parameters, height, width);
}
