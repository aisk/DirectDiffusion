using DirectDiffusion.Dml;
using DirectDiffusion.Graph;
using DirectDiffusion.Pipeline;
using DirectDiffusion.Sampling;
using DirectDiffusion.Text;
using DirectDiffusion.Vae;
using DirectDiffusion.Weights;
using static DirectDiffusion.Models.CheckpointInspector;

namespace DirectDiffusion.Models.Krea2;

/// <summary>Krea 2 as the pipeline runs it: twelve layers of Qwen3-VL-4B's
/// language model over a chat template and the checkpoint's text fusion on
/// the CPU, the single-stream transformer as a chain of graphs,
/// classifier-free guidance that is off at a scale of 1 — the Turbo model is
/// released to run without it — Wan 2.1's VAE on one frame, and rectified
/// flow with Flux's shift of e^1.15. Three files, the text encoder and the
/// VAE declared as required parts. Raw and Turbo share the layout and are
/// told apart by nothing in the header, so the defaults are Turbo's. Text
/// to image only, for now: the reference images the style workflows splice
/// into the sequence are not done yet.</summary>
public sealed class Krea2Family : SplitFileFamily
{
    public static readonly Krea2Family Instance = new();

    /// <summary>ComfyUI's sampling for the family: Flux's time shift at a
    /// fixed mu of 1.15, the release's own, over Flux's table of ten
    /// thousand training steps.</summary>
    private static readonly ModelSampling Flow =
        new(new FlowShiftSchedule(Math.Exp(1.15), trainTimesteps: 10000), FlowPrediction.Instance);

    private Krea2Family()
    {
    }

    public override string Name => "krea2";

    public override string Title => "Krea 2";

    public override IConditioner Conditioner { get; } = new Krea2Conditioner();

    public override ILatentCodec Codec { get; } =
        WanLatentCodec.Wan21((checkpoint, vae) => new Krea2Weights(checkpoint, vaePath: vae));

    /// <summary>Turbo's: no guidance, one branch. Raw wants 3.5, which its
    /// header does not tell apart.</summary>
    public override float DefaultGuidance => 1f;

    protected override CheckpointKind Kind => CheckpointKind.Krea2;

    protected override SplitFiles Files => Krea2Weights.Files;

    /// <summary>Sentences: the prompt goes into Qwen3-VL's template as
    /// written, and the model is prompted in prose.</summary>
    public override PromptStyle PromptStyle => PromptStyle.Sentences;

    /// <summary>A token is 2×2 latent cells of eight pixels, so a side has
    /// to divide by sixteen.</summary>
    public override int SizeAlignment => Krea2Dit.Patch * WanVae.Latent.ScaleFactor;

    /// <summary>At 1024² the largest link needs 2749 MiB computing at
    /// float32 and 1523 at half precision.</summary>
    public override ulong DenoiserScratchBytes(GenerationOptions options) => DenoiserBudget.ScaleScratch(
        (options.ResolvedCompute == ComputePrecision.Float32 ? 3072UL : 2048UL) << 20,
        options.Height, options.Width);

    public override ModelSampling Sampling(CheckpointReport report, GenerationOptions options) => Flow;

    protected override SplitWeights OpenWeights(string checkpointPath) => new Krea2Weights(checkpointPath);

    protected override IDenoiser Build(DmlDevice device, LazyWeights parameters, GenerationOptions options,
        Conditioning conditioning, ChainSettings settings) =>
        new Krea2Dit(device, parameters, options.Height, options.Width,
            ((Krea2Conditioning)conditioning).Rows, settings);
}
