using DirectDiffusion.Dml;
using DirectDiffusion.Graph;
using DirectDiffusion.Pipeline;
using DirectDiffusion.Sampling;
using DirectDiffusion.Text;
using DirectDiffusion.Vae;
using DirectDiffusion.Weights;
using static DirectDiffusion.Models.CheckpointInspector;

namespace DirectDiffusion.Models.QwenImage;

/// <summary>Qwen-Image 2.1 as the pipeline runs it: Qwen3-VL-8B's language
/// model over a chat template on the CPU, the single-stream transformer as
/// a chain of graphs, classifier-free guidance that is off at a scale of
/// 1 — the model is released to run without it — the Wan 2.2-layout VAE
/// on one frame, and rectified flow with a shift set from the image's
/// size. Three files, the text encoder and the VAE declared as required
/// parts. Text to image only, for now: the reference images an edit
/// splices into the sequence, the alpha the VAE also makes and the text's
/// cache across steps are not done yet, and what is not done is said
/// through the capabilities so the pipeline refuses it.</summary>
public sealed class QwenImageFamily : SplitFileFamily
{
    public static readonly QwenImageFamily Instance = new();

    /// <summary>The scheduler's dynamic shift, from the release's scheduler
    /// config: the log-shift runs linearly from 0.5 at 256 image tokens to
    /// 0.9 at 8192, so 1024² (4096 tokens) gets 0.69, which is also the
    /// constant ComfyUI settled on.</summary>
    private const double BaseTokens = 256, MaxTokens = 8192, BaseShift = 0.5, MaxShift = 0.9;

    private QwenImageFamily()
    {
    }

    public override string Name => "qwen-image";

    public override string Title => "Qwen-Image 2.1";

    public override IConditioner Conditioner { get; } = new QwenImageConditioner();

    public override ILatentCodec Codec { get; } =
        WanLatentCodec.Wan22((checkpoint, vae) => new QwenImageWeights(checkpoint, vaePath: vae));

    /// <summary>The release's: no guidance, one branch.</summary>
    public override float DefaultGuidance => 1f;

    protected override CheckpointKind Kind => CheckpointKind.QwenImage;

    protected override SplitFiles Files => QwenImageWeights.Files;

    /// <summary>Sentences: the prompt goes into Qwen3-VL's template as
    /// written, with no splitting and no weights, and the model is prompted
    /// in prose, Chinese included.</summary>
    public override PromptStyle PromptStyle => PromptStyle.Sentences;

    /// <summary>One latent cell is one token and sixteen pixels, so a side
    /// has to divide by sixteen.</summary>
    public override int SizeAlignment => QwenImageDit.Patch * Wan22Vae.Latent.ScaleFactor;

    /// <summary>1834 MiB measured at 1024² with each block cut into six
    /// links (one block as one graph took 9 GiB: a compiled graph's scratch
    /// is the sum of its intermediates); 2048 leaves a margin.</summary>
    public override ulong DenoiserScratchBytes(GenerationOptions options) => DenoiserBudget.ScaleScratch(
        2048UL << 20, options.Height, options.Width);

    /// <summary>The shift for this run's image: exp of the log-shift the
    /// token count reads off the line, baked into the training table.</summary>
    public override ModelSampling Sampling(CheckpointReport report, GenerationOptions options)
    {
        int scale = Wan22Vae.Latent.ScaleFactor * QwenImageDit.Patch;
        double tokens = (double)(options.Height / scale) * (options.Width / scale);
        return new ModelSampling(new FlowShiftSchedule(Math.Exp(Mu(tokens))), FlowPrediction.Instance);
    }

    /// <summary>diffusers' calculate_shift over the release's constants.</summary>
    public static double Mu(double imageTokens)
    {
        double m = (MaxShift - BaseShift) / (MaxTokens - BaseTokens);
        double b = BaseShift - m * BaseTokens;
        return imageTokens * m + b;
    }

    protected override SplitWeights OpenWeights(string checkpointPath) => new QwenImageWeights(checkpointPath);

    protected override IDenoiser Build(DmlDevice device, LazyWeights parameters, GenerationOptions options,
        Conditioning conditioning, ChainSettings settings) =>
        new QwenImageDit(device, parameters, options.Height, options.Width,
            ((QwenImageConditioning)conditioning).Rows, settings);
}
