using DirectDiffusion.Dml;
using DirectDiffusion.Graph;
using DirectDiffusion.Pipeline;
using DirectDiffusion.Sampling;
using DirectDiffusion.Text;
using DirectDiffusion.Vae;
using DirectDiffusion.Weights;
using static DirectDiffusion.Models.CheckpointInspector;

namespace DirectDiffusion.Models.Anima;

/// <summary>Anima as the pipeline runs it: a Qwen3-0.6B text encoder read
/// through the checkpoint's own adapter on the CPU, the Cosmos-shaped
/// transformer as a chain of graphs, classifier-free guidance that is off
/// at a scale of 1 — where the turbo model runs — the Wan 2.1
/// VAE on one frame, and rectified flow with a shift of 3 — three files where
/// SDXL has one, the text encoder and the VAE declared as required parts.
/// What it does not do yet — reading the text encoder short of its last
/// layer — it says so through the capabilities, and the pipeline refuses
/// the option.</summary>
public sealed class AnimaFamily : SplitFileFamily
{
    public static readonly AnimaFamily Instance = new();

    /// <summary>ComfyUI's sampling settings for the family: shift 3 on the
    /// straight line, every release the same.</summary>
    private static readonly ModelSampling Flow =
        new(new FlowShiftSchedule(3.0), FlowPrediction.Instance);

    private AnimaFamily()
    {
    }

    public override string Name => "anima";

    public override string Title => "Anima";

    public override IConditioner Conditioner { get; } = new AnimaConditioner();

    public override ILatentCodec Codec { get; } =
        WanLatentCodec.Wan21((checkpoint, vae) => new AnimaWeights(checkpoint, vaePath: vae));

    /// <summary>ComfyUI's for the base model; the turbo model wants 1,
    /// which its header does not tell apart.</summary>
    public override float DefaultGuidance => 4f;

    protected override CheckpointKind Kind => CheckpointKind.Anima;

    protected override SplitFiles Files => AnimaWeights.Files;

    /// <summary>Tags: the model is trained on Danbooru tags, and its encoder
    /// takes the prompt as weighted segments (<see cref="AnimaPrompt"/>).</summary>
    public override PromptStyle PromptStyle => PromptStyle.Tags;

    /// <summary>The transformer's patches are two latent cells, eight pixels
    /// each, so a side has to divide by sixteen; Cosmos pads in the graph,
    /// this does not.</summary>
    public override int SizeAlignment => AnimaDit.Patch * WanVae.Latent.ScaleFactor;

    /// <summary>2048 MiB measured for the transformer at 1024² with its
    /// blocks computing at single precision (see <see cref="AnimaDit"/>),
    /// four times what the UNet takes at half. Kept for half precision too,
    /// which needs less: the budget errs toward room to spare.</summary>
    public override ulong DenoiserScratchBytes(GenerationOptions options) => DenoiserBudget.ScaleScratch(
        2048UL << 20, options.Height, options.Width);

    public override ModelSampling Sampling(CheckpointReport report, GenerationOptions options) => Flow;

    protected override SplitWeights OpenWeights(string checkpointPath) => new AnimaWeights(checkpointPath);

    protected override IDenoiser Build(DmlDevice device, LazyWeights parameters, GenerationOptions options,
        Conditioning conditioning, ChainSettings settings) =>
        new AnimaDit(device, parameters, options.Height, options.Width,
            ((AnimaConditioning)conditioning).Rows, settings);
}
