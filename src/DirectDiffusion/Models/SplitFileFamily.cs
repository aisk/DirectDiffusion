using DirectDiffusion.Dml;
using DirectDiffusion.Graph;
using DirectDiffusion.Pipeline;
using DirectDiffusion.Sampling;
using DirectDiffusion.Text;
using DirectDiffusion.Weights;
using static DirectDiffusion.Models.CheckpointInspector;

namespace DirectDiffusion.Models;

/// <summary>What the transformer families share: a run made of three files,
/// the text encoder and the VAE declared as required parts; a flow model,
/// so guidance that is off at a scale of 1 and a schedule from pure noise;
/// and a chain of blocks that takes every weight storage, both compute
/// precisions and the kernels. A family says what its files are
/// (<see cref="SplitFiles"/>), what its sampling is and which transformer
/// it builds. What it cannot do it says through the capabilities, and the
/// pipeline refuses the option.</summary>
public abstract class SplitFileFamily : IModelFamily
{
    /// <summary>The Qwen3 the family's transformer was trained against; no
    /// other reads the prompt for it.</summary>
    public static readonly ModelComponent TextEncoderComponent =
        new("text_encoder", "text encoder", Required: true, PipelineParts.Conditioner);

    /// <summary>The Wan-family VAE the transformer's latents belong to, on a
    /// single frame.</summary>
    public static readonly ModelComponent VaeComponent =
        new("vae", "VAE", Required: true, PipelineParts.Codec, ParametersKey: "VAE");

    private protected SplitFileFamily()
    {
    }

    public abstract string Name { get; }

    public abstract string Title { get; }

    public abstract IConditioner Conditioner { get; }

    public abstract ILatentCodec Codec { get; }

    /// <summary>Off at 1, where the distilled releases run: running the
    /// negative prompt at that scale only doubles every step for a
    /// prediction the arithmetic then throws away.</summary>
    public GuidanceStrategy Guidance => OptionalClassifierFreeGuidance.Instance;

    public abstract float DefaultGuidance { get; }

    public IReadOnlyList<ModelComponent> Components { get; } =
        new[] { TextEncoderComponent, VaeComponent };

    /// <summary>What the inspector calls this family's checkpoint.</summary>
    protected abstract CheckpointKind Kind { get; }

    protected abstract SplitFiles Files { get; }

    /// <summary>The transformer, stored at a width this library reads; the
    /// checkpoint has no other parts to be missing.</summary>
    public bool Runs(CheckpointReport report) =>
        report.Kind == Kind && report.UnsupportedDataType is null;

    /// <summary>The text encoder is read at the layers the transformer was
    /// trained on and no others.</summary>
    public int MaxClipSkip => 0;

    public bool SupportsWeights(WeightStorage weights) => true;

    public bool SupportsCompute(ComputePrecision compute) => true;

    public bool SupportsKernels => true;

    public ComputePrecision DefaultCompute => ComputePrecision.Float16;

    public abstract PromptStyle PromptStyle { get; }

    public abstract int SizeAlignment { get; }

    /// <summary>No Align Your Steps table has been solved for these models.</summary>
    public bool SupportsSchedule(ScheduleKind schedule) =>
        schedule != ScheduleKind.AlignYourSteps;

    /// <summary>A flow model starts from pure noise: the first sigma has to
    /// be 1, which evenly spaced from the last training timestep gives.
    /// Leading starts at 0.98 on twenty steps and 0.95 on eight, a start
    /// the model reads as holding that much of an image, which the noise
    /// does not.</summary>
    public ScheduleKind DefaultSchedule => ScheduleKind.Linspace;

    /// <summary>The transformers' gemms have the token count for rows, a
    /// multiple of 64 at the usual sizes; nothing to advise.</summary>
    public bool SizeWastesMemory(int height, int width) => false;

    public int? NearbyEfficientHeight(int height, int width, int step, int reach, int minimum,
        int maximum) => null;

    public abstract ulong DenoiserScratchBytes(GenerationOptions options);

    public ComponentVerdict InspectComponent(ModelComponent component, string path)
    {
        if (component == TextEncoderComponent)
        {
            // Another Qwen3 — of another width, or with or without a vision
            // tower where this one is not — is a text encoder, but not the
            // one the transformer was trained on.
            return ComponentVerdicts.Inspect(path, file =>
                Files.IsTextEncoder(file) ? ComponentVerdict.Accepted
                : SafetensorsInspector.IsQwen3TextEncoder(file) ? ComponentVerdict.WrongArchitecture
                : ComponentVerdict.NotThisComponent);
        }
        if (component == VaeComponent)
        {
            // A Wan VAE of another latent width, or Stable Diffusion's, bare
            // or inside a checkpoint: a VAE, but not one this transformer
            // was trained against.
            return ComponentVerdicts.Inspect(path, file =>
                Files.IsVae(file) ? ComponentVerdict.Accepted
                : SafetensorsInspector.IsWanVae(file) || SafetensorsInspector.IsBareVae(file)
                  || SafetensorsInspector.HasPrefix(file, "first_stage_model.") ? ComponentVerdict.WrongArchitecture
                : ComponentVerdict.NotThisComponent);
        }
        throw new ArgumentException($"{Title} has no component named {component.Id}");
    }

    public abstract ModelSampling Sampling(CheckpointReport report, GenerationOptions options);

    /// <summary>The weights of the checkpoint alone.</summary>
    protected abstract SplitWeights OpenWeights(string checkpointPath);

    /// <summary>Build the transformer from its weights, for the options'
    /// size and the conditioning's rows.</summary>
    protected abstract IDenoiser Build(DmlDevice device, LazyWeights parameters, GenerationOptions options,
        Conditioning conditioning, ChainSettings settings);

    public IDenoiser BuildDenoiser(DmlDevice device, GenerationOptions options,
        Conditioning conditioning, ulong? residentBudget, CancellationToken cancellation)
    {
        // The tensors are windows onto the mapped checkpoint, so it stays open
        // until the graphs have been compiled and the weights uploaded.
        using SplitWeights weights = OpenWeights(options.CheckpointPath);
        using LazyWeights parameters = weights.LoadDit(options.Loras);
        cancellation.ThrowIfCancellationRequested();
        return Build(device, parameters, options, conditioning, ChainSettings.For(options, residentBudget));
    }

    public void ReadDenoiserWeights(string checkpointPath, Action<LazyWeights> read)
    {
        using SplitWeights weights = OpenWeights(checkpointPath);
        using LazyWeights parameters = weights.LoadDit();
        read(parameters);
    }
}
