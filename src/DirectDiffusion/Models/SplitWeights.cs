using DirectDiffusion.Tensors;
using DirectDiffusion.Vae;
using DirectDiffusion.Weights;

namespace DirectDiffusion.Models;

/// <summary>Weights split over three files — a transformer's checkpoint, a
/// text encoder and a VAE — each mapped whole the first time something is
/// read from it, so a run that only wants the VAE never touches the
/// transformer's gigabytes. <see cref="SplitFiles"/> says how each file is
/// recognized and what it is called; this owns the mappings, and as with
/// <see cref="Sdxl.SdxlWeights"/> the tensors handed out are windows onto
/// them, so it is disposed after they have been uploaded or converted and
/// never before.</summary>
public abstract class SplitWeights : IDisposable
{
    private readonly SplitFiles _files;
    private readonly string _checkpointPath;
    private readonly string? _textEncoderPath;
    private readonly string? _vaePath;
    private SafetensorsFile? _checkpoint;
    private string _prefix = "";
    private SafetensorsFile? _textEncoder;
    private SafetensorsFile? _vae;

    /// <param name="files">What the family's files are.</param>
    /// <param name="checkpointPath">The transformer's file, under any of the family's prefixes.</param>
    /// <param name="textEncoderPath">The text encoder's file, when it will be read.</param>
    /// <param name="vaePath">The VAE's file, when it will be read.</param>
    protected SplitWeights(SplitFiles files, string checkpointPath, string? textEncoderPath, string? vaePath)
    {
        _files = files;
        _checkpointPath = checkpointPath;
        _textEncoderPath = textEncoderPath;
        _vaePath = vaePath;
    }

    /// <summary>The transformer's tensors under their bare names — what the
    /// text side runs left out — at half precision, converted lazily as the
    /// graphs read them so no more than one graph's worth of copies exists,
    /// with the <paramref name="loras"/>' deltas folded in the same way. The
    /// files are matched against the whole transformer, text side included,
    /// so one that fits nothing is refused here, before the build starts.</summary>
    public LazyWeights LoadDit(IReadOnlyList<LoraSpec>? loras = null)
    {
        Dictionary<string, HostTensor> raw = ReadCheckpoint();
        LoraPatchSet? patches = loras is { Count: > 0 } ? Patches(raw, loras) : null;
        foreach (string name in raw.Keys.Where(_files.IsTextSide).ToArray())
        {
            raw.Remove(name);
        }
        return new LazyWeights(raw, patches, HostDataType.Float16);
    }

    /// <summary>The tensors of the checkpoint that the text side runs, at
    /// the width the file stored them — or, for a weight a LoRA changes, at
    /// half precision with the delta folded in; the CPU forward widens rows
    /// as it reads.</summary>
    public Dictionary<string, HostTensor> LoadTextSide(IReadOnlyList<LoraSpec>? loras = null)
    {
        Dictionary<string, HostTensor> all = ReadCheckpoint();
        using LoraPatchSet? patches = loras is { Count: > 0 } ? Patches(all, loras) : null;
        return all.Where(pair => _files.IsTextSide(pair.Key)).ToDictionary(
            pair => pair.Key[_files.TextSideRoot.Length..],
            pair => patches?.Apply(pair.Key, pair.Value) ?? pair.Value);
    }

    /// <summary>The language model's tensors, as stored — but for the
    /// weights the <paramref name="loras"/> change, which come at half
    /// precision with the delta folded in. A vision tower or an output head,
    /// which no prompt goes through, is left in the file.</summary>
    public Dictionary<string, HostTensor> LoadTextEncoder(IReadOnlyList<LoraSpec>? loras = null)
    {
        SafetensorsFile file = Open(ref _textEncoder, _textEncoderPath, _files.TextEncoder, _files.IsTextEncoder);
        Dictionary<string, HostTensor> tensors = SafetensorsInspector.ReadQwen3LanguageModel(file);
        if (loras is { Count: > 0 })
        {
            LoraMerge.Apply(tensors, _files.Loras, SplitFiles.Te, loras, _files.TextEncoderAliases);
        }
        return tensors;
    }

    /// <summary>The VAE's tensors as the single-frame 2-D graph wants them,
    /// at float32 — see <see cref="WanVae.SingleFrame"/>.</summary>
    public Dictionary<string, HostTensor> LoadVae() =>
        WanVae.SingleFrame(Open(ref _vae, _vaePath, _files.Vae, _files.IsVae).ReadPrefix(""));

    /// <summary>Every tensor of the transformer's file under its bare name;
    /// the file is mapped on first use and refused when it is not this
    /// family's.</summary>
    private Dictionary<string, HostTensor> ReadCheckpoint() =>
        Open(ref _checkpoint, _checkpointPath, _files.Checkpoint, file =>
        {
            string? prefix = _files.Prefix(file);
            _prefix = prefix ?? "";
            return prefix is not null;
        }).ReadPrefix(_prefix);

    private LoraPatchSet Patches(Dictionary<string, HostTensor> raw, IReadOnlyList<LoraSpec> loras) =>
        LoraPatchSet.Prepare(raw, _files.Loras, SplitFiles.Dit, loras, _files.DitAliases,
            _files.DitParts is { } parts ? key => parts(key, raw[key].Shape[0]) : null);

    /// <summary>The file kept in <paramref name="slot"/>, mapped the first
    /// time and kept only once it is known to be what it should.</summary>
    private static SafetensorsFile Open(ref SafetensorsFile? slot, string? path, string what,
        Func<SafetensorsFile, bool> recognized)
    {
        if (slot is null)
        {
            var file = new SafetensorsFile(path
                ?? throw new InvalidOperationException($"no file was given for {what}"));
            if (!recognized(file))
            {
                file.Dispose();
                throw new InvalidDataException($"{path}: not {what}");
            }
            slot = file;
        }
        return slot;
    }

    public void Dispose()
    {
        _vae?.Dispose();
        _textEncoder?.Dispose();
        _checkpoint?.Dispose();
    }
}
