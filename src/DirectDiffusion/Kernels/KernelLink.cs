using DirectDiffusion.Dml;
using DirectDiffusion.Tensors;

namespace DirectDiffusion.Kernels;

/// <summary>A chain value a kernel link reads, with what the kernels take it
/// for. They bind buffers by address and read bytes, so the chain checks
/// this against the value it carries when the link is added.</summary>
internal readonly record struct KernelInput(string Name, HostDataType Type, long Elements)
{
    /// <summary>Throw unless the chain's value is what the link reads.</summary>
    public void Check(HostDataType type, IReadOnlyList<int> shape)
    {
        long elements = shape.Aggregate(1L, (product, extent) => product * extent);
        if (type != Type || elements != Elements)
        {
            throw new ArgumentException(
                $"{Name} is {type} [{string.Join(", ", shape)}], where the kernels read {Elements} of {Type}");
        }
    }

    /// <summary>The value's buffer, for a dispatch to bind.</summary>
    public GpuView View(Func<string, DeviceTensor> value) => GpuView.Of(value(Name));
}

/// <summary>A link of a <see cref="Graph.GraphChain"/> made of hand-written
/// kernels rather than a DirectML graph — one transformer block with its
/// weights in one <see cref="KernelWeights"/>. It reads the chain's named
/// values (and may update them in place, as a block does the residual
/// stream), records its dispatches, and the chain submits them.</summary>
internal abstract class KernelLink : IDisposable
{
    private KernelWeights? _weights;

    /// <summary>The block's weights, set once its constructor has uploaded them.</summary>
    protected KernelWeights Weights
    {
        get => _weights ?? throw new ObjectDisposedException(GetType().Name);
        set => _weights = value;
    }

    /// <summary>The values the link reads.</summary>
    public abstract IReadOnlyList<KernelInput> Reads { get; }

    /// <summary>Record the link's dispatches.</summary>
    public abstract void Run(KernelOps ops, Func<string, DeviceTensor> value);

    /// <summary>The link's weights, in bytes; none once disposed.</summary>
    public ulong PersistentBytes => _weights?.Size ?? 0;

    /// <summary>Of those, the bytes in system memory.</summary>
    public ulong StreamedBytes => _weights is { Streamed: true } ? _weights.Size : 0;

    public void Dispose()
    {
        _weights?.Dispose();
        _weights = null;
    }
}
