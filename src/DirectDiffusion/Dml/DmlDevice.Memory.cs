using SharpGen.Runtime;
using Vortice.Direct3D12;
using Vortice.DXGI;

namespace DirectDiffusion.Dml;

public sealed partial class DmlDevice
{
    // Video memory this device has handed to models and never got back, tracked
    // alongside the pool's own buffers so a reading can say which allocation
    // grew rather than only that something did.
    private ulong _persistentBytes;
    // The same for streamed models, whose weights are in system memory and
    // belong in the shared column.
    private ulong _streamedBytes;

    /// <summary>Every video memory reading taken so far. Sampling costs one
    /// cheap DXGI call per submission, so it is always on; a caller that does
    /// not want the history to grow across a long session clears it.</summary>
    public MemoryLog Memory { get; } = new();

    /// <summary>What the caller is in the middle of, attached to every reading
    /// taken from now on. The device cannot tell a UNet dispatch from a VAE one,
    /// so whoever is driving it labels the phases.</summary>
    public string CurrentStage { get; set; } = "";

    /// <summary>Take a reading now. Submissions sample themselves; this is for
    /// the moments in between — after a model is disposed, say, where the point
    /// is to confirm the memory actually came back.</summary>
    public void Sample(string what)
    {
        if (_adapter3 is null)
        {
            return;
        }
        (QueryVideoMemoryInfo local, QueryVideoMemoryInfo nonLocal) = QueryMemory();
        // The inputs buffer lives in system memory (see DmlBufferPool), so it
        // is reported on its own and counted under shared, not local.
        Memory.Add(CurrentStage, what, local.CurrentUsage, local.Budget, nonLocal.CurrentUsage,
            _persistentBytes + _pool.WindowBytes, _pool.TemporaryBytes, _pool.InputsBytes,
            _pool.OutputsBytes, _pool.TrackedShared + _streamedBytes);
    }

    /// <summary>Video memory as it stands right now, without recording it:
    /// what this process holds, and what the OS is currently willing to let it
    /// hold. The budget is the number worth deciding against — it already falls
    /// when other processes take memory, and crossing it is where the working
    /// set starts spilling to system memory. Both are zero on an adapter that
    /// does not report them, which callers should read as "do not gamble".</summary>
    public (ulong Usage, ulong Budget) VideoMemory()
    {
        if (_adapter3 is null)
        {
            return (0, 0);
        }
        QueryVideoMemoryInfo local = QueryMemory().Local;
        return (local.CurrentUsage, local.Budget);
    }

    /// <summary>DXGI's two segment groups: local is the card's own memory,
    /// non-local the system memory the working set spills into. DXGI refuses
    /// to report on a removed device, and the removal can land here first —
    /// it is noticed asynchronously, after the submission that caused it has
    /// already been waited for — so the refusal is translated into the reason.</summary>
    private (QueryVideoMemoryInfo Local, QueryVideoMemoryInfo NonLocal) QueryMemory()
    {
        try
        {
            return (_adapter3!.QueryVideoMemoryInfo(0, MemorySegmentGroup.Local),
                _adapter3.QueryVideoMemoryInfo(0, MemorySegmentGroup.NonLocal));
        }
        catch (SharpGenException exception)
        {
            Result removed = _d3dDevice.DeviceRemovedReason;
            if (removed.Failure)
            {
                throw new DeviceRemovedException(
                    $"the device was removed: {removed} ({exception.Message})");
            }
            throw;
        }
    }

    /// <summary>A model is giving its weights back.</summary>
    internal void ForgetPersistent(ulong bytes, bool streamed)
    {
        if (streamed)
        {
            _streamedBytes -= bytes;
        }
        else
        {
            _persistentBytes -= bytes;
        }
    }

    /// <summary>Occupy <paramref name="bytes"/> of video memory until the
    /// result is disposed, at the highest residency priority, so that under
    /// pressure the OS pages everything else out first. It stands in for a
    /// smaller card — the only way to test what a run does when the weights
    /// do not fit without owning one.</summary>
    public IDisposable HoldVideoMemory(ulong bytes)
    {
        const ulong chunk = 1UL << 30;
        var buffers = new List<ID3D12Resource>();
        try
        {
            for (ulong held = 0; held < bytes; held += chunk)
            {
                ID3D12Resource buffer = _d3dDevice.CreateCommittedResource(
                    HeapProperties.DefaultHeapProperties, HeapFlags.None,
                    ResourceDescription.Buffer(Math.Min(chunk, bytes - held)),
                    ResourceStates.Common);
                buffers.Add(buffer);
            }
            if (_device1 is not null && buffers.Count > 0)
            {
                _device1.SetResidencyPriority((uint)buffers.Count,
                    buffers.Cast<ID3D12Pageable>().ToArray(),
                    Enumerable.Repeat(ResidencyPriority.Maximum, buffers.Count).ToArray());
            }
            _d3dDevice.MakeResident(buffers.Cast<ID3D12Pageable>().ToArray());
        }
        catch
        {
            // Asking for more than the card has is the likely failure, and
            // the chunks that did fit are not to stay held by a hog that
            // never came to be.
            foreach (ID3D12Resource buffer in buffers)
            {
                buffer.Dispose();
            }
            throw;
        }
        return new Held(buffers);
    }

    private sealed class Held : IDisposable
    {
        private readonly List<ID3D12Resource> _buffers;

        public Held(List<ID3D12Resource> buffers) => _buffers = buffers;

        public void Dispose()
        {
            foreach (ID3D12Resource buffer in _buffers)
            {
                buffer.Dispose();
            }
        }
    }

    /// <summary>What memory looked like when something went wrong. The
    /// system-memory figure is the one that distinguishes the two failures that
    /// look alike: nothing there means the card genuinely ran out, while a large
    /// number means the working set spilled across PCIe and the dispatch was
    /// killed for taking too long rather than for wanting too much.</summary>
    private string DescribeBudget()
    {
        if (_adapter3 is null)
        {
            return "";
        }
        (QueryVideoMemoryInfo local, QueryVideoMemoryInfo nonLocal) = QueryMemory();
        return $" (video memory: {local.CurrentUsage >> 20} MB of a " +
               $"{local.Budget >> 20} MB budget in use, plus " +
               $"{nonLocal.CurrentUsage >> 20} MB in system memory)";
    }
}
