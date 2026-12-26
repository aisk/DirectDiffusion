using Vortice.Direct3D12;

namespace DirectDiffusion.Dml;

public sealed unsafe partial class DmlDevice
{
    // --- Hand-written compute kernels -------------------------------------
    // They record into the same command list as DirectML, bind every buffer
    // as a root UAV (the pool's buffers all live in UNORDERED_ACCESS; only
    // the copies of streamed weights transition anything, around themselves)
    // and submit through the same residency and removal checks.

    internal ID3D12Device D3D12 => _d3dDevice;

    private Kernels.KernelLibrary? _kernels;

    /// <summary>The hand-written kernels, their root signature made on first use.</summary>
    internal Kernels.KernelLibrary Kernels => _kernels ??= new Kernels.KernelLibrary(this);

    private ID3D12RootSignature? _boundRootSignature;
    private ID3D12PipelineState? _boundPipeline;

    /// <summary>Record one dispatch of a hand-written kernel.</summary>
    internal void RecordKernel(ID3D12RootSignature rootSignature, ID3D12PipelineState pipeline,
        ReadOnlySpan<uint> constants, ReadOnlySpan<ulong> uavAddresses,
        uint groupsX, uint groupsY, uint groupsZ)
    {
        _recording = true;
        if (!ReferenceEquals(_boundRootSignature, rootSignature))
        {
            _list.SetComputeRootSignature(rootSignature);
            _boundRootSignature = rootSignature;
        }
        if (!ReferenceEquals(_boundPipeline, pipeline))
        {
            _list.SetPipelineState(pipeline);
            _boundPipeline = pipeline;
        }
        if (constants.Length > 0)
        {
            fixed (uint* data = constants)
            {
                _list.SetComputeRoot32BitConstants(0, (uint)constants.Length, data, 0);
            }
        }
        for (int i = 0; i < uavAddresses.Length; i++)
        {
            _list.SetComputeRootUnorderedAccessView((uint)(1 + i), uavAddresses[i]);
        }
        _list.Dispatch(groupsX, groupsY, groupsZ);
    }

    /// <summary>Make every earlier write visible to every later read.</summary>
    internal void RecordUavBarrier()
    {
        _recording = true;
        _list.ResourceBarrierUnorderedAccessView(null!);
    }

    /// <summary>Copy <paramref name="size"/> bytes between two buffers that
    /// both sit in UNORDERED_ACCESS (or, for a source in system memory that
    /// is only ever copied from, COPY_SOURCE).</summary>
    internal void RecordCopy(ID3D12Resource destination, ulong destinationOffset,
        ID3D12Resource source, ulong sourceOffset, ulong size, bool sourceIsCopySource)
    {
        _recording = true;
        _list.ResourceBarrierTransition(destination, ResourceStates.UnorderedAccess, ResourceStates.CopyDest);
        if (!sourceIsCopySource)
        {
            _list.ResourceBarrierTransition(source, ResourceStates.UnorderedAccess, ResourceStates.CopySource);
        }
        _list.CopyBufferRegion(destination, destinationOffset, source, sourceOffset, size);
        if (!sourceIsCopySource)
        {
            _list.ResourceBarrierTransition(source, ResourceStates.CopySource, ResourceStates.UnorderedAccess);
        }
        _list.ResourceBarrierTransition(destination, ResourceStates.CopyDest, ResourceStates.UnorderedAccess);
    }

    /// <summary>Something the next submission touches besides the pool.</summary>
    internal void AddResident(ID3D12Pageable pageable) => _residencySet.Add(pageable);

    /// <summary>Run what has been recorded since the last submission, with
    /// the pool and whatever <see cref="AddResident"/> named made resident
    /// first, and wait for it.</summary>
    internal void SubmitKernels(string what)
    {
        var extra = new HashSet<ID3D12Pageable>(_residencySet);
        _residencySet.Clear();
        _pool.CollectInto(_residencySet);
        extra.ExceptWith(_residencySet);
        _residencySet.AddRange(extra);
        ExecuteAndWait(what);
    }

    /// <summary>The pool's window buffer, grown to at least
    /// <paramref name="size"/>: where streamed weights are copied before a
    /// dispatch reads them.</summary>
    internal ID3D12Resource Window(ulong size)
    {
        // A second use within one submission would overwrite (or, grown,
        // free) the window an earlier recorded dispatch still reads.
        if (_windowBound)
        {
            throw new InvalidOperationException("the window is already bound in this submission");
        }
        _pool.EnsureWindow(size);
        _windowBound = true;
        return _pool.Window;
    }

    private bool _windowBound;

    // Whether the open list holds kernel work that has not been submitted.
    // A buffer such work reads may already be back in the pool (a block
    // returns its scratch as soon as its dispatches are recorded, for the
    // next one to rent in command order), so the pool must not let go of
    // anything, and nothing else may submit, until the work has run.
    private bool _recording;

    private void RequireNothingRecorded(string what)
    {
        if (_recording)
        {
            throw new InvalidOperationException($"{what} in the middle of recorded kernels");
        }
    }

    // Set between a submission closing the list and resetting it: a failed
    // submission leaves it closed, and closing it again would throw.
    private bool _listClosed;

    /// <summary>Throw away whatever has been recorded since the last
    /// submission: a kernel link that failed partway must not leave
    /// dispatches behind for the next submission to run against buffers
    /// that are gone by then.</summary>
    internal void AbandonRecording()
    {
        _residencySet.Clear();
        _boundRootSignature = null;
        _boundPipeline = null;
        _windowBound = false;
        _recording = false;
        _recordedKernelSeconds = 0;
        // A lost device has nothing left to reuse, and resetting its list
        // would only throw over the failure that is being reported.
        if (_d3dDevice.DeviceRemovedReason.Failure)
        {
            return;
        }
        if (!_listClosed)
        {
            _list.Close();
        }
        _allocator.Reset();
        _list.Reset(_allocator);
        _listClosed = false;
    }

    /// <summary>How long one submission of kernels may be estimated to run.
    /// Windows resets a GPU that does not answer for two seconds, so work
    /// recorded past this is submitted in parts; a quarter of that leaves
    /// room for estimates that are off.</summary>
    internal double KernelSubmitSeconds { get; set; } = 0.5;

    private double _recordedKernelSeconds;

    /// <summary>Account for a dispatch estimated to take
    /// <paramref name="seconds"/> before it is recorded: what is recorded so
    /// far is submitted first when the two together would run past
    /// <see cref="KernelSubmitSeconds"/>. A dispatch is never split here;
    /// one too long on its own is the caller's to cut into parts.</summary>
    internal void BeforeKernelWork(double seconds)
    {
        if (SubmitsFirst(_recordedKernelSeconds, seconds, KernelSubmitSeconds))
        {
            SubmitKernels("kernels");
        }
        _recordedKernelSeconds += seconds;
    }

    /// <summary>Whether what is recorded has to go before more is added. An
    /// empty list never does, however long the addition.</summary>
    internal static bool SubmitsFirst(double recorded, double next, double limit) =>
        recorded > 0 && recorded + next > limit;

    /// <summary>A buffer of video memory for a model's weights, or of system
    /// memory (write-combined, CPU-written, only ever copied from) when
    /// <paramref name="streamed"/>, counted in the device's memory figures
    /// until <see cref="ForgetPersistent"/>.</summary>
    internal ID3D12Resource CreateWeightBuffer(ulong size, bool streamed)
    {
        ID3D12Resource buffer;
        if (streamed)
        {
            buffer = _d3dDevice.CreateCommittedResource(
                new HeapProperties(CpuPageProperty.WriteCombine, MemoryPool.L0), HeapFlags.None,
                ResourceDescription.Buffer(size), ResourceStates.CopySource);
            _streamedBytes += size;
        }
        else
        {
            buffer = _d3dDevice.CreateCommittedResource(
                HeapProperties.DefaultHeapProperties, HeapFlags.None,
                ResourceDescription.Buffer(size, ResourceFlags.AllowUnorderedAccess),
                ResourceStates.Common);
            _persistentBytes += size;
            _device1?.SetResidencyPriority(1, new ID3D12Pageable[] { buffer },
                new[] { ResidencyPriority.High });
        }
        return buffer;
    }

    /// <summary>Fill a video-memory buffer from the host through the staging
    /// buffer, a chunk per submission. The buffer is left in
    /// UNORDERED_ACCESS, where everything the kernels bind lives.</summary>
    internal void UploadToBuffer(ID3D12Resource destination, ulong destinationOffset,
        ReadOnlySpan<byte> data, bool firstUse)
    {
        // It submits what is recorded: never in the middle of a kernel link.
        RequireNothingRecorded("an upload");
        const int chunk = 256 << 20;
        bool promoted = !firstUse;
        try
        {
            for (int offset = 0; offset < data.Length; offset += chunk)
            {
                int size = Math.Min(chunk, data.Length - offset);
                _pool.EnsureInputs((ulong)size);
                byte* mapped = _pool.Inputs.Map<byte>(0);
                try
                {
                    fixed (byte* source = data.Slice(offset, size))
                    {
                        Buffer.MemoryCopy(source, mapped, size, size);
                    }
                }
                finally
                {
                    _pool.Inputs.Unmap(0);
                }
                _residencySet.Clear();
                _residencySet.Add(destination);
                _residencySet.Add(_pool.Inputs);
                // A buffer created in COMMON is promoted to COPY_DEST by its
                // first copy; after that it lives in UNORDERED_ACCESS.
                if (promoted)
                {
                    _list.ResourceBarrierTransition(destination,
                        ResourceStates.UnorderedAccess, ResourceStates.CopyDest);
                }
                _list.ResourceBarrierTransition(_pool.Inputs,
                    ResourceStates.UnorderedAccess, ResourceStates.CopySource);
                _list.CopyBufferRegion(destination, destinationOffset + (ulong)offset, _pool.Inputs, 0,
                    (ulong)size);
                _list.ResourceBarrierTransition(_pool.Inputs,
                    ResourceStates.CopySource, ResourceStates.UnorderedAccess);
                _list.ResourceBarrierTransition(destination,
                    ResourceStates.CopyDest, ResourceStates.UnorderedAccess);
                promoted = true;
                ExecuteAndWait("upload weights");
            }
        }
        finally
        {
            _pool.ReleaseStaging();
        }
    }
}
