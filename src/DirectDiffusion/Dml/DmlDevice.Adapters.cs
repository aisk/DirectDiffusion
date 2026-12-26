using Vortice.DXGI;

namespace DirectDiffusion.Dml;

public sealed partial class DmlDevice
{
    /// <summary>One adapter DirectML could run on. <paramref name="Index"/> is
    /// the value to hand the constructor; indices follow DXGI's
    /// high-performance ordering, so 0 is what the default selection picks.
    /// <paramref name="Software"/> marks CPU rasterizers (WARP). They compute
    /// correctly at a small scale and cannot run a generation at all: a
    /// dispatch touching a buffer over 2 GiB removes the WARP device with
    /// DXGI_ERROR_DRIVER_INTERNAL_ERROR, and half a UNet is ~2.5 GiB. A front
    /// end should list hardware adapters only; the CLI still opens one by
    /// index, for the smoke test and the VAE.</summary>
    public readonly record struct AdapterInfo(
        int Index, string Name, ulong DedicatedMemory, bool Software);

    /// <summary>Every adapter, best first, software renderers last.</summary>
    public static IReadOnlyList<AdapterInfo> EnumerateAdapters()
    {
        using IDXGIFactory6 factory = DXGI.CreateDXGIFactory2<IDXGIFactory6>(false);
        var adapters = new List<AdapterInfo>();
        for (uint i = 0;
             factory.EnumAdapterByGpuPreference(i, GpuPreference.HighPerformance,
                 out IDXGIAdapter1? adapter).Success;
             i++)
        {
            using (adapter)
            {
                AdapterDescription1 description = adapter!.Description1;
                adapters.Add(new AdapterInfo((int)i, description.Description,
                    (ulong)description.DedicatedVideoMemory,
                    (description.Flags & AdapterFlags.Software) != AdapterFlags.None));
            }
        }
        return adapters;
    }
}
