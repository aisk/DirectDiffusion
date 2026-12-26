using System.Runtime.CompilerServices;
using DirectDiffusion.Dml;
using DirectDiffusion.Pipeline;
using DirectDiffusion.Tensors;

namespace DirectDiffusion.Tests;

/// <summary>What the cache gives back and what it releases. The devices are
/// only ever compared, so blank objects stand in for them.</summary>
public class DenoiserCacheTests
{
    private static readonly DenoiserCache.Key Key = new("sdxl", @"C:\a.safetensors", 1, 2, 1024, 1024, "77", 1,
        WeightStorage.Float16, ComputePrecision.Float16, DenoiserBackend.DirectML, "");

    [Test]
    public void TheSameModelComesBackOnce()
    {
        DmlDevice device = Blank();
        using var cache = new DenoiserCache { Enabled = true };
        var model = new Model();
        Assert.That(cache.Return(device, Key, model));
        Assert.That(cache.IsLoaded);
        Assert.That(cache.Borrow(device, Key), Is.SameAs(model));
        Assert.That(cache.IsLoaded, Is.False, "borrowed");
        Assert.That(cache.Borrow(device, Key), Is.Null);
        Assert.That(model.Disposals, Is.Zero, "the borrower's now");
    }

    [Test]
    public void AModelThatDoesNotMatchIsReleased()
    {
        DmlDevice device = Blank();
        using var cache = new DenoiserCache { Enabled = true };
        foreach ((DmlDevice Device, DenoiserCache.Key Key) asked in new[]
                 {
                     (Blank(), Key), (device, Key with { Width = 512 }), (device, Key with { Loras = "one" }),
                     (device, Key with { Compute = ComputePrecision.Float32 }),
                 })
        {
            var model = new Model();
            cache.Return(device, Key, model);
            Assert.That(cache.Borrow(asked.Device, asked.Key), Is.Null);
            Assert.That(model.Disposals, Is.EqualTo(1), "before its replacement is built");
            Assert.That(cache.IsLoaded, Is.False);
        }
    }

    [Test]
    public void OnceItStopsKeepingAReturnedModelIsReleased()
    {
        DmlDevice device = Blank();
        using var cache = new DenoiserCache { Enabled = true };
        var held = new Model();
        cache.Return(device, Key, held);
        cache.StopKeeping();
        Assert.That(held.Disposals, Is.Zero, "left for the thread that runs the device");
        Assert.That(cache.Borrow(device, Key), Is.Null);
        Assert.That(held.Disposals, Is.EqualTo(1));

        var returned = new Model();
        Assert.That(cache.Return(device, Key, returned), Is.False);
        Assert.That(returned.Disposals, Is.EqualTo(1));
    }

    [Test]
    public void TurningItOffReleasesWhatIsHeld()
    {
        var cache = new DenoiserCache { Enabled = true };
        var model = new Model();
        cache.Return(Blank(), Key, model);
        cache.Enabled = false;
        Assert.That(model.Disposals, Is.EqualTo(1));
    }

    /// <summary>A model is built again when it takes more video memory than
    /// is allowed now, or streams weights that are now wanted resident.</summary>
    [Test]
    public void AModelIsMeasuredAgainstTheMemoryAskedFor()
    {
        var resident = new Model { PersistentBytes = 100 };
        var streamed = new Model { PersistentBytes = 100, StreamedBytes = 60 };
        GenerationOptions all = new(), auto = new() { DenoiserAutoBudget = true };
        GenerationOptions Budget(ulong bytes) => new() { DenoiserResidentBytes = bytes };

        Assert.That(DenoiserCache.Misfit(resident, all), Is.Null);
        Assert.That(DenoiserCache.Misfit(resident, auto), Is.Null);
        Assert.That(DenoiserCache.Misfit(resident, Budget(100)), Is.Null);
        Assert.That(DenoiserCache.Misfit(resident, Budget(99)), Does.Contain("budget"));

        Assert.That(DenoiserCache.Misfit(streamed, all), Does.Contain("streamed"));
        Assert.That(DenoiserCache.Misfit(streamed, auto), Is.Null);
        Assert.That(DenoiserCache.Misfit(streamed, Budget(40)), Is.Null);
        Assert.That(DenoiserCache.Misfit(streamed, Budget(39)), Does.Contain("budget"));
    }

    [Test]
    public void ASkipIsTakenOnce()
    {
        var skip = new ImageSkip();
        Assert.That(skip.Take(), Is.False);
        skip.Request();
        skip.Request();
        Assert.That(skip.Take());
        Assert.That(skip.Take(), Is.False);
        skip.Request();
        skip.Clear();
        Assert.That(skip.Take(), Is.False, "asked for before this image began");
    }

    private static DmlDevice Blank() => (DmlDevice)RuntimeHelpers.GetUninitializedObject(typeof(DmlDevice));

    private sealed class Model : IDenoiser
    {
        public int Disposals { get; private set; }
        public ulong PersistentBytes { get; init; }
        public ulong StreamedBytes { get; init; }
        public ulong ResidentBytes => PersistentBytes - StreamedBytes;
        public ulong TemporaryBytes => 0;
        public int GraphCount => 1;

        public HostTensor Predict(HostTensor latent, double timestep, double sigma,
            IReadOnlyDictionary<string, HostTensor> conditioning) => throw new NotSupportedException();

        public void Dispose() => Disposals++;
    }
}
