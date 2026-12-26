using System.Runtime.InteropServices;
using DirectDiffusion.Dml;
using DirectDiffusion.Kernels;
using DirectDiffusion.Tensors;

namespace DirectDiffusion.Tests;

/// <summary>What the hand-written kernels are given: where a block's
/// weights go, how work is cut, what a link says it reads and what a shader
/// is compiled from. None of it needs a device.</summary>
public class KernelTests
{
    [Test]
    public void AWeightIsLaidOutAtABoundaryAndWrittenAtHalfPrecision()
    {
        var builder = new KernelWeightsBuilder(int8: false);
        HostTensor first = Matrix(2, 4, i => i), second = Matrix(1, 4, i => -i);
        builder.Linear("both", KernelWeightsBuilder.Stack(first, second));
        builder.Vector("scale", new[] { 0.1f, 0.2f });
        (Dictionary<string, KernelWeights.Entry> entries, ulong size) = builder.Layout();

        KernelWeights.Entry both = entries["both"], scale = entries["scale"];
        Assert.That((both.Offset, both.Bytes, both.Rows, both.Columns, both.Int8), Is.EqualTo((0UL, 24UL, 3, 4, false)));
        Assert.That((scale.Offset, scale.Bytes), Is.EqualTo((256UL, 8UL)));
        Assert.That(size, Is.EqualTo(512));

        byte[] image = builder.Image(entries, size);
        Assert.That(MemoryMarshal.Cast<byte, Half>(image)[..12].ToArray().Select(value => (float)value),
            Is.EqualTo(first.ToFloats().Concat(second.ToFloats())));
        Assert.That(MemoryMarshal.Cast<byte, float>(image.AsSpan(256, 8)).ToArray(), Is.EqualTo(new[] { 0.1f, 0.2f }));
    }

    /// <summary>A large matrix becomes int8 with its scales after it, by the
    /// same rule and to the same bytes as the graphs' quantizer; a small one
    /// beside it does not.</summary>
    [Test]
    public void ALargeMatrixIsQuantizedAsTheGraphsQuantizeIt()
    {
        var builder = new KernelWeightsBuilder(int8: true);
        HostTensor large = Matrix(256, 256, i => MathF.Sin(i)), small = Matrix(2, 32, i => i);
        builder.Linear("large", large);
        builder.Linear("small", small);
        (Dictionary<string, KernelWeights.Entry> entries, ulong size) = builder.Layout();
        KernelWeights.Entry entry = entries["large"];
        Assert.That(entry.Int8);
        Assert.That((entry.Bytes, entry.ScalesOffset, entry.ScalesBytes), Is.EqualTo((65536UL, 65536UL, 256UL * 8 * 2)));
        Assert.That(entries["small"].Int8, Is.False);

        byte[] image = builder.Image(entries, size);
        (HostTensor values, HostTensor scales) = BlockQuantizer.Quantize(large, 256);
        Assert.That(image.AsSpan(0, 65536).SequenceEqual(values.Data.Span));
        Assert.That(image.AsSpan(65536, 4096).SequenceEqual(scales.Data.Span));
    }

    [Test]
    public void WeightsThatDoNotGoTogetherAreRefused()
    {
        var builder = new KernelWeightsBuilder(int8: false);
        Assert.That(() => builder.Linear("none"), Throws.ArgumentException.With.Message.Contains("none"));
        Assert.That(() => builder.Linear("uneven", Matrix(2, 4, i => i), Matrix(2, 5, i => i)),
            Throws.ArgumentException);
        builder.Vector("twice", new float[1]);
        builder.Vector("twice", new float[1]);
        Assert.That(() => builder.Layout(), Throws.ArgumentException.With.Message.Contains("twice"));
    }

    [Test]
    public void TheGateAndUpRowsAlternateInBlocks()
    {
        const int block = KernelOps.SwiGluBlock;
        HostTensor gate = Matrix(2 * block, 1, i => i), up = Matrix(2 * block, 1, i => 1000 + i);
        var builder = new KernelWeightsBuilder(int8: false);
        builder.Linear("gate_up", KernelWeightsBuilder.InterleaveSwiGlu(gate, up));
        (Dictionary<string, KernelWeights.Entry> entries, ulong size) = builder.Layout();
        float[] rows = MemoryMarshal.Cast<byte, Half>(builder.Image(entries, size))[..(4 * block)]
            .ToArray().Select(value => (float)value).ToArray();
        Assert.That(rows[..block], Is.EqualTo(Enumerable.Range(0, block)));
        Assert.That(rows[block..(2 * block)], Is.EqualTo(Enumerable.Range(1000, block)));
        Assert.That(rows[(2 * block)..(3 * block)], Is.EqualTo(Enumerable.Range(block, block)));
        Assert.That(rows[(3 * block)..], Is.EqualTo(Enumerable.Range(1000 + block, block)));

        Assert.That(() => KernelWeightsBuilder.InterleaveSwiGlu(Matrix(block + 1, 1, i => i), Matrix(block + 1, 1, i => i)),
            Throws.ArgumentException);
    }

    [Test]
    public void WorkIsCutIntoWholeTilesThatFitTheLimit()
    {
        Assert.That(KernelOps.PartSize(4096, 16, seconds: 0.2, limit: 0.25), Is.EqualTo(4096), "short enough whole");
        Assert.That(KernelOps.PartSize(4096, 16, seconds: 1, limit: 0.25), Is.EqualTo(1024));
        Assert.That(KernelOps.PartSize(4100, 16, seconds: 1, limit: 0.25), Is.EqualTo(1040), "rounded up to a tile");
        Assert.That(KernelOps.PartSize(4096, 16, seconds: 1e6, limit: 0.25), Is.EqualTo(16), "never less than one");
    }

    [Test]
    public void GroupsPastOneAxisFoldOntoTwo()
    {
        Assert.That(KernelOps.Fold(1), Is.EqualTo((1u, 1u)));
        Assert.That(KernelOps.Fold(65535), Is.EqualTo((65535u, 1u)));
        Assert.That(KernelOps.Fold(65536), Is.EqualTo((65535u, 2u)));
        Assert.That(KernelOps.Fold(3 * 65535), Is.EqualTo((65535u, 3u)));
    }

    [Test]
    public void WhatIsRecordedGoesFirstWhenMoreWouldPassTheLimit()
    {
        Assert.That(DmlDevice.SubmitsFirst(recorded: 0.3, next: 0.1, limit: 0.5), Is.False);
        Assert.That(DmlDevice.SubmitsFirst(recorded: 0.45, next: 0.1, limit: 0.5), Is.True);
        Assert.That(DmlDevice.SubmitsFirst(recorded: 0, next: 2, limit: 0.5), Is.False, "nothing to submit");
    }

    /// <summary>The kernels read bytes, so a value of another type or size
    /// is refused where the link joins the chain.</summary>
    [Test]
    public void ALinkRefusesAValueOfAnotherTypeOrSize()
    {
        var input = new KernelInput("x", HostDataType.Float32, 4 * 8);
        Assert.That(() => input.Check(HostDataType.Float32, new[] { 1, 1, 4, 8 }), Throws.Nothing);
        Assert.That(() => input.Check(HostDataType.Float16, new[] { 1, 1, 8, 8 }),
            Throws.ArgumentException.With.Message.Contains("x"), "the same bytes");
        Assert.That(() => input.Check(HostDataType.Float32, new[] { 1, 1, 4, 9 }), Throws.ArgumentException);
    }

    [Test]
    public void EveryShaderIsExpandedWhole()
    {
        string[] shaders = typeof(ShaderCompiler).Assembly.GetManifestResourceNames()
            .Where(name => name.StartsWith("Kernels.", StringComparison.Ordinal))
            .Select(name => name["Kernels.".Length..]).ToArray();
        Assert.That(shaders, Has.Member("gemm.hlsl").And.Member("common.hlsl"));
        foreach (string shader in shaders)
        {
            Assert.That(ShaderCompiler.Expand(shader), Does.Not.Contain("#include"), shader);
        }
        string common = ShaderCompiler.Expand("common.hlsl").Trim();
        string gemm = ShaderCompiler.Expand("gemm.hlsl");
        Assert.That(gemm, Does.Contain(common));
        Assert.That(gemm.IndexOf(common, StringComparison.Ordinal), Is.EqualTo(gemm.LastIndexOf(common, StringComparison.Ordinal)), "once");
        Assert.That(() => ShaderCompiler.Expand("nothing.hlsl"), Throws.InstanceOf<FileNotFoundException>());
    }

    /// <summary>A cached shader is found again by everything that went into
    /// it, whatever order its defines came in, and by nothing less.</summary>
    [Test]
    public void AShadersKeyIsWhatItWasCompiledFrom()
    {
        KeyValuePair<string, string> a = new("A", "1"), b = new("B", "2");
        string Key(string compiler, string source, params KeyValuePair<string, string>[] defines) =>
            ShaderCompiler.Key(compiler, ShaderCompiler.Arguments(defines, "cs_6_4", sixteenBitTypes: true), source);

        string key = Key("dxc 1", "void main() {}", a, b);
        Assert.That(Key("dxc 1", "void main() {}", b, a), Is.EqualTo(key));
        Assert.That(new[]
        {
            Key("dxc 2", "void main() {}", a, b), Key("dxc 1", "void main() { }", a, b),
            Key("dxc 1", "void main() {}", a), Key("dxc 1", "void main() {}", a, new("B", "3")),
        }, Has.None.EqualTo(key));
    }

    /// <summary>A slow device is measured over fewer rows, so that no run
    /// comes near the two seconds after which Windows resets it.</summary>
    [Test]
    public void ASlowDeviceIsMeasuredOverFewerRows()
    {
        const int all = BackendTimings.Tokens, rough = BackendBenchmark.RoughRows;
        Assert.That(BackendBenchmark.RowsFor(0.001), Is.EqualTo(all));
        Assert.That(BackendBenchmark.RowsFor(0.05), Is.EqualTo(all / 4));
        Assert.That(BackendBenchmark.RowsFor(10), Is.EqualTo(rough), "already as few as it goes");
    }

    private static HostTensor Matrix(int rows, int columns, Func<int, float> value) =>
        HostTensor.FromFloats(Enumerable.Range(0, rows * columns).Select(value).ToArray(), rows, columns);
}
