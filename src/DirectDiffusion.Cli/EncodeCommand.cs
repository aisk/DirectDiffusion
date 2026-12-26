using System.Diagnostics;
using DirectDiffusion.Models;
using DirectDiffusion.Pipeline;

namespace DirectDiffusion.Cli;

/// <summary>The family's text encoder over one prompt, through the same
/// interface the pipeline runs it by, reported as statistics for eyeballing
/// against the reference: the tokens, the hidden states on the way
/// (--dump-hidden) and the encoder's output (--dump), raw, so two builds can
/// be compared bit for bit rather than to four decimals.</summary>
internal static class EncodeCommand
{
    public static readonly string[] ValueOptions = new[]
    {
        "--checkpoint", "--dump", "--dump-hidden", "--clip-skip",
    }.Concat(CommandLine.ComponentOptions()).ToArray();

    // The text side runs on the CPU, so there is no device to open.
    public static int Run(CommandLine line)
    {
        const CheckpointInspector.CheckpointParts parts =
            CheckpointInspector.CheckpointParts.TextEncoder | CheckpointInspector.CheckpointParts.TextEncoder2;
        IModelFamily family = line.Family(parts);
        var options = new GenerationOptions
        {
            Prompt = line.Argument ?? "an astronaut riding a horse on mars",
            CheckpointPath = line.Checkpoint(parts),
            Components = line.Components(family, PipelineParts.Conditioner),
            ClipSkip = line.ClipSkip(family),
        };
        PromptRequest request = family.Conditioner.Requests(options, branches: 1)[0];
        var report = new Report(line.Value("--dump-hidden"));
        float[][] encoded;
        using (IPromptEncoder encoder = family.Conditioner.Open(options))
        {
            try
            {
                encoded = encoder.Encode(request, report);
            }
            catch (InvalidDataException exception)
            {
                // A checkpoint whose weights cannot give an answer at this clip
                // skip: the sentence is the whole story, no stack wanted.
                return CommandLine.Fail<int>(exception.Message);
            }
        }
        if (!report.HiddenWritten)
        {
            return CommandLine.Fail<int>(
                $"--dump-hidden: {family.Name}'s text encoder has no hidden states to write; --dump has its output");
        }
        if (line.Value("--dump") is string dump)
        {
            Dumps.Write(dump, encoded.SelectMany(values => values).ToArray());
        }
        return 0;
    }

    private sealed class Report(string? dumpHidden) : IEncoderTrace
    {
        private long _start = Stopwatch.GetTimestamp();

        /// <summary>Whether the hidden states are where they were asked
        /// for; nothing asked for is nothing missing.</summary>
        public bool HiddenWritten { get; private set; } = dumpHidden is null;

        public void Tokens(string name, int[] ids) =>
            Console.WriteLine($"{name} ids [{ids.Length}]: {string.Join(" ", ids)}");

        public void Hidden(string name, float[] values, int width)
        {
            Print(name, values, width);
            if (dumpHidden is not null)
            {
                Dumps.Write(dumpHidden, values);
                HiddenWritten = true;
            }
        }

        public void Output(string name, float[] values, int width) => Print(name, values, width);

        private void Print(string name, float[] values, int width)
        {
            double seconds = Stopwatch.GetElapsedTime(_start).TotalSeconds;
            Console.WriteLine($"{name} [{values.Length / width}, {width}] in {seconds:0.0} s: " +
                              $"mean {values.Average():+0.00000;-0.00000} " +
                              $"std {Statistics.Std(values):0.00000} first {values[0]:0.0000}");
            _start = Stopwatch.GetTimestamp();
        }
    }
}
