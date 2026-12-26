using System.Globalization;
using System.Text;
using System.Text.Json;
using DirectDiffusion.Dml;
using DirectDiffusion.Images;
using DirectDiffusion.Models;
using DirectDiffusion.Pipeline;
using DirectDiffusion.Sampling;
using DirectDiffusion.Text;
using DirectDiffusion.Weights;

namespace DirectDiffusion.Cli;

/// <summary>The whole pipeline: a prompt in, one PNG per seed out.</summary>
internal static class GenerateCommand
{
    public static readonly string[] ValueOptions = new[]
    {
        "--checkpoint", "--size", "--width", "--height", "--negative",
        "--steps", "--seed", "--count", "--guidance", "--sampler", "--schedule", "--out",
        "--denoiser-vram", "--weights", "--compute", "--backend", "--image", "--strength", "--lora",
        "--lora-dir", "--clip-skip", "--step", "--step-seeds",
        "--variation-seed", "--variation-strength",
    }.Concat(SnippetOptions.ValueOptions)
     .Concat(CommandLine.ComponentOptions()).ToArray();

    public static readonly string[] FlagOptions = { "--whole-vae", "--json" };

    /// <summary>What --seed random picks from: room above it for the seeds
    /// a count and a sequence count on from it.</summary>
    internal const int RandomSeedLimit = 1 << 30;

    public static int Run(DmlDevice device, CommandLine line)
    {
        (IModelFamily family, int count,
            IReadOnlyList<(StepRun Step, GenerationOptions Options)> runs) = Read(line);
        string output = line.Value("--out") ?? "generated.png";
        var written = new List<WrittenImage>();

        WarnAboutSize(family, runs[0].Options);
        if (line.Value("--seed") == "random")
        {
            Console.WriteLine($"Seed {runs[0].Options.Seed}");
        }

        // Across steps the denoiser is the same model, so it stays where it
        // is between them — the seconds it takes to build are the whole cost
        // of a step otherwise. Kept only for the run.
        using DenoiserCache? cache = runs.Count > 1 ? new DenoiserCache { Enabled = true } : null;
        // And the negative prompt is the same text, encoded once.
        PromptCache? prompts = runs.Count > 1 ? new PromptCache() : null;
        GenerationPipeline pipeline = ModelFamilies.PipelineFor(family);
        CommandLine.Backend(pipeline, device, runs[0].Options);
        foreach ((StepRun step, GenerationOptions run) in runs)
        {
            string label = step.InSequence ? $"step {step.Index + 1}/{step.Count} " : "";
            var trace = new Trace(label);
            ImageResult[] images = pipeline.Generate(device, run, step.Seeds,
                new SynchronousProgress<Snapshot>(trace.Report), cache: cache,
                prompts: prompts);

            for (int i = 0; i < images.Length; i++)
            {
                string name = !step.InSequence && count == 1
                    ? output
                    : Numbered(output, step.FilePrefix, step.Seeds[i]);
                string parameters = A1111Parameters.Format(run, step.Seeds[i], family);
                images[i].SavePng(name, parameters);
                Console.WriteLine($"Wrote {name}");
                written.Add(new WrittenImage(Path.GetFullPath(name), step.Seeds[i],
                    step.InSequence ? step.Index : null, parameters));
            }
        }
        if (line.Flag("--json"))
        {
            WriteJson(written);
        }
        return 0;
    }

    /// <summary>One image as --json reports it.</summary>
    private sealed record WrittenImage(string Path, int Seed, int? Step, string Parameters);

    /// <summary>The images written, as one JSON object on the standard output
    /// itself: everything else the command prints went to the error stream
    /// (Program sends it there under --json), so this is all a program reading
    /// the output has to parse.</summary>
    private static void WriteJson(IReadOnlyList<WrittenImage> written)
    {
        using var stdout = new StreamWriter(Console.OpenStandardOutput(), new UTF8Encoding(false));
        stdout.WriteLine(JsonSerializer.Serialize(new
        {
            images = written.Select(image => new
            {
                path = image.Path, seed = image.Seed, step = image.Step, parameters = image.Parameters,
            }),
        }));
    }

    /// <summary>The command line as the runs it asks for, one per step, each
    /// put to the pipeline's own check here — before a weight is loaded, and
    /// every step before the first one runs, so a sequence does not find its
    /// fifth step refused an hour in. Opens no device.</summary>
    internal static (IModelFamily Family, int Count,
        IReadOnlyList<(StepRun Step, GenerationOptions Options)> Runs) Read(CommandLine line)
    {
        IModelFamily family = line.Family();
        GenerationOptions options = Defaults(line, family) with
        {
            Prompt = line.Argument ?? "an astronaut riding a horse on mars, highly detailed",
            Seed = line.Value("--seed") == "random"
                ? Random.Shared.Next(RandomSeedLimit)
                : line.Seed(),
        };
        options = Reference(line, options);
        options = Variation(line, options);

        int count = line.Int("--count", 1);
        if (count < 1)
        {
            CommandLine.Fail($"--count {count}: at least 1");
        }
        (string[] steps, bool continueSeeds) = Steps(line);
        RunPlan plan = Plan(line, options, steps, count, continueSeeds);

        GenerationPipeline pipeline = ModelFamilies.PipelineFor(family);
        var runs = new List<(StepRun, GenerationOptions)>();
        foreach (StepRun step in plan.Steps)
        {
            GenerationOptions run = options with
            {
                Prompt = step.Prompt, Negative = plan.Negative, Loras = step.Loras,
            };
            CommandLine.Prepare(pipeline, run);
            runs.Add((step, run));
        }
        return (family, count, runs);
    }

    /// <summary>What every run of the command line shares, whatever its
    /// prompt and seed: the model and its files, the sampling settings, the
    /// memory and precision options and the LoRAs given with --lora. Serve
    /// takes the same options as the defaults of the requests it answers.</summary>
    internal static GenerationOptions Defaults(CommandLine line, IModelFamily family)
    {
        (int width, int height) = line.Size(1024);
        var options = new GenerationOptions
        {
            Negative = line.Value("--negative") ?? "",
            Width = width,
            Height = height,
            Steps = line.Int("--steps", 20),
            Guidance = line.Value("--guidance") is null ? null : line.Float("--guidance", 0),
            Sampler = line.Value("--sampler") switch
            {
                "euler" or null => SamplerKind.Euler,
                "euler-a" => SamplerKind.EulerAncestral,
                "dpmpp-2m" => SamplerKind.DpmPlusPlus2M,
                "dpmpp-2m-sde" => SamplerKind.DpmPlusPlus2MSde,
                string other => CommandLine.Fail<SamplerKind>(
                    $"--sampler {other}: one of euler, euler-a, dpmpp-2m, dpmpp-2m-sde"),
            },
            Schedule = line.Value("--schedule") switch
            {
                null => null,
                "leading" => ScheduleKind.Leading,
                "linspace" => ScheduleKind.Linspace,
                "karras" => ScheduleKind.Karras,
                "exponential" => ScheduleKind.Exponential,
                "ays" => ScheduleKind.AlignYourSteps,
                string other => CommandLine.Fail<ScheduleKind>(
                    $"--schedule {other}: one of leading, linspace, karras, exponential, ays"),
            },
            CheckpointPath = line.Checkpoint(),
            Components = line.Components(family),
            ClipSkip = line.ClipSkip(family),
            TileVae = !line.Flag("--whole-vae"),
        };
        // What was left out is the family's to say; filled in here so that
        // what is printed and answered is what runs.
        return line.Loras(line.DenoiserMemory(options)).For(family);
    }

    /// <summary>The run as the pipeline will get it: snippets expanded —
    /// from --set and --snippet-dir — the sequence's text in place, and the
    /// '&lt;lora:name&gt;' tags the prompts carry resolved to files under
    /// --lora-dir (any number of them), or, given none, under the
    /// checkpoint's own folder and a loras/Lora folder beside it. A name
    /// nothing has is an error rather than a warning: the image would come
    /// out without the LoRA and nothing else would say so. A tag naming a
    /// file also given with --lora sets that one's weight.</summary>
    private static RunPlan Plan(CommandLine line, GenerationOptions options, string[] steps,
        int count, bool continueSeeds)
    {
        IReadOnlyList<string> folders = LoraFolders(line, options.CheckpointPath);
        RunPlan? plan = RunPlanner.Plan(options.Prompt, options.Negative, steps,
            SnippetOptions.Resolver(line), options.Loras, folders, options.Seed, count,
            continueSeeds, out PlanProblem? problem);
        if (plan is null)
        {
            return CommandLine.Fail<RunPlan>(Describe(problem!, folders));
        }
        foreach (StepRun step in plan.Steps)
        {
            if (step.InSequence)
            {
                Console.WriteLine($"step {step.Index + 1}/{step.Count}: {step.Prompt}");
            }
            foreach (LoraSpec lora in step.PromptLoras)
            {
                if (CommandLine.NotLora(lora.Path) is string wrong)
                {
                    return CommandLine.Fail<RunPlan>($"from the prompt, {wrong}");
                }
                Console.WriteLine($"LoRA {lora.Path}: weight {lora.Weight:0.##} (from the prompt)");
            }
        }
        return plan;
    }

    /// <summary>The folders '&lt;lora:name&gt;' tags are looked for in:
    /// those given with --lora-dir, or, given none, the checkpoint's own
    /// folder and a loras/Lora folder beside it.</summary>
    internal static IReadOnlyList<string> LoraFolders(CommandLine line, string checkpointPath)
    {
        IReadOnlyList<string> folders = line.Values("--lora-dir");
        foreach (string folder in folders)
        {
            if (!Directory.Exists(folder))
            {
                CommandLine.Fail($"--lora-dir {folder}: no such folder");
            }
        }
        return folders.Count > 0 ? folders : LoraLibrary.DefaultFolders(checkpointPath);
    }

    /// <summary>Why a prompt could not be planned, as one sentence.</summary>
    internal static string Describe(PlanProblem problem, IReadOnlyList<string> folders) => problem.Kind switch
    {
        PlanProblemKind.StepWithoutSteps =>
            $"the {problem.Where} has {PromptTemplate.Format(problem.Name)} but no --step was given",
        PlanProblemKind.MissingSnippet =>
            $"the {problem.Where} refers to {PromptTemplate.Format(problem.Name)}, which nothing " +
            $"defines; give it with --set {problem.Name}=text or a folder with --snippet-dir",
        PlanProblemKind.CyclicSnippet =>
            $"{PromptTemplate.Format(problem.Name)} refers to itself, through however many others",
        PlanProblemKind.MissingLora =>
            $"<lora:{problem.Name}>: no {problem.Name}{LoraLibrary.Extension} under " +
            $"{string.Join(", ", folders)}; give its folder with --lora-dir",
        _ => $"<lora:{problem.Name}>: the weight is not a number",
    };

    /// <summary>--step text, any number of times: the sequence, one run of
    /// the prompt per step with the step's text where '{step}' is, or on
    /// the end when the prompt has no place for it. A blank step is
    /// refused: it would run the prompt as it stands, which is not a step
    /// of anything. --step-seeds says whether every step samples with the
    /// same seeds (the default) or counts on from the step before.</summary>
    private static (string[] Steps, bool ContinueSeeds) Steps(CommandLine line)
    {
        IReadOnlyList<string> steps = line.Values("--step");
        foreach (string step in steps)
        {
            if (string.IsNullOrWhiteSpace(step))
            {
                CommandLine.Fail("--step: a step needs some text");
            }
        }
        bool continueSeeds = line.Value("--step-seeds") switch
        {
            "same" or null => false,
            "continue" => true,
            string other => CommandLine.Fail<bool>($"--step-seeds {other}: same or continue"),
        };
        if (steps.Count == 0 && line.Value("--step-seeds") is not null)
        {
            CommandLine.Fail("--step-seeds needs --step");
        }
        return (steps.ToArray(), continueSeeds);
    }

    /// <summary>--image: a picture to start from instead of noise, scaled and
    /// centre-cropped to the size being generated; --strength says how much of
    /// it to redo, through the library's resampler.</summary>
    private static GenerationOptions Reference(CommandLine line, GenerationOptions options)
    {
        string? path = line.Value("--image");
        float strength = line.Float("--strength", options.Strength);
        if (path is null)
        {
            return line.Value("--strength") is null
                ? options
                : CommandLine.Fail<GenerationOptions>("--strength needs --image");
        }
        if (!File.Exists(path))
        {
            return CommandLine.Fail<GenerationOptions>($"--image {path}: no such file");
        }
        if (!(strength > 0.0f) || strength > 1.0f)
        {
            return CommandLine.Fail<GenerationOptions>(
                $"--strength {strength}: above 0 and at most 1");
        }
        ImageResult image = ImageFile.LoadRgb24(path);
        Console.WriteLine($"Reference {path}: {image.Width}x{image.Height}" +
                          (image.Width == options.Width && image.Height == options.Height
                              ? "" : $", resampled to {options.Width}x{options.Height}") +
                          $", strength {strength:0.##}");
        return options with
        {
            ReferenceImage = new ImageResult(options.Width, options.Height,
                Pixels.Resample(image.Rgb24, image.Width, image.Height,
                    options.Width, options.Height)),
            Strength = strength,
        };
    }

    /// <summary>--variation-strength: how far each image's starting noise
    /// is turned toward --variation-seed's. The two come together: a seed
    /// without a strength changes nothing, and a strength without a seed
    /// would turn toward seed 0, which is the image's own at --seed 0.</summary>
    private static GenerationOptions Variation(CommandLine line, GenerationOptions options)
    {
        bool seed = line.Value("--variation-seed") is not null;
        bool strength = line.Value("--variation-strength") is not null;
        if (seed != strength)
        {
            return CommandLine.Fail<GenerationOptions>(seed
                ? "--variation-seed needs --variation-strength"
                : "--variation-strength needs --variation-seed");
        }
        if (!seed)
        {
            return options;
        }
        float amount = line.Float("--variation-strength", 0);
        if (!(amount >= 0.0f) || amount > 1.0f)
        {
            return CommandLine.Fail<GenerationOptions>(
                $"--variation-strength {amount}: between 0 and 1");
        }
        return options with
        {
            VariationSeed = line.Seed("--variation-seed"),
            VariationStrength = amount,
        };
    }

    /// <summary>Not an error — the size runs. It just spends 3.3 GiB more than
    /// it has to, which on a 16 GiB card can be the difference between running
    /// and hanging the device. Warned before the loading, not after.</summary>
    internal static void WarnAboutSize(IModelFamily family, GenerationOptions options)
    {
        if (!family.SizeWastesMemory(options.Height, options.Width))
        {
            return;
        }
        string instead = family.NearbyEfficientHeight(options.Height, options.Width,
            step: 8, reach: 256, minimum: 1, maximum: int.MaxValue) is int alternative
            ? $" {options.Width}x{alternative} does not."
            : "";
        Console.WriteLine($"warning: at {options.Width}x{options.Height} DirectML keeps a " +
                          $"second copy of the UNet's widest weights, at least 3.3 GiB more " +
                          $"than the size needs.{instead}");
    }

    private static string Numbered(string output, string prefix, int seed) => Path.Combine(
        Path.GetDirectoryName(output) ?? "",
        $"{Path.GetFileNameWithoutExtension(output)}-{prefix}{seed}{Path.GetExtension(output)}");

    /// <summary>The progress line of one run. On a console it is redrawn in
    /// place; into a pipe or a file, where a carriage return leaves every
    /// redraw behind, it is a line per stage instead.</summary>
    internal sealed class Trace(string label)
    {
        private Stage? _stage;

        public void Report(Snapshot snapshot)
        {
            if (Console.IsOutputRedirected)
            {
                if (snapshot.Stage != _stage)
                {
                    _stage = snapshot.Stage;
                    Console.WriteLine($"[{snapshot.Elapsed.TotalSeconds,5:0} s] {label}{snapshot.Stage.Label()}");
                }
                return;
            }
            string position = snapshot.TotalSteps > 0
                ? $" {snapshot.Step}/{snapshot.TotalSteps}" : "";
            string which = snapshot.TotalImages > 1
                ? $" image {snapshot.Image + 1}/{snapshot.TotalImages}" : "";
            Console.Write($"\r[{snapshot.Elapsed.TotalSeconds,5:0} s] " +
                          $"{label}{snapshot.Stage.Label()}{which}{position}    ");
            if (snapshot.TotalSteps == 0)
            {
                Console.WriteLine();
            }
        }
    }
}

/// <summary>IProgress that reports on the calling thread, so console lines come
/// out in order.</summary>
internal sealed class SynchronousProgress<T> : IProgress<T>
{
    private readonly Action<T> _handler;

    public SynchronousProgress(Action<T> handler) => _handler = handler;

    public void Report(T value) => _handler(value);
}
