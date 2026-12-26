using System.Diagnostics;
using System.Net.Sockets;
using System.Text.Json;
using DirectDiffusion.Dml;
using DirectDiffusion.Images;
using DirectDiffusion.Models;
using DirectDiffusion.Pipeline;
using DirectDiffusion.Sampling;
using DirectDiffusion.Text;
using DirectDiffusion.Weights;

namespace DirectDiffusion.Cli;

/// <summary>One model kept loaded behind an HTTP server in the shape of the
/// AUTOMATIC1111 web UI's API, so that the seconds to minutes a model takes
/// to load are spent once rather than on every image. The model and its
/// files are fixed when it starts; the options generate takes for sampling
/// are the defaults of what the requests leave out.</summary>
internal static class ServeCommand
{
    public const int DefaultPort = 7860;

    public static readonly string[] ValueOptions = new[]
    {
        "--checkpoint", "--size", "--width", "--height", "--negative", "--steps", "--guidance",
        "--sampler", "--schedule", "--clip-skip", "--denoiser-vram", "--weights", "--compute",
        "--backend", "--lora", "--lora-dir", "--port", "--out-dir",
    }.Concat(SnippetOptions.ValueOptions)
     .Concat(CommandLine.ComponentOptions()).ToArray();

    public static readonly string[] FlagOptions = { "--whole-vae" };

    public static int Run(DmlDevice device, CommandLine line)
    {
        if (line.Argument is not null)
        {
            CommandLine.Fail($"serve takes no prompt ({line.Argument}): the prompts come with the requests");
        }
        int port = line.Int("--port", DefaultPort);
        if (port is < 1 or > 65535)
        {
            CommandLine.Fail($"--port {port}: from 1 to 65535");
        }
        IModelFamily family = line.Family();
        GenerationOptions defaults = GenerateCommand.Defaults(line, family) with { Prompt = "" };
        GenerationPipeline pipeline = ModelFamilies.PipelineFor(family);
        // The defaults are a run like any other: a size the family cannot
        // do, or a file that is gone, is said now rather than on the first
        // request.
        CommandLine.Prepare(pipeline, defaults);
        CommandLine.Backend(pipeline, device, defaults);
        string outDir = Path.GetFullPath(line.Value("--out-dir") ?? "outputs");

        using var server = new Server(device, family, pipeline, defaults,
            GenerateCommand.LoraFolders(line, defaults.CheckpointPath), SnippetOptions.Resolver(line), outDir);
        HttpServer http;
        try
        {
            http = new HttpServer(port, server.HandleAsync);
        }
        catch (SocketException exception)
        {
            return CommandLine.Fail<int>($"--port {port}: {exception.Message}");
        }
        using (http)
        {
            Console.CancelKeyPress += (_, press) =>
            {
                press.Cancel = true;
                server.Stop();
            };
            Console.WriteLine($"Serving {Path.GetFileName(defaults.CheckpointPath)} ({family.Name}) at " +
                              $"http://127.0.0.1:{port}/sdapi/v1/ — Ctrl+C stops");
            server.WaitUntilStopped();
        }
        Console.WriteLine("Stopped");
        return server.Failed ? 1 : 0;
    }

    /// <summary>The model, the device and what a request is turned into. One
    /// generation at a time: a request that comes while another runs waits
    /// for it, as it would in the web UI.</summary>
    private sealed class Server(DmlDevice device, IModelFamily family, GenerationPipeline pipeline,
        GenerationOptions defaults, IReadOnlyList<string> loraFolders,
        Func<string, string?> snippets, string outDir) : IDisposable
    {
        private readonly SemaphoreSlim _gate = new(1, 1);
        private readonly ManualResetEventSlim _stopped = new();
        // Kept between requests: that is what serving is for.
        private readonly DenoiserCache _cache = new() { Enabled = true };
        private readonly PromptCache _prompts = new();
        private readonly object _lock = new();
        private CancellationTokenSource? _running;
        private Snapshot? _snapshot;
        private string _job = "";
        private int _saved;

        public bool Failed { get; private set; }

        private string Title => Path.GetFileName(defaults.CheckpointPath);

        private string ModelName => Path.GetFileNameWithoutExtension(defaults.CheckpointPath);

        public void Stop()
        {
            lock (_lock)
            {
                _running?.Cancel();
            }
            _stopped.Set();
        }

        public void WaitUntilStopped()
        {
            _stopped.Wait();
            // A run still going finishes its step and lets the device go
            // before the process takes it away.
            _gate.Wait();
        }

        public void Dispose() => _cache.Dispose();

        public async Task<HttpResponse> HandleAsync(HttpRequest request)
        {
            switch (request.Path.TrimEnd('/'))
            {
                case "/sdapi/v1/txt2img":
                    Expect(request, "POST");
                    return await GenerateAsync(request.Body, img2img: false);
                case "/sdapi/v1/img2img":
                    Expect(request, "POST");
                    return await GenerateAsync(request.Body, img2img: true);
                case "/sdapi/v1/progress":
                    Expect(request, "GET");
                    return HttpResponse.Json(200, Progress);
                case "/sdapi/v1/interrupt":
                    Expect(request, "POST");
                    lock (_lock)
                    {
                        _running?.Cancel();
                    }
                    return HttpResponse.Json(200, json => json.WriteNullValue());
                case "/sdapi/v1/sd-models":
                    Expect(request, "GET");
                    return HttpResponse.Json(200, Models);
                case "/sdapi/v1/options":
                    Expect(request, "GET", "POST");
                    if (request.Method == "POST")
                    {
                        CheckOptions(request.Body);
                    }
                    return HttpResponse.Json(200, Options);
                case "/sdapi/v1/samplers":
                    Expect(request, "GET");
                    return HttpResponse.Json(200, Samplers);
                case "/sdapi/v1/schedulers":
                    Expect(request, "GET");
                    return HttpResponse.Json(200, Schedulers);
                case "/sdapi/v1/loras":
                    Expect(request, "GET");
                    return HttpResponse.Json(200, Loras);
                case "/sdapi/v1/refresh-loras":
                    // The folders are read on every request already.
                    Expect(request, "POST");
                    return HttpResponse.Json(200, json => json.WriteNullValue());
                default:
                    throw new HttpException(404, $"no such endpoint: {request.Path}");
            }
        }

        private static void Expect(HttpRequest request, params string[] methods)
        {
            if (!methods.Contains(request.Method))
            {
                throw new HttpException(405, $"{request.Path} takes {string.Join(" or ", methods)}");
            }
        }

        // --- Generating -----------------------------------------------------

        private async Task<HttpResponse> GenerateAsync(byte[] body, bool img2img)
        {
            A1111Request asked = A1111Request.Parse(body, img2img);
            (GenerationOptions run, int[] seeds) = Plan(asked);

            await _gate.WaitAsync();
            try
            {
                if (_stopped.IsSet)
                {
                    throw new HttpException(503, "the server is stopping");
                }
                return await Task.Run(() => Generate(asked, run, seeds, body, img2img));
            }
            finally
            {
                _gate.Release();
            }
        }

        /// <summary>The request as the run the pipeline will get, checked the
        /// way generate checks its command line, before anything waits for
        /// the device.</summary>
        private (GenerationOptions Run, int[] Seeds) Plan(A1111Request asked)
        {
            if (asked.Checkpoint is string checkpoint && !Names(checkpoint))
            {
                throw new HttpException(422, $"override_settings.sd_model_checkpoint: this server runs " +
                                             $"{Title}; start another with --checkpoint for {checkpoint}");
            }
            GenerationOptions options = defaults with
            {
                Prompt = asked.Prompt,
                Negative = asked.Negative ?? defaults.Negative,
                Seed = asked.Seed < 0 ? RandomSeed() : (int)asked.Seed,
                Width = asked.Width ?? defaults.Width,
                Height = asked.Height ?? defaults.Height,
                Steps = asked.Steps ?? defaults.Steps,
                Guidance = asked.Guidance ?? defaults.Guidance,
                Sampler = asked.Sampler ?? defaults.Sampler,
                Schedule = asked.AutomaticSchedule ? family.DefaultSchedule : asked.Schedule ?? defaults.Schedule,
                ClipSkip = asked.ClipSkip ?? defaults.ClipSkip,
            };
            if (asked.SubseedStrength > 0)
            {
                options = options with
                {
                    VariationSeed = asked.Subseed < 0 ? RandomSeed() : (int)asked.Subseed,
                    VariationStrength = asked.SubseedStrength,
                };
            }
            if (asked.InitImage is string picture)
            {
                options = options with
                {
                    ReferenceImage = Reference(picture, asked.ResizeMode, options.Width, options.Height),
                    Strength = asked.DenoisingStrength,
                };
            }

            RunPlan? plan = RunPlanner.Plan(options.Prompt, options.Negative, Array.Empty<string>(),
                snippets, options.Loras, loraFolders, options.Seed, asked.Count, continueSeeds: false,
                out PlanProblem? problem);
            if (plan is null)
            {
                throw new HttpException(422, GenerateCommand.Describe(problem!, loraFolders));
            }
            StepRun step = plan.Steps[0];
            foreach (LoraSpec lora in step.PromptLoras)
            {
                if (CommandLine.NotLora(lora.Path) is string wrong)
                {
                    throw new HttpException(422, $"from the prompt, {wrong}");
                }
            }
            GenerationOptions run = options with
            {
                Prompt = step.Prompt, Negative = plan.Negative, Loras = step.Loras,
            };
            try
            {
                CommandLine.Prepare(pipeline, run);
            }
            catch (UsageException exception)
            {
                throw new HttpException(422, exception.Message);
            }
            return (run, step.Seeds);
        }

        private static int RandomSeed() => Random.Shared.Next(GenerateCommand.RandomSeedLimit);

        private static ImageResult Reference(string base64, int resizeMode, int width, int height)
        {
            ImageResult picture;
            try
            {
                picture = ImageFile.Decode(new MemoryStream(Convert.FromBase64String(base64)));
            }
            catch (Exception exception) when (exception is FormatException or SharpGen.Runtime.SharpGenException)
            {
                throw new HttpException(422, $"init_images: not a picture this machine can read ({exception.Message})");
            }
            return new ImageResult(width, height, resizeMode == 0
                ? ImageFile.Stretch(picture, width, height)
                : Pixels.Resample(picture.Rgb24, picture.Width, picture.Height, width, height));
        }

        private HttpResponse Generate(A1111Request asked, GenerationOptions run, int[] seeds, byte[] body,
            bool img2img)
        {
            var cancellation = new CancellationTokenSource();
            lock (_lock)
            {
                (_running, _snapshot, _job) = (cancellation, null, img2img ? "img2img" : "txt2img");
            }
            var clock = Stopwatch.StartNew();
            Console.WriteLine($"{_job} {run.Width}x{run.Height}, {run.Steps} steps, " +
                              $"{seeds.Length} image{(seeds.Length == 1 ? "" : "s")}, seed {seeds[0]}");
            var trace = new GenerateCommand.Trace("");
            var made = new SortedDictionary<int, ImageResult>();
            bool interrupted = false;
            try
            {
                pipeline.Generate(device, run, seeds,
                    new SynchronousProgress<Snapshot>(snapshot =>
                    {
                        trace.Report(snapshot);
                        lock (_lock)
                        {
                            _snapshot = snapshot;
                        }
                    }),
                    cancellation.Token, onImage: (index, image) => made[index] = image,
                    cache: _cache, prompts: _prompts);
            }
            catch (OperationCanceledException)
            {
                interrupted = true;
            }
            catch (DeviceRemovedException exception)
            {
                // Nothing more can run on this device: the server goes down
                // with the answer, rather than refusing every request after.
                Failed = true;
                _stopped.Set();
                throw new HttpException(500, $"the device was lost, and the server stops: {exception.Message}");
            }
            catch (OutOfVideoMemoryException exception)
            {
                throw new HttpException(500, exception.Message);
            }
            finally
            {
                lock (_lock)
                {
                    (_running, _snapshot, _job) = (null, null, "");
                }
                cancellation.Dispose();
            }
            Console.WriteLine($"{(interrupted ? "interrupted" : "done")} in {clock.Elapsed.TotalSeconds:0.0} s");

            var images = new List<string>();
            var paths = new List<string>();
            var infotexts = new List<string>();
            foreach ((int index, ImageResult image) in made)
            {
                string parameters = A1111Parameters.Format(run, seeds[index], family);
                byte[] png = image.ToPng(parameters);
                infotexts.Add(parameters);
                if (asked.SaveImages)
                {
                    string path = Save(png, seeds[index]);
                    paths.Add(path);
                    Console.WriteLine($"Wrote {path}");
                }
                if (asked.SendImages)
                {
                    images.Add(Convert.ToBase64String(png));
                }
            }
            int[] madeSeeds = made.Keys.Select(index => seeds[index]).ToArray();
            return HttpResponse.Json(200, json =>
            {
                json.WriteStartObject();
                json.WriteStartArray("images");
                images.ForEach(json.WriteStringValue);
                json.WriteEndArray();
                json.WritePropertyName("parameters");
                Echo(json, body);
                json.WriteString("info", Info(asked, run, madeSeeds, infotexts, paths, interrupted, img2img));
                json.WriteEndObject();
            });
        }

        private string Save(byte[] png, int seed)
        {
            Directory.CreateDirectory(outDir);
            while (true)
            {
                int number = Interlocked.Increment(ref _saved);
                string path = Path.Combine(outDir, $"{DateTime.Now:yyyyMMdd-HHmmss}-{number:00000}-{seed}.png");
                if (!File.Exists(path))
                {
                    File.WriteAllBytes(path, png);
                    return path;
                }
            }
        }

        /// <summary>The request as it came, the way the web UI hands it back,
        /// less the picture an img2img request carried.</summary>
        private static void Echo(Utf8JsonWriter json, byte[] body)
        {
            using JsonDocument document = JsonDocument.Parse(body.Length == 0 ? "{}"u8.ToArray() : body);
            json.WriteStartObject();
            foreach (JsonProperty field in document.RootElement.EnumerateObject())
            {
                if (field.Name == "init_images")
                {
                    json.WriteNull(field.Name);
                }
                else
                {
                    field.WriteTo(json);
                }
            }
            json.WriteEndObject();
        }

        /// <summary>The web UI's info, a JSON object written as a string, with
        /// the paths of the saved images added.</summary>
        private string Info(A1111Request asked, GenerationOptions run, int[] seeds, List<string> infotexts,
            List<string> paths, bool interrupted, bool img2img)
        {
            using var stream = new MemoryStream();
            using (var json = new Utf8JsonWriter(stream, new JsonWriterOptions
                {
                    Encoder = System.Text.Encodings.Web.JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
                }))
            {
                json.WriteStartObject();
                json.WriteString("prompt", asked.Prompt);
                WriteRepeated(json, "all_prompts", run.Prompt, seeds.Length);
                json.WriteString("negative_prompt", run.Negative);
                WriteRepeated(json, "all_negative_prompts", run.Negative, seeds.Length);
                json.WriteNumber("seed", seeds.FirstOrDefault(run.Seed));
                WriteNumbers(json, "all_seeds", seeds);
                json.WriteNumber("subseed", run.VariationSeed);
                WriteNumbers(json, "all_subseeds", seeds.Select(_ => run.VariationSeed));
                json.WriteNumber("subseed_strength", run.VariationStrength);
                json.WriteNumber("width", run.Width);
                json.WriteNumber("height", run.Height);
                json.WriteString("sampler_name", A1111Request.Samplers.First(s => s.Kind == run.Sampler).Name);
                json.WriteNumber("cfg_scale", run.ResolvedGuidance);
                json.WriteNumber("steps", run.Steps);
                json.WriteNumber("batch_size", asked.BatchSize);
                json.WriteNumber("n_iter", asked.Iterations);
                json.WriteNumber("clip_skip", run.ClipSkip);
                if (img2img)
                {
                    json.WriteNumber("denoising_strength", run.Strength);
                }
                json.WriteString("sd_model_name", ModelName);
                json.WriteNull("sd_model_hash");
                json.WriteBoolean("interrupted", interrupted);
                WriteStrings(json, "infotexts", infotexts);
                WriteStrings(json, "paths", paths);
                json.WriteString("version", "DirectDiffusion");
                json.WriteEndObject();
            }
            return System.Text.Encoding.UTF8.GetString(stream.ToArray());
        }

        private static void WriteRepeated(Utf8JsonWriter json, string name, string value, int count) =>
            WriteStrings(json, name, Enumerable.Repeat(value, count));

        private static void WriteStrings(Utf8JsonWriter json, string name, IEnumerable<string> values)
        {
            json.WriteStartArray(name);
            foreach (string value in values)
            {
                json.WriteStringValue(value);
            }
            json.WriteEndArray();
        }

        private static void WriteNumbers(Utf8JsonWriter json, string name, IEnumerable<int> values)
        {
            json.WriteStartArray(name);
            foreach (int value in values)
            {
                json.WriteNumberValue(value);
            }
            json.WriteEndArray();
        }

        // --- What the server is ---------------------------------------------

        /// <summary>Whether a checkpoint name from a request is the one being
        /// served: its file name, with or without the extension or the web
        /// UI's " [hash]" on the end, or its path.</summary>
        private bool Names(string name)
        {
            int bracket = name.LastIndexOf(" [", StringComparison.Ordinal);
            string bare = bracket > 0 && name.EndsWith(']') ? name[..bracket] : name;
            return bare.Equals(Title, StringComparison.OrdinalIgnoreCase)
                || bare.Equals(ModelName, StringComparison.OrdinalIgnoreCase)
                || bare.Equals(defaults.CheckpointPath, StringComparison.OrdinalIgnoreCase);
        }

        private void Progress(Utf8JsonWriter json)
        {
            Snapshot? snapshot;
            string job;
            lock (_lock)
            {
                (snapshot, job) = (_snapshot, _job);
            }
            double done = snapshot is { TotalSteps: > 0 }
                ? (snapshot.Image + (double)snapshot.Step / snapshot.TotalSteps) / Math.Max(1, snapshot.TotalImages)
                : 0;
            json.WriteStartObject();
            json.WriteNumber("progress", done);
            json.WriteNumber("eta_relative", done > 0
                ? snapshot!.Elapsed.TotalSeconds * (1 - done) / done
                : 0);
            json.WriteStartObject("state");
            json.WriteBoolean("skipped", false);
            json.WriteBoolean("interrupted", false);
            json.WriteBoolean("stopping_generation", false);
            json.WriteString("job", job);
            json.WriteNumber("job_count", job.Length > 0 ? 1 : 0);
            json.WriteString("job_timestamp", "0");
            json.WriteNumber("job_no", snapshot?.Image ?? 0);
            json.WriteNumber("sampling_step", snapshot?.Step ?? 0);
            json.WriteNumber("sampling_steps", snapshot?.TotalSteps ?? 0);
            json.WriteEndObject();
            json.WriteNull("current_image");
            if (snapshot is null)
            {
                json.WriteNull("textinfo");
            }
            else
            {
                json.WriteString("textinfo", snapshot.Stage.Label());
            }
            json.WriteNull("current_task");
            json.WriteEndObject();
        }

        private void Models(Utf8JsonWriter json)
        {
            json.WriteStartArray();
            json.WriteStartObject();
            json.WriteString("title", Title);
            json.WriteString("model_name", ModelName);
            json.WriteNull("hash");
            json.WriteNull("sha256");
            json.WriteString("filename", Path.GetFullPath(defaults.CheckpointPath));
            json.WriteNull("config");
            json.WriteEndObject();
            json.WriteEndArray();
        }

        private void Options(Utf8JsonWriter json)
        {
            json.WriteStartObject();
            json.WriteString("sd_model_checkpoint", Title);
            json.WriteNumber("CLIP_stop_at_last_layers", defaults.ClipSkip);
            json.WriteString("sd_vae", "Automatic");
            json.WriteString("samples_format", "png");
            json.WriteString("outdir_samples", outDir);
            json.WriteEndObject();
        }

        /// <summary>Setting an option is how a web UI client picks the model.
        /// The model is fixed while serving, so a setting is taken only when
        /// it is already so.</summary>
        private void CheckOptions(byte[] body)
        {
            using JsonDocument document = JsonDocument.Parse(body.Length == 0 ? "{}"u8.ToArray() : body);
            if (document.RootElement.ValueKind != JsonValueKind.Object)
            {
                throw new HttpException(422, "the body must be a JSON object");
            }
            foreach (JsonProperty setting in document.RootElement.EnumerateObject())
            {
                bool same = setting.Name switch
                {
                    "sd_model_checkpoint" => setting.Value.ValueKind == JsonValueKind.String
                                             && Names(setting.Value.GetString()!),
                    "CLIP_stop_at_last_layers" => setting.Value.ValueKind == JsonValueKind.Number
                                                  && setting.Value.TryGetInt32(out int skip)
                                                  && skip == defaults.ClipSkip,
                    "sd_vae" => setting.Value.ValueKind == JsonValueKind.String
                                && setting.Value.GetString() == "Automatic",
                    "samples_format" => setting.Value.ValueKind == JsonValueKind.String
                                        && setting.Value.GetString() == "png",
                    _ => throw new HttpException(422, $"{setting.Name}: not a setting this server has"),
                };
                if (!same)
                {
                    throw new HttpException(422, $"{setting.Name}: fixed while serving; this server runs " +
                                                 $"{Title} with clip skip {defaults.ClipSkip}, so start " +
                                                 "another for a different one, or give clip skip per request " +
                                                 "in override_settings");
                }
            }
        }

        private static void Samplers(Utf8JsonWriter json)
        {
            json.WriteStartArray();
            foreach ((string name, _, string[] aliases) in A1111Request.Samplers)
            {
                json.WriteStartObject();
                json.WriteString("name", name);
                WriteStrings(json, "aliases", aliases);
                json.WriteStartObject("options");
                json.WriteEndObject();
                json.WriteEndObject();
            }
            json.WriteEndArray();
        }

        /// <summary>"Automatic", the family's own, and those of the rest the
        /// family takes.</summary>
        private void Schedulers(Utf8JsonWriter json)
        {
            json.WriteStartArray();
            Scheduler(json, "automatic", "Automatic");
            foreach ((string name, string label, ScheduleKind kind) in A1111Request.Schedules)
            {
                if (family.SupportsSchedule(kind))
                {
                    Scheduler(json, name, label);
                }
            }
            json.WriteEndArray();
        }

        private static void Scheduler(Utf8JsonWriter json, string name, string label)
        {
            json.WriteStartObject();
            json.WriteString("name", name);
            json.WriteString("label", label);
            json.WriteNull("aliases");
            json.WriteNumber("default_rho", -1);
            json.WriteBoolean("need_inner_model", false);
            json.WriteEndObject();
        }

        /// <summary>Every LoRA a '&lt;lora:name&gt;' tag can name, under the
        /// name the tag takes.</summary>
        private void Loras(Utf8JsonWriter json)
        {
            json.WriteStartArray();
            var seen = new HashSet<string>(StringComparer.OrdinalIgnoreCase);
            foreach (string folder in loraFolders.Where(Directory.Exists))
            {
                foreach (string path in Directory.EnumerateFiles(folder, "*" + LoraLibrary.Extension,
                             SearchOption.AllDirectories).Order(StringComparer.OrdinalIgnoreCase))
                {
                    string name = Path.ChangeExtension(Path.GetRelativePath(folder, path), null)
                        .Replace(Path.DirectorySeparatorChar, '/');
                    if (!seen.Add(name)
                        || !string.Equals(LoraLibrary.Find(name, loraFolders), path, StringComparison.OrdinalIgnoreCase))
                    {
                        continue;
                    }
                    json.WriteStartObject();
                    json.WriteString("name", name);
                    json.WriteString("alias", name);
                    json.WriteString("path", Path.GetFullPath(path));
                    json.WriteStartObject("metadata");
                    json.WriteEndObject();
                    json.WriteEndObject();
                }
            }
            json.WriteEndArray();
        }
    }
}
