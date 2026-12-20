using System.Text.Json;
using DirectDiffusion.Sampling;

namespace DirectDiffusion.Cli;

/// <summary>A txt2img or img2img request in the AUTOMATIC1111 web UI's API
/// shape, as far as it means anything here. A field this program has no
/// counterpart for is taken only at the value that asks for nothing — hires
/// fix off, no face restoration, no script — and refused otherwise, as an
/// unknown field is: nothing asked for is dropped on the way.
///
/// A field left out takes the server's default for it (the options serve
/// was started with), not the web UI's: its 512², 50 steps and CFG 7 are
/// wrong for most of the models here.</summary>
internal sealed record A1111Request
{
    public string Prompt { get; init; } = "";
    public string? Negative { get; init; }
    /// <summary>-1 for a random one.</summary>
    public long Seed { get; init; } = -1;
    /// <summary>The variation seed, -1 for a random one; only used with a
    /// strength above 0.</summary>
    public long Subseed { get; init; } = -1;
    public float SubseedStrength { get; init; }
    public SamplerKind? Sampler { get; init; }
    /// <summary>Null for the family's own.</summary>
    public ScheduleKind? Schedule { get; init; }
    /// <summary>"Automatic" given in so many words: the family's own too.</summary>
    public bool AutomaticSchedule { get; init; }
    public int BatchSize { get; init; } = 1;
    public int Iterations { get; init; } = 1;
    public int? Steps { get; init; }
    public float? Guidance { get; init; }
    public int? Width { get; init; }
    public int? Height { get; init; }
    public int? ClipSkip { get; init; }
    /// <summary>override_settings.sd_model_checkpoint, which has to name the
    /// model being served.</summary>
    public string? Checkpoint { get; init; }
    public bool SendImages { get; init; } = true;
    public bool SaveImages { get; init; }

    /// <summary>img2img: the picture as base64, a data URL's prefix allowed.</summary>
    public string? InitImage { get; init; }
    public float DenoisingStrength { get; init; } = 0.75f;
    /// <summary>0 stretches the picture to the size, 1 scales and crops it.</summary>
    public int ResizeMode { get; init; }

    public int Count => BatchSize * Iterations;

    /// <summary>The most images one request may ask for.</summary>
    public const int MaxCount = 16;

    public static A1111Request Parse(byte[] body, bool img2img)
    {
        JsonDocument document;
        try
        {
            document = JsonDocument.Parse(body.Length == 0 ? "{}"u8.ToArray() : body);
        }
        catch (JsonException exception)
        {
            throw new HttpException(400, $"the body is not JSON: {exception.Message}");
        }
        using (document)
        {
            if (document.RootElement.ValueKind != JsonValueKind.Object)
            {
                throw new HttpException(400, "the body must be a JSON object");
            }
            return Read(document.RootElement, img2img);
        }
    }

    private static A1111Request Read(JsonElement root, bool img2img)
    {
        var request = new A1111Request();
        bool scheduleGiven = false;
        string? samplerName = null;
        foreach (JsonProperty field in root.EnumerateObject())
        {
            JsonElement value = field.Value;
            string name = field.Name;
            switch (name)
            {
                case "prompt":
                    request = request with { Prompt = String(name, value) ?? "" };
                    break;
                case "negative_prompt":
                    request = request with { Negative = String(name, value) };
                    break;
                case "seed":
                    request = request with { Seed = ReadSeed(name, value) };
                    break;
                case "subseed":
                    request = request with { Subseed = ReadSeed(name, value) };
                    break;
                case "subseed_strength":
                    float amount = Number(name, value) ?? 0;
                    if (!(amount >= 0) || amount > 1)
                    {
                        throw Bad(name, "between 0 and 1");
                    }
                    request = request with { SubseedStrength = amount };
                    break;
                case "sampler_name" or "sampler_index":
                    samplerName = String(name, value) ?? samplerName;
                    break;
                case "scheduler":
                    if (String(name, value) is string schedule)
                    {
                        scheduleGiven = true;
                        request = schedule.Equals("automatic", StringComparison.OrdinalIgnoreCase)
                            ? request with { Schedule = null, AutomaticSchedule = true }
                            : request with { Schedule = ScheduleNamed(schedule) };
                    }
                    break;
                case "batch_size":
                    request = request with { BatchSize = Positive(name, value) ?? 1 };
                    break;
                case "n_iter":
                    request = request with { Iterations = Positive(name, value) ?? 1 };
                    break;
                case "steps":
                    request = request with { Steps = Positive(name, value) };
                    break;
                case "cfg_scale":
                    request = request with { Guidance = Number(name, value) };
                    break;
                case "width":
                    request = request with { Width = Positive(name, value) };
                    break;
                case "height":
                    request = request with { Height = Positive(name, value) };
                    break;
                case "override_settings":
                    request = OverrideSettings(request, value);
                    break;
                case "send_images":
                    request = request with { SendImages = Bool(name, value) ?? true };
                    break;
                case "save_images":
                    request = request with { SaveImages = Bool(name, value) ?? false };
                    break;
                case "init_images" when img2img:
                    request = request with { InitImage = ReadInitImage(value) };
                    break;
                case "denoising_strength" when img2img:
                    float strength = Number(name, value) ?? 0.75f;
                    if (!(strength > 0) || strength > 1)
                    {
                        throw Bad(name, "above 0 and at most 1");
                    }
                    request = request with { DenoisingStrength = strength };
                    break;
                case "resize_mode" when img2img:
                    int mode = Integer(name, value) ?? 0;
                    if (mode is not (0 or 1))
                    {
                        throw Bad(name, "0 (just resize) or 1 (crop and resize); filling is not done here");
                    }
                    request = request with { ResizeMode = mode };
                    break;
                default:
                    if (!AsksForNothing(name, value, img2img))
                    {
                        throw new HttpException(422, Unsupported(name, img2img));
                    }
                    break;
            }
        }

        if (samplerName is not null)
        {
            (SamplerKind sampler, ScheduleKind? legacy) = SamplerNamed(samplerName);
            request = request with { Sampler = sampler };
            // Before the scheduler field there was "DPM++ 2M Karras".
            if (legacy is not null)
            {
                if (scheduleGiven && !request.AutomaticSchedule && request.Schedule != legacy)
                {
                    throw Bad("sampler_name", $"\"{samplerName}\" names a schedule the scheduler field contradicts");
                }
                request = request with { Schedule = legacy, AutomaticSchedule = false };
            }
        }
        if (request.Count > MaxCount)
        {
            throw Bad("batch_size", $"batch_size times n_iter is at most {MaxCount}");
        }
        if (img2img && request.InitImage is null)
        {
            throw Bad("init_images", "img2img needs one picture");
        }
        return request;
    }

    /// <summary>The web UI's names for the samplers this program has, with
    /// the older names that carried the schedule on the end.</summary>
    public static readonly IReadOnlyList<(string Name, SamplerKind Kind, string[] Aliases)> Samplers = new[]
    {
        ("Euler a", SamplerKind.EulerAncestral, new[] { "k_euler_a", "k_euler_ancestral" }),
        ("Euler", SamplerKind.Euler, new[] { "k_euler" }),
        ("DPM++ 2M", SamplerKind.DpmPlusPlus2M, new[] { "k_dpmpp_2m" }),
        ("DPM++ 2M SDE", SamplerKind.DpmPlusPlus2MSde, new[] { "k_dpmpp_2m_sde" }),
    };

    /// <summary>The web UI's schedule names (the name, then the label), for
    /// the schedules this program has. Its "Automatic" is each family's own,
    /// listed apart.</summary>
    public static readonly IReadOnlyList<(string Name, string Label, ScheduleKind Kind)> Schedules = new[]
    {
        ("normal", "Normal", ScheduleKind.Linspace),
        ("karras", "Karras", ScheduleKind.Karras),
        ("exponential", "Exponential", ScheduleKind.Exponential),
        ("align_your_steps", "Align Your Steps", ScheduleKind.AlignYourSteps),
    };

    private static (SamplerKind, ScheduleKind?) SamplerNamed(string name)
    {
        foreach ((string own, SamplerKind kind, string[] aliases) in Samplers)
        {
            if (name.Equals(own, StringComparison.OrdinalIgnoreCase)
                || aliases.Contains(name, StringComparer.OrdinalIgnoreCase))
            {
                return (kind, null);
            }
        }
        foreach ((string schedule, string label, ScheduleKind kind) in Schedules)
        {
            if (name.EndsWith(" " + label, StringComparison.OrdinalIgnoreCase))
            {
                (SamplerKind sampler, _) = SamplerNamed(name[..^(label.Length + 1)]);
                return (sampler, kind);
            }
        }
        throw Bad("sampler_name", $"\"{name}\" is not one of {string.Join(", ", Samplers.Select(s => s.Name))}");
    }

    private static ScheduleKind ScheduleNamed(string name)
    {
        foreach ((string own, string label, ScheduleKind kind) in Schedules)
        {
            if (name.Equals(own, StringComparison.OrdinalIgnoreCase)
                || name.Equals(label, StringComparison.OrdinalIgnoreCase))
            {
                return kind;
            }
        }
        throw Bad("scheduler", $"\"{name}\" is not one of automatic, " +
                               string.Join(", ", Schedules.Select(s => s.Name)));
    }

    private static A1111Request OverrideSettings(A1111Request request, JsonElement value)
    {
        if (value.ValueKind == JsonValueKind.Null)
        {
            return request;
        }
        if (value.ValueKind != JsonValueKind.Object)
        {
            throw Bad("override_settings", "an object");
        }
        foreach (JsonProperty setting in value.EnumerateObject())
        {
            string name = "override_settings." + setting.Name;
            switch (setting.Name)
            {
                case "sd_model_checkpoint":
                    request = request with { Checkpoint = String(name, setting.Value) };
                    break;
                case "CLIP_stop_at_last_layers":
                    request = request with { ClipSkip = Positive(name, setting.Value) };
                    break;
                case "sd_vae" when setting.Value.ValueKind == JsonValueKind.Null
                    || (setting.Value.ValueKind == JsonValueKind.String && setting.Value.GetString() is "Automatic"):
                    break;
                case "samples_format" when setting.Value.ValueKind == JsonValueKind.String
                    && setting.Value.GetString() is "png":
                    break;
                default:
                    throw new HttpException(422, $"{name}: not a setting this server has");
            }
        }
        return request;
    }

    private static string ReadInitImage(JsonElement value)
    {
        if (value.ValueKind != JsonValueKind.Array || value.GetArrayLength() != 1
            || value[0].ValueKind != JsonValueKind.String)
        {
            throw Bad("init_images", "an array of one base64 picture");
        }
        string image = value[0].GetString()!;
        int comma = image.StartsWith("data:", StringComparison.Ordinal) ? image.IndexOf(',') : -1;
        return comma >= 0 ? image[(comma + 1)..] : image;
    }

    /// <summary>Whether a field this program has no counterpart for is at
    /// the value that asks for nothing: off, empty, the web UI's own
    /// default, or a setting that only matters to something that is off.</summary>
    private static bool AsksForNothing(string name, JsonElement value, bool img2img)
    {
        bool isNull = value.ValueKind == JsonValueKind.Null;
        bool isFalse = isNull || value.ValueKind == JsonValueKind.False;
        bool isEmpty = isNull
            || (value.ValueKind == JsonValueKind.String && value.GetString()!.Length == 0)
            || (value.ValueKind == JsonValueKind.Array && value.GetArrayLength() == 0)
            || (value.ValueKind == JsonValueKind.Object && !value.EnumerateObject().Any());
        bool isNumber = value.ValueKind == JsonValueKind.Number;
        switch (name)
        {
            // Saving and bookkeeping: what the web UI does with its own
            // files and job list, nothing to do with the image.
            case "do_not_save_samples" or "do_not_save_grid" or "override_settings_restore_afterwards"
                or "force_task_id" or "comments" or "include_init_images":
                return true;
            case "restore_faces" or "tiling" or "enable_hr" or "disable_extra_networks":
                return isFalse;
            case "styles" or "script_name" or "script_args" or "alwayson_scripts" or "refiner_checkpoint"
                or "infotext" or "firstpass_image":
                return isEmpty;
            // Hires fix's settings, read only when enable_hr is on.
            case "hr_scale" or "hr_upscaler" or "hr_second_pass_steps" or "hr_resize_x" or "hr_resize_y"
                or "hr_checkpoint_name" or "hr_sampler_name" or "hr_scheduler" or "hr_prompt"
                or "hr_negative_prompt" or "hr_additional_modules" or "firstphase_width" or "firstphase_height"
                or "refiner_switch_at":
                return true;
            // In txt2img the denoising strength is hires fix's too.
            case "denoising_strength":
                return !img2img;
            case "seed_resize_from_h" or "seed_resize_from_w":
                return isNull || (isNumber && value.GetDouble() is -1 or 0);
            case "eta" or "s_min_uncond" or "s_churn" or "s_tmax" or "s_tmin" or "s_noise" or "image_cfg_scale":
                return isNull;
            // img2img's inpainting settings, read only with a mask.
            case "mask" or "latent_mask" when img2img:
                return isNull;
            case "mask_blur" or "mask_blur_x" or "mask_blur_y" or "mask_round" or "inpainting_fill"
                or "inpaint_full_res" or "inpaint_full_res_padding" or "inpainting_mask_invert" when img2img:
                return true;
            case "initial_noise_multiplier" when img2img:
                return isNull || (isNumber && value.GetDouble() == 1);
            default:
                return false;
        }
    }

    private static string Unsupported(string name, bool img2img) => name switch
    {
        "enable_hr" => "enable_hr: hires fix is not done here; generate at the size you want",
        "restore_faces" => "restore_faces: face restoration is not done here",
        "tiling" => "tiling: tiling is not done here",
        "mask" or "latent_mask" => $"{name}: inpainting is not done here",
        "styles" => "styles: the web UI's saved styles are not here; put the text in the prompt",
        "script_name" or "script_args" or "alwayson_scripts" => $"{name}: scripts are not run here",
        "refiner_checkpoint" => "refiner_checkpoint: there is no refiner here",
        "disable_extra_networks" => "disable_extra_networks: <lora:> tags are always applied here",
        "seed_resize_from_h" or "seed_resize_from_w" => $"{name}: resizing the seed is not done here",
        "eta" or "s_min_uncond" or "s_churn" or "s_tmax" or "s_tmin" or "s_noise" =>
            $"{name}: the samplers here have no such setting; leave it out",
        "image_cfg_scale" => "image_cfg_scale: there is no instruct-pix2pix model here",
        "initial_noise_multiplier" => "initial_noise_multiplier: the noise is not scaled here",
        _ => $"{name}: not a field of {(img2img ? "img2img" : "txt2img")} here",
    };

    private static HttpException Bad(string name, string what) => new(422, $"{name}: {what}");

    private static string? String(string name, JsonElement value) => value.ValueKind switch
    {
        JsonValueKind.Null => null,
        JsonValueKind.String => value.GetString(),
        _ => throw Bad(name, "a string"),
    };

    private static bool? Bool(string name, JsonElement value) => value.ValueKind switch
    {
        JsonValueKind.Null => null,
        JsonValueKind.True => true,
        JsonValueKind.False => false,
        _ => throw Bad(name, "true or false"),
    };

    private static float? Number(string name, JsonElement value) => value.ValueKind switch
    {
        JsonValueKind.Null => null,
        JsonValueKind.Number when value.TryGetDouble(out double number) && double.IsFinite(number) =>
            (float)number,
        _ => throw Bad(name, "a number"),
    };

    private static int? Integer(string name, JsonElement value) => value.ValueKind switch
    {
        JsonValueKind.Null => null,
        JsonValueKind.Number when value.TryGetInt32(out int number) => number,
        _ => throw Bad(name, "a whole number"),
    };

    private static int? Positive(string name, JsonElement value) =>
        Integer(name, value) is int number && number < 1 ? throw Bad(name, "at least 1") : Integer(name, value);

    /// <summary>-1 or a seed this program can take.</summary>
    private static long ReadSeed(string name, JsonElement value)
    {
        if (value.ValueKind == JsonValueKind.Null)
        {
            return -1;
        }
        if (value.ValueKind != JsonValueKind.Number || !value.TryGetInt64(out long seed)
            || seed < -1 || seed > int.MaxValue)
        {
            throw Bad(name, $"-1 for a random one, or a whole number from 0 to {int.MaxValue}");
        }
        return seed;
    }
}
