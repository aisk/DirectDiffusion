using System.Text;
using DirectDiffusion.Cli;
using DirectDiffusion.Sampling;

namespace DirectDiffusion.Tests;

/// <summary>Requests in the web UI's API shape, as serve reads them: what
/// maps, what is taken because it asks for nothing, and what is refused
/// rather than dropped.</summary>
public class A1111RequestTests
{
    private static A1111Request Parse(string json, bool img2img = false) =>
        A1111Request.Parse(Encoding.UTF8.GetBytes(json), img2img);

    private static void Refused(string json, string mentions, bool img2img = false) =>
        Assert.That(() => Parse(json, img2img), Throws.TypeOf<HttpException>()
            .With.Property(nameof(HttpException.Status)).EqualTo(422)
            .And.Message.Contains(mentions));

    [Test]
    public void TheFieldsThatMapAreRead()
    {
        A1111Request request = Parse("""
            {"prompt": "1girl", "negative_prompt": "blurry", "seed": 7, "subseed": 9,
             "subseed_strength": 0.25, "sampler_name": "Euler a", "scheduler": "karras",
             "batch_size": 2, "n_iter": 3, "steps": 28, "cfg_scale": 5.5, "width": 832, "height": 1216,
             "override_settings": {"CLIP_stop_at_last_layers": 2, "sd_model_checkpoint": "model.safetensors [abc]"},
             "send_images": false, "save_images": true}
            """);

        Assert.That(request.Prompt, Is.EqualTo("1girl"));
        Assert.That(request.Negative, Is.EqualTo("blurry"));
        Assert.That((request.Seed, request.Subseed, request.SubseedStrength), Is.EqualTo((7L, 9L, 0.25f)));
        Assert.That(request.Sampler, Is.EqualTo(SamplerKind.EulerAncestral));
        Assert.That(request.Schedule, Is.EqualTo(ScheduleKind.Karras));
        Assert.That(request.Count, Is.EqualTo(6));
        Assert.That((request.Steps, request.Guidance, request.Width, request.Height),
            Is.EqualTo(((int?)28, (float?)5.5f, (int?)832, (int?)1216)));
        Assert.That(request.ClipSkip, Is.EqualTo(2));
        Assert.That(request.Checkpoint, Is.EqualTo("model.safetensors [abc]"));
        Assert.That((request.SendImages, request.SaveImages), Is.EqualTo((false, true)));
    }

    [Test]
    public void WhatIsLeftOutIsTheServersDefault()
    {
        A1111Request request = Parse("{}");

        Assert.That(request.Seed, Is.EqualTo(-1), "random");
        Assert.That(request.Negative, Is.Null);
        Assert.That((request.Steps, request.Guidance, request.Width, request.Height, request.Sampler,
            request.Schedule, request.ClipSkip), Is.EqualTo(((int?)null, (float?)null, (int?)null, (int?)null,
            (SamplerKind?)null, (ScheduleKind?)null, (int?)null)));
        Assert.That(request.Count, Is.EqualTo(1));
        Assert.That((request.SendImages, request.SaveImages), Is.EqualTo((true, false)));
    }

    [Test]
    public void ScheduleNamesAreTheWebUis()
    {
        Assert.That(Parse("""{"scheduler": "Align Your Steps"}""").Schedule,
            Is.EqualTo(ScheduleKind.AlignYourSteps));
        Assert.That(Parse("""{"scheduler": "normal"}""").Schedule, Is.EqualTo(ScheduleKind.Linspace));
        A1111Request automatic = Parse("""{"scheduler": "Automatic"}""");
        Assert.That((automatic.Schedule, automatic.AutomaticSchedule), Is.EqualTo(((ScheduleKind?)null, true)));
        Refused("""{"scheduler": "beta"}""", "scheduler");
    }

    [Test]
    public void AnOlderSamplerNameCarriesItsSchedule()
    {
        A1111Request request = Parse("""{"sampler_name": "DPM++ 2M Karras"}""");
        Assert.That((request.Sampler, request.Schedule),
            Is.EqualTo(((SamplerKind?)SamplerKind.DpmPlusPlus2M, (ScheduleKind?)ScheduleKind.Karras)));
        Assert.That(Parse("""{"sampler_index": "k_euler"}""").Sampler, Is.EqualTo(SamplerKind.Euler));
        Refused("""{"sampler_name": "DPM++ 2M Karras", "scheduler": "exponential"}""", "contradicts");
        Refused("""{"sampler_name": "UniPC"}""", "sampler_name");
    }

    /// <summary>What a client sends with everything at the web UI's
    /// defaults is taken: none of it asks for anything.</summary>
    [Test]
    public void FieldsThatAskForNothingAreTaken()
    {
        Assert.That(() => Parse("""
            {"prompt": "x", "styles": [], "restore_faces": false, "tiling": false, "enable_hr": false,
             "hr_scale": 2, "hr_upscaler": "Latent", "hr_second_pass_steps": 0, "denoising_strength": 0.7,
             "firstphase_width": 0, "firstphase_height": 0, "seed_resize_from_h": -1, "seed_resize_from_w": -1,
             "eta": null, "s_churn": null, "do_not_save_samples": true, "do_not_save_grid": true,
             "override_settings_restore_afterwards": true, "script_name": null, "script_args": [],
             "alwayson_scripts": {}, "refiner_checkpoint": null, "disable_extra_networks": false,
             "comments": {}, "infotext": null, "force_task_id": null,
             "override_settings": {"sd_vae": "Automatic", "samples_format": "png"}}
            """), Throws.Nothing);
    }

    [Test]
    public void FieldsThatAskForWhatIsNotHereAreRefused()
    {
        Refused("""{"enable_hr": true}""", "hires fix");
        Refused("""{"restore_faces": true}""", "face restoration");
        Refused("""{"styles": ["anime"]}""", "styles");
        Refused("""{"script_name": "x/y/z plot"}""", "scripts");
        Refused("""{"eta": 0}""", "eta");
        Refused("""{"seed_resize_from_w": 512}""", "seed");
        Refused("""{"override_settings": {"sd_vae": "other.vae.pt"}}""", "sd_vae");
        Refused("""{"override_settings": {"eta_noise_seed_delta": 31337}}""", "eta_noise_seed_delta");
        Refused("""{"promt": "typo"}""", "promt");
        Refused("""{"init_images": ["x"]}""", "init_images", img2img: false);
    }

    [Test]
    public void BadValuesAreRefused()
    {
        Refused("""{"seed": -2}""", "seed");
        Refused("""{"seed": 4294967295}""", "seed");
        Refused("""{"steps": 0}""", "steps");
        Refused("""{"steps": "20"}""", "steps");
        Refused("""{"subseed_strength": 1.5}""", "subseed_strength");
        Refused("""{"batch_size": 4, "n_iter": 5}""", "at most 16");
        Assert.That(() => Parse("[]"), Throws.TypeOf<HttpException>().With.Property("Status").EqualTo(400));
        Assert.That(() => Parse("{"), Throws.TypeOf<HttpException>().With.Property("Status").EqualTo(400));
    }

    [Test]
    public void Img2ImgTakesOnePictureAndAResizeItCanDo()
    {
        A1111Request request = Parse("""
            {"init_images": ["data:image/png;base64,AAAA"], "denoising_strength": 0.4, "resize_mode": 1,
             "mask": null, "inpainting_fill": 0, "include_init_images": false}
            """, img2img: true);
        Assert.That(request.InitImage, Is.EqualTo("AAAA"), "the data URL's prefix is dropped");
        Assert.That((request.DenoisingStrength, request.ResizeMode), Is.EqualTo((0.4f, 1)));
        Assert.That(Parse("""{"init_images": ["AAAA"]}""", img2img: true).ResizeMode, Is.EqualTo(0));

        Refused("{}", "init_images", img2img: true);
        Refused("""{"init_images": ["AAAA", "BBBB"]}""", "init_images", img2img: true);
        Refused("""{"init_images": ["AAAA"], "resize_mode": 2}""", "resize_mode", img2img: true);
        Refused("""{"init_images": ["AAAA"], "denoising_strength": 0}""", "denoising_strength", img2img: true);
        Refused("""{"init_images": ["AAAA"], "mask": "AAAA"}""", "inpainting", img2img: true);
    }
}
