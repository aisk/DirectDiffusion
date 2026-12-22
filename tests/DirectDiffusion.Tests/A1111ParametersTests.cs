using System.Globalization;
using DirectDiffusion.Images;
using DirectDiffusion.Sampling;
using DirectDiffusion.Pipeline;
using DirectDiffusion.Models.Sdxl;
using DirectDiffusion.Text;
using DirectDiffusion.Weights;

namespace DirectDiffusion.Tests;

/// <summary>The parameters block a saved PNG carries: A1111's layout, English
/// names, invariant numbers, and a prompt that pastes back in.</summary>
public class A1111ParametersTests
{
    [Test]
    [SetCulture("de-DE")]
    public void LaysOutLikeA1111WhateverTheCulture()
    {
        var options = new GenerationOptions
        {
            Prompt = "1girl, smile",
            Negative = "lowres",
            Width = 832,
            Height = 1216,
            Steps = 15,
            Guidance = 5.5f,
            Sampler = SamplerKind.EulerAncestral,
            Schedule = ScheduleKind.Karras,
            CheckpointPath = @"C:\models\illustriousXL_v1.safetensors",
            Loras = new[] { new LoraSpec(@"C:\loras\watercolor_style.safetensors", 0.8f) },
        };

        string text = A1111Parameters.Format(options, seed: 7, SdxlFamily.Instance);

        Assert.That(text.Split('\n'), Is.EqualTo(new[]
        {
            "1girl, smile <lora:watercolor_style:0.8>",
            "Negative prompt: lowres",
            "Steps: 15, Sampler: Euler a, Schedule type: Karras, CFG scale: 5.5, Seed: 7, " +
            "Size: 832x1216, Model: illustriousXL_v1, Clip skip: 2, Version: DirectDiffusion",
        }));
    }

    [Test]
    public void TheVaeGoesInByNameUnderItsA1111Key()
    {
        var options = new GenerationOptions
        {
            CheckpointPath = @"C:\models\m.safetensors",
            Components = new Dictionary<string, string>
            {
                [SdxlFamily.VaeComponent.Id] = @"C:\models\vae\sdxl_vae_fp16_fix.safetensors",
            },
            ClipSkip = 1,
        };
        string text = A1111Parameters.Format(options, 1, SdxlFamily.Instance);
        Assert.That(text, Does.Contain(", Model: m, VAE: sdxl_vae_fp16_fix, Clip skip: 1,"));
        // A file not given is not named.
        Assert.That(A1111Parameters.Format(options with { Components = new Dictionary<string, string>() },
            1, SdxlFamily.Instance), Does.Not.Contain("VAE"));
    }

    [Test]
    public void ThePromptLinePastesBackIn()
    {
        var options = new GenerationOptions
        {
            Prompt = "1girl",
            CheckpointPath = "model.safetensors",
            Loras = new[]
            {
                new LoraSpec("a.safetensors", 1f),
                new LoraSpec(@"sub\b.safetensors", 0.65f),
            },
        };
        string prompt = A1111Parameters.Format(options, 0, SdxlFamily.Instance).Split('\n')[0];
        string stripped = LoraTags.Extract(prompt, out IReadOnlyList<LoraTag> loras);
        Assert.That(stripped, Is.EqualTo("1girl"));
        Assert.That(loras, Is.EqualTo(new[] { new LoraTag("a", 1f), new LoraTag("b", 0.65f) }));
    }

    [Test]
    public void ImageToImageRecordsTheStrength()
    {
        var options = new GenerationOptions
        {
            Width = 8,
            Height = 8,
            CheckpointPath = "m.safetensors",
            ReferenceImage = new ImageResult(8, 8, new byte[8 * 8 * 3]),
            Strength = 0.45f,
        };
        Assert.That(A1111Parameters.Format(options, 1, SdxlFamily.Instance),
            Does.Contain(", Denoising strength: 0.45,"));
        Assert.That(A1111Parameters.Format(options with { ReferenceImage = null }, 1, SdxlFamily.Instance),
            Does.Not.Contain("Denoising"));
    }

    [Test]
    [SetCulture("de-DE")]
    public void AVariationRecordsItsSeedAndStrengthUnderA1111sKeys()
    {
        var options = new GenerationOptions
        {
            CheckpointPath = "m.safetensors",
            VariationSeed = 42,
            VariationStrength = 0.25f,
        };
        Assert.That(A1111Parameters.Format(options, 1, SdxlFamily.Instance),
            Does.Contain(", Seed: 1, Size: 1024x1024, Model: m, Variation seed: 42, Variation seed strength: 0.25,"));
        Assert.That(A1111Parameters.Format(options with { VariationStrength = 0.125f }, 1, SdxlFamily.Instance),
            Does.Contain("Variation seed strength: 0.125,"));
        Assert.That(A1111Parameters.Format(options with { VariationStrength = 0 }, 1, SdxlFamily.Instance),
            Does.Not.Contain("Variation"));
    }

    [Test]
    [SetCulture("de-DE")]
    public void WhatIsWrittenReadsBack()
    {
        var options = new GenerationOptions
        {
            Prompt = "1girl, smile\nupper body",
            Negative = "lowres,\nbad hands",
            Width = 832,
            Height = 1216,
            Steps = 15,
            Guidance = 5.5f,
            Sampler = SamplerKind.DpmPlusPlus2MSde,
            Schedule = ScheduleKind.AlignYourSteps,
            CheckpointPath = @"C:\models\illustriousXL_v1.0.safetensors",
            Loras = new[] { new LoraSpec(@"C:\loras\watercolor.safetensors", 0.8f) },
            VariationSeed = 42,
            VariationStrength = 0.25f,
            ClipSkip = 1,
        };
        ParsedParameters parsed = A1111Parameters.Parse(A1111Parameters.Format(options, 7, SdxlFamily.Instance))!;
        Assert.Multiple(() =>
        {
            Assert.That(parsed.Prompt, Is.EqualTo(options.Prompt));
            Assert.That(parsed.Negative, Is.EqualTo(options.Negative));
            Assert.That(parsed.Loras, Is.EqualTo(new[] { new LoraTag("watercolor", 0.8f) }));
            Assert.That((parsed.Width, parsed.Height, parsed.Steps, parsed.Seed), Is.EqualTo((832, 1216, 15, 7)));
            Assert.That(parsed.Guidance, Is.EqualTo(5.5f));
            Assert.That(parsed.Sampler, Is.EqualTo(options.Sampler));
            Assert.That(parsed.Schedule, Is.EqualTo(options.Schedule));
            Assert.That(parsed.Model, Is.EqualTo("illustriousXL_v1.0"));
            Assert.That((parsed.VariationSeed, parsed.VariationStrength), Is.EqualTo((42, 0.25f)));
            Assert.That(parsed.ClipSkip, Is.EqualTo(1));
            Assert.That(parsed.Strength, Is.Null);
        });
    }

    [Test]
    public void ReadsWhatOtherProgramsWrite()
    {
        ParsedParameters parsed = A1111Parameters.Parse(
            "a cat\r\nSteps: 30, Sampler: DPM++ 2M Karras, CFG scale: 7, Seed: 4000000000, Size: 512x768, " +
            "Lora hashes: \"a: 1, b: 2\", Model: some-model")!;
        Assert.Multiple(() =>
        {
            Assert.That(parsed.Prompt, Is.EqualTo("a cat"));
            Assert.That(parsed.Negative, Is.Empty);
            Assert.That(parsed.Sampler, Is.EqualTo(SamplerKind.DpmPlusPlus2M));
            Assert.That(parsed.Schedule, Is.EqualTo(ScheduleKind.Karras));
            // Past what a seed holds here: not wrapped into another one.
            Assert.That(parsed.Seed, Is.Null);
            Assert.That(parsed.Settings["Seed"], Is.EqualTo("4000000000"));
            Assert.That(parsed.Settings["Lora hashes"], Is.EqualTo("a: 1, b: 2"));
            Assert.That(parsed.Model, Is.EqualTo("some-model"));
        });
        Assert.That(A1111Parameters.Parse("a\nSteps: 9, Sampler: Heun")!.Sampler, Is.Null);
    }

    [TestCase("detail, more: v2")]
    [TestCase("quote\"d, too")]
    [TestCase("plain_v1.0")]
    public void ANameSurvivesTheRoundTrip(string name)
    {
        string text = A1111Parameters.Format(new GenerationOptions { Prompt = "a cat", CheckpointPath = name + ".safetensors" },
            1, SdxlFamily.Instance);
        ParsedParameters parsed = A1111Parameters.Parse(text)!;
        Assert.That(parsed.Model, Is.EqualTo(name));
        Assert.That(parsed.ClipSkip, Is.EqualTo(2));
    }

    [Test]
    public void LinesMayEndInALoneReturn()
    {
        ParsedParameters parsed = A1111Parameters.Parse("a cat\rNegative prompt: lowres\rSteps: 9, Seed: 3")!;
        Assert.That((parsed.Prompt, parsed.Negative, parsed.Seed), Is.EqualTo(("a cat", "lowres", 3)));
    }

    [Test]
    public void APlainPromptIsNotABlock() =>
        Assert.That(A1111Parameters.Parse("1girl, smile\nNegative prompt: lowres"), Is.Null);
}
