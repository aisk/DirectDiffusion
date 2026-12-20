using DirectDiffusion.Cli;
using DirectDiffusion.Images;

namespace DirectDiffusion.Tests;

/// <summary>The EXIF turns the command line applies to an image it reads,
/// on a 3x2 image whose pixels carry their own stored position.</summary>
public class ImageFileTests
{
    /// <summary>Stored as
    /// <code>
    /// a b c
    /// d e f
    /// </code>
    /// with each letter in the red channel.</summary>
    private static readonly ImageResult Stored = new(3, 2, Letters("abcdef"));

    private static byte[] Letters(string letters) =>
        letters.SelectMany(letter => new[] { (byte)letter, (byte)0, (byte)0 }).ToArray();

    [TestCase(1, 3, 2, "abcdef")]
    [TestCase(2, 3, 2, "cbafed")]
    [TestCase(3, 3, 2, "fedcba")]
    [TestCase(4, 3, 2, "defabc")]
    [TestCase(5, 2, 3, "adbecf")]
    [TestCase(6, 2, 3, "daebfc")]
    [TestCase(7, 2, 3, "fcebda")]
    [TestCase(8, 2, 3, "cfbead")]
    public void EachOrientationShowsTheImageUpright(int orientation, int width, int height, string shown)
    {
        ImageResult turned = ImageFile.Orient(Stored, orientation);

        Assert.That(turned.Width, Is.EqualTo(width));
        Assert.That(turned.Height, Is.EqualTo(height));
        Assert.That(turned.Rgb24, Is.EqualTo(Letters(shown)));
    }
}
