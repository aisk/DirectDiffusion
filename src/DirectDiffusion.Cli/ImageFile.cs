using DirectDiffusion.Images;
using DirectDiffusion.Pipeline;
using Vortice.Mathematics;
using Vortice.WIC;

namespace DirectDiffusion.Cli;

/// <summary>Reading and writing image files, which the command line does
/// with the Windows Imaging Component for reading and the library's own
/// encoder for writing. The models speak planar CHW floats in [-1, 1]; WIC
/// speaks packed rows.</summary>
internal static class ImageFile
{
    /// <summary>An image file as [1, 3, size, size] in [-1, 1], centre-cropped
    /// to a square and turned the right way up by its EXIF tag.</summary>
    public static float[] LoadSquare(string path, int size)
    {
        using var factory = new IWICImagingFactory();
        using IWICBitmapDecoder decoder = factory.CreateDecoderFromFileName(path);
        using IWICBitmapFrameDecode frame = decoder.GetFrame(0);
        using IWICFormatConverter rgb = ToRgb24(factory, frame);

        // Scale so the shorter side is exactly size, then take the centre.
        // A centred square stays centred under any turn or flip, so the
        // orientation can wait until after the crop.
        SizeI source = rgb.Size;
        double scale = (double)size / Math.Min(source.Width, source.Height);
        int width = Math.Max(size, (int)Math.Round(source.Width * scale));
        int height = Math.Max(size, (int)Math.Round(source.Height * scale));
        using IWICBitmapScaler scaler = factory.CreateBitmapScaler();
        scaler.Initialize(rgb, (uint)width, (uint)height, BitmapInterpolationMode.HighQualityCubic);

        var packed = new byte[size * size * 3];
        var centre = new RectI((width - size) / 2, (height - size) / 2, size, size);
        scaler.CopyPixels(centre, (uint)(size * 3), packed);
        ImageResult square = Orient(new ImageResult(size, size, packed), Orientation(frame));

        var chw = new float[3 * size * size];
        int plane = size * size;
        for (int pixel = 0; pixel < plane; pixel++)
        {
            chw[pixel] = square.Rgb24[pixel * 3] / 255.0f * 2.0f - 1.0f;
            chw[plane + pixel] = square.Rgb24[pixel * 3 + 1] / 255.0f * 2.0f - 1.0f;
            chw[2 * plane + pixel] = square.Rgb24[pixel * 3 + 2] / 255.0f * 2.0f - 1.0f;
        }
        return chw;
    }

    /// <summary>An image file as packed RGB24 rows at its own size, the way
    /// the pipeline takes a reference image; <see cref="Pixels.Resample"/>
    /// brings it to the size being generated. Turned the right way up by its
    /// EXIF tag before it is cropped.</summary>
    public static ImageResult LoadRgb24(string path)
    {
        using var stream = File.OpenRead(path);
        return Decode(stream);
    }

    /// <summary>Image bytes as packed RGB24 rows at their own size, turned the
    /// right way up by their EXIF tag. Any alpha is dropped, not composited.</summary>
    public static ImageResult Decode(Stream stream)
    {
        using var factory = new IWICImagingFactory();
        using IWICBitmapDecoder decoder = factory.CreateDecoderFromStream(stream);
        using IWICBitmapFrameDecode frame = decoder.GetFrame(0);
        using IWICFormatConverter rgb = ToRgb24(factory, frame);
        SizeI size = rgb.Size;
        var packed = new byte[size.Width * size.Height * 3];
        rgb.CopyPixels((uint)(size.Width * 3), packed);
        return Orient(new ImageResult(size.Width, size.Height, packed), Orientation(frame));
    }

    /// <summary>Packed RGB24 rows scaled to exactly <paramref name="width"/>
    /// by <paramref name="height"/>, the aspect ratio not kept: what the web
    /// UI calls "just resize". <see cref="Pixels.Resample"/> crops instead.</summary>
    public static byte[] Stretch(ImageResult image, int width, int height)
    {
        if (image.Width == width && image.Height == height)
        {
            return image.Rgb24;
        }
        using var factory = new IWICImagingFactory();
        using IWICBitmap source = factory.CreateBitmapFromMemory((uint)image.Width, (uint)image.Height,
            PixelFormat.Format24bppRGB, image.Rgb24, (uint)(image.Width * 3));
        using IWICBitmapScaler scaler = factory.CreateBitmapScaler();
        scaler.Initialize(source, (uint)width, (uint)height, BitmapInterpolationMode.HighQualityCubic);
        var packed = new byte[width * height * 3];
        scaler.CopyPixels((uint)(width * 3), packed);
        return packed;
    }

    /// <summary>Write [1, 3, H, W] in [-1, 1] as a PNG.</summary>
    public static void SavePlanar(float[] chw, int height, int width, string path) =>
        SavePacked(Pixels.ToRgb24(chw, height, width), height, width, path);

    /// <summary>Write packed RGB24 rows as a PNG.</summary>
    public static void SavePacked(byte[] rgb, int height, int width, string path) =>
        new ImageResult(width, height, rgb).SavePng(path);

    private static IWICFormatConverter ToRgb24(IWICImagingFactory factory, IWICBitmapSource source)
    {
        IWICFormatConverter converter = factory.CreateFormatConverter();
        converter.Initialize(source, PixelFormat.Format24bppRGB).CheckError();
        return converter;
    }

    /// <summary>The frame's EXIF orientation, 1 to 8; 1, upright, when the
    /// format or the file has none.</summary>
    private static int Orientation(IWICBitmapFrameDecode frame)
    {
        try
        {
            using IWICMetadataQueryReader reader = frame.MetadataQueryReader;
            object? value = reader.GetMetadataByName("System.Photo.Orientation").Value;
            int orientation = value is null ? 1 : Convert.ToInt32(value);
            return orientation is >= 1 and <= 8 ? orientation : 1;
        }
        catch (SharpGen.Runtime.SharpGenException)
        {
            // No metadata block, or no orientation in it.
            return 1;
        }
    }

    /// <summary>Packed rows turned from how they are stored to how the EXIF
    /// orientation says they are shown: 2 mirrors, 3 turns half way, 4 flips,
    /// 5 transposes, 6 turns a quarter clockwise, 7 transposes across the
    /// other diagonal, 8 turns a quarter anticlockwise.</summary>
    internal static ImageResult Orient(ImageResult image, int orientation)
    {
        if (orientation == 1)
        {
            return image;
        }
        int w = image.Width, h = image.Height;
        bool swaps = orientation >= 5;
        int outW = swaps ? h : w, outH = swaps ? w : h;
        var output = new byte[image.Rgb24.Length];
        for (int y = 0; y < outH; y++)
        {
            for (int x = 0; x < outW; x++)
            {
                (int sx, int sy) = orientation switch
                {
                    2 => (w - 1 - x, y),
                    3 => (w - 1 - x, h - 1 - y),
                    4 => (x, h - 1 - y),
                    5 => (y, x),
                    6 => (y, h - 1 - x),
                    7 => (w - 1 - y, h - 1 - x),
                    8 => (w - 1 - y, x),
                    _ => throw new ArgumentOutOfRangeException(nameof(orientation)),
                };
                image.Rgb24.AsSpan((sy * w + sx) * 3, 3).CopyTo(output.AsSpan((y * outW + x) * 3, 3));
            }
        }
        return new ImageResult(outW, outH, output);
    }
}
