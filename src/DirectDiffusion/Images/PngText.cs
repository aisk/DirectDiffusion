using System.IO.Compression;
using System.Text;

namespace DirectDiffusion.Images;

/// <summary>Putting a text chunk into an encoded PNG, and reading one back. Every generator writes the
/// settings that made an image into one, under the keyword "parameters", which
/// is how a picture handed back to a viewer — or to A1111, or to ComfyUI — still
/// knows its own prompt and seed.</summary>
public static class PngText
{
    private const int SignatureLength = 8;

    /// <summary>A copy of <paramref name="png"/> carrying one more text chunk.
    /// It goes directly after the header, ahead of the pixels, where every
    /// reader passes it. Latin-1 text goes in a tEXt chunk and anything else — a
    /// Chinese prompt, an emoji — in iTXt, which is the UTF-8 one; that is the
    /// choice PIL makes, and so the one the ecosystem knows how to read. A
    /// buffer that is not a PNG comes back untouched: this runs while saving,
    /// where losing the metadata beats losing the image.</summary>
    public static byte[] Insert(byte[] png, string keyword, string text)
    {
        if (png.Length < SignatureLength + 12 ||
            png[1] != 'P' || png[2] != 'N' || png[3] != 'G')
        {
            return png;
        }

        // The header is the first chunk after the signature; its declared length
        // says where it ends and the rest of the file begins.
        int afterHeader = SignatureLength + 12 + BigEndian(png, SignatureLength);
        if (afterHeader > png.Length)
        {
            return png;
        }

        byte[] chunk = Chunk(keyword, text);
        var result = new byte[png.Length + chunk.Length];
        Array.Copy(png, 0, result, 0, afterHeader);
        Array.Copy(chunk, 0, result, afterHeader, chunk.Length);
        Array.Copy(png, afterHeader, result, afterHeader + chunk.Length, png.Length - afterHeader);
        return result;
    }

    /// <summary>The text stored under <paramref name="keyword"/>, or null when
    /// the stream is not a PNG or has none. Reads tEXt, iTXt and zTXt, and
    /// seeks past the pixels, so a large image costs no more than a small one.
    /// A file that is cut short or damaged reads as having no text.</summary>
    public static string? Read(Stream png, string keyword)
    {
        try
        {
            var head = new byte[SignatureLength];
            png.ReadExactly(head);
            if (head[1] != 'P' || head[2] != 'N' || head[3] != 'G')
            {
                return null;
            }
            while (true)
            {
                png.ReadExactly(head);
                int length = BigEndian(head, 0);
                string type = Encoding.ASCII.GetString(head, 4, 4);
                if (length < 0 || length > png.Length - png.Position || type == "IEND")
                {
                    return null;
                }
                if (type is "tEXt" or "iTXt" or "zTXt")
                {
                    var body = new byte[length];
                    png.ReadExactly(body);
                    if (Text(type, body, keyword) is string text)
                    {
                        return text;
                    }
                    length = 0;
                }
                // The checksum follows the data; a viewer's job, not ours.
                png.Seek(length + 4L, SeekOrigin.Current);
            }
        }
        catch (Exception exception) when (exception is IOException or InvalidDataException)
        {
            return null;
        }
    }

    private static string? Text(string type, byte[] body, string keyword)
    {
        int end = Array.IndexOf(body, (byte)0);
        if (end < 0 || Encoding.Latin1.GetString(body, 0, end) != keyword)
        {
            return null;
        }
        int at = end + 1;
        bool compressed = type == "zTXt";
        if (type == "tEXt")
        {
            return Encoding.Latin1.GetString(body, at, body.Length - at);
        }
        if (type == "zTXt")
        {
            // One byte for the method, and there is only one.
            at++;
        }
        else
        {
            // Compression flag and method, then the language tag and the
            // translated keyword, each ended by a zero.
            compressed = at < body.Length && body[at] == 1;
            at += 2;
            for (int i = 0; i < 2; i++)
            {
                int zero = at <= body.Length ? Array.IndexOf(body, (byte)0, at) : -1;
                if (zero < 0)
                {
                    return null;
                }
                at = zero + 1;
            }
        }
        if (at > body.Length)
        {
            return null;
        }
        byte[] text = body[at..];
        if (compressed)
        {
            using var inflated = new MemoryStream();
            using (var zlib = new ZLibStream(new MemoryStream(text), CompressionMode.Decompress))
            {
                zlib.CopyTo(inflated);
            }
            text = inflated.ToArray();
        }
        return (type == "zTXt" ? Encoding.Latin1 : Encoding.UTF8).GetString(text);
    }

    private static byte[] Chunk(string keyword, string text)
    {
        bool latin1 = text.All(character => character <= 0xFF);

        var body = new List<byte>();
        body.AddRange(Encoding.Latin1.GetBytes(keyword));
        body.Add(0);
        if (!latin1)
        {
            // iTXt carries a compression flag and method, then an empty language
            // tag and an empty translated keyword, before the text itself.
            body.AddRange(new byte[] { 0, 0, 0, 0 });
        }
        body.AddRange(latin1 ? Encoding.Latin1.GetBytes(text) : Encoding.UTF8.GetBytes(text));

        var chunk = new byte[12 + body.Count];
        WriteBigEndian(chunk, 0, (uint)body.Count);
        Encoding.ASCII.GetBytes(latin1 ? "tEXt" : "iTXt").CopyTo(chunk, 4);
        body.CopyTo(chunk, 8);
        // The checksum covers the type and the data, not the length.
        WriteBigEndian(chunk, 8 + body.Count, Crc32(chunk, 4, 4 + body.Count));
        return chunk;
    }

    private static int BigEndian(byte[] data, int offset) =>
        (data[offset] << 24) | (data[offset + 1] << 16) |
        (data[offset + 2] << 8) | data[offset + 3];

    internal static void WriteBigEndian(byte[] target, int offset, uint value)
    {
        target[offset] = (byte)(value >> 24);
        target[offset + 1] = (byte)(value >> 16);
        target[offset + 2] = (byte)(value >> 8);
        target[offset + 3] = (byte)value;
    }

    private static readonly uint[] CrcTable = BuildCrcTable();

    private static uint[] BuildCrcTable()
    {
        var table = new uint[256];
        for (uint i = 0; i < table.Length; i++)
        {
            uint value = i;
            for (int bit = 0; bit < 8; bit++)
            {
                value = (value & 1) != 0 ? 0xEDB88320u ^ (value >> 1) : value >> 1;
            }
            table[i] = value;
        }
        return table;
    }

    internal static uint Crc32(byte[] data, int offset, int count)
    {
        uint crc = 0xFFFFFFFFu;
        for (int i = offset; i < offset + count; i++)
        {
            crc = CrcTable[(crc ^ data[i]) & 0xFF] ^ (crc >> 8);
        }
        return crc ^ 0xFFFFFFFFu;
    }
}
