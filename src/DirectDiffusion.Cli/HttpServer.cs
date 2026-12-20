using System.Net;
using System.Net.Sockets;
using System.Text;
using System.Text.Encodings.Web;
using System.Text.Json;

namespace DirectDiffusion.Cli;

/// <summary>A refusal a handler words itself: the status code and the
/// sentence that goes back to the caller.</summary>
internal sealed class HttpException(int status, string message) : Exception(message)
{
    public int Status { get; } = status;
}

internal sealed record HttpRequest(string Method, string Path, IReadOnlyDictionary<string, string> Headers,
    byte[] Body);

internal sealed record HttpResponse(int Status, string ContentType, byte[] Body)
{
    /// <summary>A JSON answer, written by <paramref name="write"/>.</summary>
    public static HttpResponse Json(int status, Action<Utf8JsonWriter> write)
    {
        using var stream = new MemoryStream();
        using (var json = new Utf8JsonWriter(stream, new JsonWriterOptions
            {
                // Prompts in any script, readable; nothing here goes into HTML.
                Encoder = JavaScriptEncoder.UnsafeRelaxedJsonEscaping,
            }))
        {
            write(json);
        }
        return new HttpResponse(status, "application/json; charset=utf-8", stream.ToArray());
    }

    public static HttpResponse Error(int status, string message) => Json(status, json =>
    {
        json.WriteStartObject();
        json.WriteString("error", message);
        json.WriteString("detail", message);
        json.WriteEndObject();
    });
}

/// <summary>A small HTTP/1.1 server for programs on this machine. It
/// listens on 127.0.0.1 only, through a plain socket rather than http.sys,
/// which wants an URL reservation for anything but "localhost" and then
/// takes requests on every address. One request per connection. A browser
/// is turned away three ways: a request carrying an Origin, or a
/// Sec-Fetch-Site other than "none", is one a web page made; a POST must say
/// it is JSON, which a form cannot and a script can only after a preflight
/// that carries an Origin; and a Host other than the loopback's is a
/// rebound DNS name.</summary>
internal sealed class HttpServer : IDisposable
{
    private const int MaxHeaderBytes = 16 * 1024;
    // An img2img request carries its picture as base64.
    private const int MaxBodyBytes = 64 << 20;
    private static readonly TimeSpan IoTimeout = TimeSpan.FromSeconds(30);

    private readonly TcpListener _listener;
    private readonly Func<HttpRequest, Task<HttpResponse>> _handle;
    private readonly CancellationTokenSource _stop = new();

    public int Port { get; }

    /// <summary>Listening when it returns; throws <see cref="SocketException"/>
    /// when the port is taken. Every request goes to <paramref name="handle"/>
    /// once it has passed the checks above.</summary>
    public HttpServer(int port, Func<HttpRequest, Task<HttpResponse>> handle)
    {
        Port = port;
        _handle = handle;
        _listener = new TcpListener(IPAddress.Loopback, port);
        _listener.Start();
        _ = Task.Run(AcceptAsync);
    }

    public void Dispose()
    {
        _stop.Cancel();
        _listener.Stop();
    }

    private async Task AcceptAsync()
    {
        while (!_stop.IsCancellationRequested)
        {
            TcpClient client;
            try
            {
                client = await _listener.AcceptTcpClientAsync(_stop.Token);
            }
            catch (Exception) when (_stop.IsCancellationRequested)
            {
                return;
            }
            catch (SocketException)
            {
                // One connection reset before it was taken; the next is
                // another caller.
                continue;
            }
            _ = ServeAsync(client);
        }
    }

    private async Task ServeAsync(TcpClient client)
    {
        using (client)
        {
            try
            {
                NetworkStream stream = client.GetStream();
                HttpResponse response;
                try
                {
                    // A connection that sends nothing does not hold a task
                    // forever. The answer is not on that clock: a generation
                    // takes as long as it takes.
                    HttpRequest request;
                    using (var reading = CancellationTokenSource.CreateLinkedTokenSource(_stop.Token))
                    {
                        reading.CancelAfter(IoTimeout);
                        request = await ReadAsync(stream, reading.Token);
                    }
                    Check(request);
                    response = await HandleAsync(request);
                }
                catch (HttpException exception)
                {
                    response = HttpResponse.Error(exception.Status, exception.Message);
                }
                using var writing = CancellationTokenSource.CreateLinkedTokenSource(_stop.Token);
                writing.CancelAfter(IoTimeout);
                await WriteAsync(stream, response, writing.Token);
                // Closed with a refused body still unread, the socket would
                // reset and the caller would see that instead of the answer.
                client.Client.Shutdown(SocketShutdown.Send);
                var discard = new byte[16 * 1024];
                while (await stream.ReadAsync(discard, writing.Token) > 0)
                {
                }
            }
            catch (Exception)
            {
                // The caller went away or never finished asking.
            }
        }
    }

    /// <summary>The handler's answer, or its failure as one: an exception it
    /// throws, an IOException from a file it writes included, is the
    /// caller's 500, not the connection going away.</summary>
    private async Task<HttpResponse> HandleAsync(HttpRequest request)
    {
        try
        {
            return await _handle(request);
        }
        catch (Exception exception) when (exception is not HttpException)
        {
            Console.Error.WriteLine($"{request.Method} {request.Path}: {exception.Message}");
            return HttpResponse.Error(500, exception.Message);
        }
    }

    private void Check(HttpRequest request)
    {
        if (request.Headers.ContainsKey("Origin")
            || (request.Headers.TryGetValue("Sec-Fetch-Site", out string? site) && site != "none"))
        {
            throw new HttpException(403, "requests from a web page are not accepted");
        }
        if (!request.Headers.TryGetValue("Host", out string? host)
            || (host != $"127.0.0.1:{Port}" && host != $"localhost:{Port}"
                && host != "127.0.0.1" && host != "localhost"))
        {
            throw new HttpException(403, "the Host must be 127.0.0.1 or localhost");
        }
        if (request.Method is "POST" or "PUT" or "PATCH"
            && (!request.Headers.TryGetValue("Content-Type", out string? type)
                || !type.Split(';')[0].Trim().Equals("application/json", StringComparison.OrdinalIgnoreCase)))
        {
            throw new HttpException(415, "send the body as Content-Type: application/json");
        }
    }

    private static async Task<HttpRequest> ReadAsync(NetworkStream stream, CancellationToken cancellation)
    {
        var buffer = new byte[MaxHeaderBytes];
        int length = 0;
        int end;
        while ((end = HeaderEnd(buffer, length)) < 0)
        {
            if (length == buffer.Length)
            {
                throw new HttpException(431, "the request's headers are too large");
            }
            int read = await stream.ReadAsync(buffer.AsMemory(length), cancellation);
            if (read == 0)
            {
                throw new IOException("closed before the headers ended");
            }
            length += read;
        }

        string[] lines = Encoding.ASCII.GetString(buffer, 0, end).Split("\r\n");
        string[] first = lines[0].Split(' ');
        if (first.Length != 3 || !first[2].StartsWith("HTTP/1.", StringComparison.Ordinal))
        {
            throw new HttpException(400, "not an HTTP/1.x request line");
        }
        var headers = new Dictionary<string, string>(StringComparer.OrdinalIgnoreCase);
        foreach (string line in lines.Skip(1))
        {
            int colon = line.IndexOf(':');
            if (colon <= 0)
            {
                throw new HttpException(400, "a header line without a name");
            }
            headers[line[..colon].Trim()] = line[(colon + 1)..].Trim();
        }

        if (headers.ContainsKey("Transfer-Encoding"))
        {
            throw new HttpException(411, "send the body with a Content-Length");
        }
        int bodyLength = 0;
        if (headers.TryGetValue("Content-Length", out string? declared)
            && (!int.TryParse(declared, out bodyLength) || bodyLength < 0))
        {
            throw new HttpException(400, "Content-Length is not a length");
        }
        if (bodyLength > MaxBodyBytes)
        {
            throw new HttpException(413, "the body is too large");
        }
        var body = new byte[bodyLength];
        int already = Math.Min(length - (end + 4), bodyLength);
        Array.Copy(buffer, end + 4, body, 0, already);
        await stream.ReadExactlyAsync(body.AsMemory(already), cancellation);

        string target = first[1];
        int query = target.IndexOf('?');
        return new HttpRequest(first[0], query < 0 ? target : target[..query], headers, body);
    }

    private static int HeaderEnd(byte[] buffer, int length)
    {
        for (int i = 0; i + 3 < length; i++)
        {
            if (buffer[i] == '\r' && buffer[i + 1] == '\n' && buffer[i + 2] == '\r' && buffer[i + 3] == '\n')
            {
                return i;
            }
        }
        return -1;
    }

    private static async Task WriteAsync(NetworkStream stream, HttpResponse response, CancellationToken cancellation)
    {
        string head = $"HTTP/1.1 {response.Status} {Reason(response.Status)}\r\n" +
                      $"Content-Type: {response.ContentType}\r\n" +
                      $"Content-Length: {response.Body.Length}\r\n" +
                      "Cache-Control: no-store\r\n" +
                      "Connection: close\r\n\r\n";
        await stream.WriteAsync(Encoding.ASCII.GetBytes(head), cancellation);
        await stream.WriteAsync(response.Body, cancellation);
    }

    private static string Reason(int status) => status switch
    {
        200 => "OK",
        400 => "Bad Request",
        403 => "Forbidden",
        404 => "Not Found",
        405 => "Method Not Allowed",
        411 => "Length Required",
        413 => "Payload Too Large",
        415 => "Unsupported Media Type",
        422 => "Unprocessable Entity",
        431 => "Request Header Fields Too Large",
        500 => "Internal Server Error",
        _ => "Error",
    };
}
