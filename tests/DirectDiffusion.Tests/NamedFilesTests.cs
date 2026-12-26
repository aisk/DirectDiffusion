using DirectDiffusion.Files;
using DirectDiffusion.Tests.Fixtures;

namespace DirectDiffusion.Tests;

/// <summary>The folder rules every kind of named file shares: the document
/// says what a file is, not the file's own name.</summary>
public class NamedFilesTests
{
    private sealed record Note(string Name, string Text);

    private static readonly NamedFiles<Note> Files = new("note",
        (document, _) => document.Split('\n') is [string name, string text] ? new Note(name, text) : null,
        note => $"{note.Name}\n{note.Text}", note => note.Name);

    [Test]
    public void ANewSpellingReplacesTheOldFile()
    {
        using var folder = new TempFolder();
        Files.Save(folder.Path, new Note("Rain", "one"));
        Files.Save(folder.Path, new Note("rain", "two"));
        Assert.That(Files.LoadAll(folder.Path), Is.EqualTo(new[] { new Note("rain", "two") }));
        Assert.That(Directory.GetFiles(folder.Path), Has.Length.EqualTo(1));
    }

    /// <summary>"a:b" and "a_b" both map to a_b: neither takes the other's
    /// file, and each is found again to be replaced or deleted.</summary>
    [Test]
    public void TwoNamesForOneFileNameKeepAFileEach()
    {
        using var folder = new TempFolder();
        string first = Files.Save(folder.Path, new Note("a:b", "one"));
        string second = Files.Save(folder.Path, new Note("a_b", "two"));
        Assert.That(second, Is.Not.EqualTo(first));
        Assert.That(Files.Save(folder.Path, new Note("a_b", "three")), Is.EqualTo(second));
        Assert.That(Files.LoadAll(folder.Path).Select(note => note.Text), Is.EquivalentTo(new[] { "one", "three" }));

        Assert.That(Files.Delete(folder.Path, "a:b"));
        Assert.That(Files.LoadAll(folder.Path).Select(note => note.Text), Is.EqualTo(new[] { "three" }));
        Assert.That(Files.Delete(folder.Path, "a:b"), Is.False);
    }

    [Test]
    public void AFileRenamedByHandIsStillWhatItSaysItIs()
    {
        using var folder = new TempFolder();
        string path = Files.Save(folder.Path, new Note("Rain", "one"));
        File.Move(path, folder.File("something else.json"));
        Assert.That(Files.LoadAll(folder.Path).Single().Name, Is.EqualTo("Rain"));
        Files.Save(folder.Path, new Note("Rain", "two"));
        Assert.That(Directory.GetFiles(folder.Path), Has.Length.EqualTo(1), "the renamed one is replaced");
    }

    [Test]
    public void WhatIsNotOneIsPassedOver()
    {
        using var folder = new TempFolder();
        File.WriteAllText(folder.File("broken.json"), "x");
        Files.Save(folder.Path, new Note("Rain", "one"));
        Assert.That(Files.LoadAll(folder.Path), Has.Count.EqualTo(1));
        Assert.That(Files.LoadAll(folder.File("missing")), Is.Empty);
        Assert.That(Files.Delete(folder.File("missing"), "Rain"), Is.False);
    }
}
