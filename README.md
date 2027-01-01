# Innerds

A free anatomy atlas for students and teachers. It has 17 pages: a whole body in 3D, and 16 close-ups you can look into and take apart. Tap any part to read what it is. 5,176 facts from named sources, and 322 about the model itself, nearly all of them sizes measured on it.

**Open it: [innerds.org](https://innerds.org/)**

![Innerds: the human body in 3D](site/share.jpg)

A project by Mathew Budnik. Every fact names its source, so you can check it. No anatomist has reviewed it so far. If you are one, please [take a look](review/quick.md) or write to hello@innerds.org. What has been checked, page by page, is in [REVIEW-STATUS.md](REVIEW-STATUS.md).

## What it is

A study and reference tool. You can:

- find a part by its name, also by its everyday name;
- see one system by itself;
- hide what lies in front, or show one part alone;
- read the facts of a part, with their sources;
- pull a model apart;
- put together your own quiz, from whole systems down to single parts, and send it on as a link;
- look at running, soccer, basketball and swimming: which muscles work, what gets hurt, the signs of an injury, how serious it can be and when to get help.

There is no account, no advertising and no tracking by us. The host, Cloudflare, sees what every web host sees: which address is opened, from where and with which browser. Quiz results stay in your own browser.

## What it is not

- It is not medical advice. Do not use it for diagnosis, treatment, planning an operation or emergencies. Ask a health professional.
- It is not a promise of better grades. No study has tested this atlas.
- It is not everybody's body. The whole body is one man's, and bodies differ. A woman's organs have their own pages. The breast is not included.
- Not everything is a scan. Some parts are drawn after measurements, some by rule. Their sheet says "Schematic", "Approximate", "Reconstruction" or "Adjusted shape", and the notes under More, About say more.
- The makers of the sources have not reviewed or endorsed it.

The idea, the direction and the calls on what goes in, how it looks and how it works are Mathew's. AI tools helped a lot along the way: with researching and writing the texts, building most of the shapes that are not from a scan, and comparing most of the facts with their sources a second time. No physician or teacher has reviewed them so far.

## The pages

- The human body (Life size)
- The human brain (Both halves)
- The human ear (A right ear)
- The human eye (A left eye)
- Female reproductive organs
- Female pelvis (Organs in place)
- The human heart (A man's heart)
- The human kidney (A left kidney)
- The human knee (A right knee)
- The human liver (With gallbladder)
- The human lungs (Both lungs)
- A human lymph node (Enlarged)
- Male reproductive organs
- A human muscle (The biceps)
- The human pancreas (In place)
- Human skin (Arm and finger)
- The human stomach (Half full)

**For teachers.** The pages of the whole body, the male and female reproductive organs and the female pelvis show sex organs, as an anatomy book does. On the whole body they are off when it opens, and its quiz does not ask about them. The home page shows ten single organs. It names the pages on the reproductive organs, without a picture of them. Look at all of them first and follow the rules of your school. You may print, copy and change pictures and texts for your class; the line to put with them, and more, stands under [For teachers and parents](https://innerds.org/about/#teachers). Every page has its own address, so you can send a class straight to another one.

## Open it on your own computer

The folder `site/` is the whole atlas. It needs a small web server, because browsers do not load 3D models from a plain file. Any static server will do. With Python:

```
python3 -m http.server 8000 --directory site
```

Then open http://localhost:8000 in a browser. It works without the internet. To put it online, copy `site/` to any web host. Nothing has to run there.

It has been tested in Chrome on a Mac, in windows as large as a phone and as a computer. On the phone side it was tested in Safari on a simulated iPhone. See [ACCESSIBILITY.md](ACCESSIBILITY.md).

## How it is built

Plain JavaScript and [three.js](https://threejs.org), with no build step for the site. The models are made with Python and Blender, starting from open scans and published measurements. [source/BUILD.md](source/BUILD.md) tells how to make them again. The known limits of the models are listed in [KNOWN-GAPS.md](KNOWN-GAPS.md).

## Licenses

| What | License |
|---|---|
| Code: the viewer in `site/kit`, the tools and the build scripts | MIT, see [LICENSE](LICENSE) |
| Models, pictures of the pages, texts and quiz | CC BY 4.0, see [LICENSE-MODELS.md](LICENSE-MODELS.md) |
| What comes from others: scans, two photographs, three.js, the typeface | their own terms, see [ATTRIBUTION.md](ATTRIBUTION.md) |

## Cite it

> Mathew Budnik (2026). Innerds, version 1.0. https://innerds.org/. Opened on (the day you read it).

Add the name of the page if you mean one page. [CITATION.cff](CITATION.cff) holds the same for programs. For a fact, cite the source that stands beside it.

## Report a mistake

Please do. [Open an issue](https://github.com/mathewbudnik/innerds/issues). It is public, and you need a free GitHub account for that. Or write to hello@innerds.org. Tell us the page, the part, what is wrong, and your source if you have one. [review/form.md](review/form.md) has the questions. More in [CONTRIBUTING.md](CONTRIBUTING.md).
