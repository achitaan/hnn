# Sources and notices for bundled data

These notices apply to the named resources. Full speech corpora, photos and books are downloaded separately by the experiments that use them.

## Words and frequencies

`language/words.json.gz` and `language/dictionary.json.gz` use **Princeton WordNet 3.0**, copyright 2006 by Princeton University. All rights reserved. The package includes the [WordNet license](language/WORDNET-LICENSE.txt). The builders select English entries, normalize the text and keep a subset of lexical relations, senses or definitions.

The selection and ordering use frequency ranks from [wordfreq](https://github.com/rspeer/wordfreq#license) by Robyn Speer. `family/frequencies.py` contains a small selection of frequencies from version 3.1.1 rounded to counts per million. The wordfreq data are available under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Retain these credits and terms with the derived frequency data.

Sources credited by wordfreq include [Google Books Ngram Viewer](https://books.google.com/ngrams), the [Leeds Internet Corpus](http://corpus.leeds.ac.uk/list.html), [Wikipedia](https://www.wikipedia.org), [ParaCrawl](https://paracrawl.eu), [OpenSubtitles](https://www.opensubtitles.org/) through [OPUS](https://opus.nlpl.eu/OpenSubtitles2018.php), and the freely available [SUBTLEX lists](http://crr.ugent.be/programs-data/subtitle-frequencies) by Marc Brysbaert and colleagues.

## English word forms

`word_forms/data/english_forms.tsv` contains filtered forms with estimated counts. The [builder](word_forms/collect.py) assigns uses from grammatical tags and divides frequency counts across possible uses. The underlying data come from the following sources.

- [UniMorph English](https://github.com/unimorph/eng), including derivations, under [CC BY-SA 3.0](https://creativecommons.org/licenses/by-sa/3.0/).
- [Universal Dependencies English Web Treebank](https://github.com/UniversalDependencies/UD_English-EWT#licensecopyright). Annotations © 2013–2021 by The Board of Trustees of The Leland Stanford Junior University. All Rights Reserved. Annotations and database rights under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).
- [FrequencyWords](https://github.com/hermitdave/FrequencyWords) by Hermit Dave, English 2018 counts from [OpenSubtitles](https://www.opensubtitles.org/) via [OPUS](https://opus.nlpl.eu/OpenSubtitles2018.php). Content under [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/).

Keep the attribution and [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) terms with the combined table.

## Pictures

`world/data/everyday_things.npz` contains 32 × 32 raster images rendered from [Noto Color Emoji](https://github.com/googlefonts/noto-emoji) and six drawings from the project. The font, copyright 2013 Google LLC, is available under the [SIL Open Font License 1.1](https://github.com/googlefonts/noto-emoji/blob/main/LICENSE). The package includes the pictures only.

## Language test

See [the source notes](language_test/data/SOURCES.md) for selection and preparation. [BLiMP](https://github.com/alexwarstadt/blimp) by Warstadt et al. (2020) supplies sentence pairs under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). The common word list is a frequency ranking from [AO-CHILDES](https://github.com/phueb/BabyBERTa/tree/050688b914afd998d44e5101dbecf9e2d0ff7acc/data/corpora) by Huebner and Willits (2021), drawn from [CHILDES](https://childes.talkbank.org/) (MacWhinney, 2000). The transcripts stay outside the package.

[Zorro](https://github.com/phueb/Zorro/tree/687ba433e91a3815e8204a8fc0cf0577303b1660) by Huebner et al. (2021) supplies the other sentence pairs. The selection is lowercased.

```text
MIT License

Copyright (c) 2020 Philip Huebner

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## Household instructions

`language/instructions.tsv.gz` contains a selection of [ALFRED](https://github.com/askforalfred/alfred) instructions from version 2.1.0 (Shridhar et al., 2020). The [builder](language/build_instructions.py) filters the actions, normalizes case and replaces object names with placeholders.

```text
MIT License

Copyright (c) 2019 ALFRED

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```
