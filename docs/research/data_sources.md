# Data that was used, and where it can be had

The repository includes selected language data such as WordNet entries, ALFRED instructions, word forms and [grammar practice pairs](../../neurogenesis/language_test/data/SOURCES.md). The code fetches the larger corpora, photos and recordings separately. Check each licence before redistribution.

| Data | Where | Good to know |
|---|---|---|
| AO-CHILDES, 5 million words said to children, by age | `phueb/BabyBERTa` on GitHub (`data/corpora/aochildes.txt`); as tables with speakers and word classes: `UIUCLearningLanguageLab/AOCHILDES` | "honey" in it is mostly the child. `corpus.py` leaves every Zorro sentence out of what is heard |
| Zorro and BLiMP, grammar pairs | `phueb/Zorro`, `alexwarstadt/blimp` | About 120 of Zorro's 646 words are rarer than 5 times in 400,000 sentences. 43 of BLiMP's 67 topics have at least 60 pairs with only common words |
| UD English-CHILDES, checked word tags | GitHub, CC BY-SA 4.0 | 48,000 sentences |
| 619 utterances to babies with what is in view | `eisape/Intentional-Model` on GitHub (Frank, Goodman and Tenenbaum 2009) | Published models there: F 0.10 to 0.22 for counting, 0.55 for their best |
| Speech to babies with syllables (Brent) | `alecristia/cdswordseg` on GitHub | |
| LibriSpeech test-clean with times of words and sounds | `MontrealCorpusTools/aligned-librispeech` on GitHub | Its readers read parts of Alice and Andersen, so those books leak test sentences |
| TIMIT, free sample of 16 speakers | `nltk_data` | Marked by hand; not for commercial use |
| Multilingual Spoken Words Corpus | `storage.googleapis.com/public-datasets-mswc/`, CC BY 4.0 | One 35 GB gzip stream. No words of one or two letters; "savory" and "whichever" have about 10 clips. 370,000 recordings of 1,297 words took about 25 minutes to prepare |
| COCO photos and captions | `s3.amazonaws.com/images.cocodataset.org` | Captions CC BY 4.0; photos belong to their Flickr authors, so none are kept here |
| Children's books, public domain | NLTK's copy of Project Gutenberg | |
| WordNet 3.0 | npm package `wordnet-db` | `language/dictionary.json.gz` and `words.json.gz` use WordNet. See the [full notice](../../neurogenesis/language/WORDNET-LICENSE.txt) included with both files |
| Word frequencies | `wordfreq` on PyPI | |
| UniMorph English | GitHub | Lacks hundreds of the commonest forms ("found", "children"); the UD English treebank fills the gap |
| ALFRED, household instructions | GitHub, MIT licence | `language/instructions.tsv.gz` is made from it |
| Noto Color Emoji | SIL Open Font License | Drawn pictures of everyday things |
| VerbNet | `verbs.colorado.edu` | Its licence asks for its notice on all copies, so nothing made from it is kept here. A small table written by hand gave the same picture |
| Simple English and English Wikipedia, science sentences | see `neurogenesis/library/encyclopedia.py` | About 900 MB, or 13 GB with more books |
