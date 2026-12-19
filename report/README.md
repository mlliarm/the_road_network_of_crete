# The 2006 report

The original study behind this repository. It was written in Greek in 2006 as a project for
the *Complex Networks* course, Department of Physics, University of Crete, spring semester
2005–2006 (instructors: Γ. Νεοφώτιστος, Γ. Τσιρώνης). The computations were done in
Fortran 77, visone, UCINET, gnuplot and Origin 6.0. The Python code in this repository
(`../model_cretan_road_network.py`) is a later reimplementation of the same analysis.

> Λιαρμακόπουλος Μιχαήλ (Liarmakopoulos, Michail), *Εργασία στα πολύπλοκα δίκτυα: Το οδικό
> δίκτυο της Κρήτης* [Project in complex networks: The road network of Crete], University of
> Crete, 29 September 2006.

## Contents

| Path | What it is |
|---|---|
| [`el/cretan-network-report-el-2006.pdf`](el/cretan-network-report-el-2006.pdf) | The original report in Greek (21 pages). Unchanged, except that Figure 1 (© Lonely Planet) is replaced by an OpenStreetMap map of the main towns and roads, with a note that links to the original image. |
| [`el/cretan-network-report-el.pdf`](el/cretan-network-report-el.pdf) | The same Greek text, typeset in LaTeX like the English translation, with only typos corrected ([errata](ERRATA.md), sections C and D). Source: `el/cretan-network-report-el.tex`. |
| [`en/cretan-network-report-en.pdf`](en/cretan-network-report-en.pdf) | English translation, typeset in LaTeX. Greek names are transliterated to Latin script (ELOT 743: Ηράκλειο → Irakleio, Χανιά → Chania), except Κρήτη, which is given its English name, Crete. The list of towns also gives each name in Greek, as in the clusters figure and in [`../data/`](../data). |
| [`en/translation-direct.md`](en/translation-direct.md) | Sentence-by-sentence translation that follows the original page by page, typos included. |
| [`ERRATA.md`](ERRATA.md) | Known issues in the original: the number of links, gaps between the edge and distance lists, a Fortran bug, and typos. |
| `en/*.tex`, `en/figures/`, `en/data/`, `en/code/` | LaTeX sources. The formulae, which were images in the original, are written in LaTeX. |
| [`en/tools/crete_map.py`](en/tools/crete_map.py) | Draws Figure 1 (the main towns and roads of Crete) from OpenStreetMap data, for the English translation and the Greek original. It replaces the Lonely Planet map. |
| [`el/tools/`](el/tools) | `panel.tex` and `graft.js`: build Figure 1 of the Greek original (the map and a note on the Lonely Planet original) and put it into the PDF with mutool. |

## What the report covers

- **Model:** 68 towns with more than 1000 inhabitants are the nodes. Paved roads, taken from
  the map «Κρήτη 1:200.000» (Road Editions), are the links. Each link is the shortest route
  between two towns. A link is dropped when a route through a third town is shorter. Road
  quality is preferred over shortest length.
- Cumulative degree distribution of the network, compared with random (Erdős–Rényi),
  small-world and preferential-attachment networks of the same size, with Gaussian and
  power-law fits.
- Betweenness, closeness, PageRank, hubs and degree of the towns.
- Newman–Girvan clustering into 4–6 communities, compared with the prefectures of Crete.
- The data: adjacency list (`AdjacencyCrete.net`, Pajek format) and road distances in km.

## Data provenance

The files in [`../data/`](../data) are the dataset of this report: the same 68 towns, the
same 200 edge lines (183 distinct edges) and the same 175 distances. They were digitised by
hand in 2006 from the Road Editions 1:200,000 map of Crete. See [`ERRATA.md`](ERRATA.md)
before using the distances.

## Building the PDFs

You need XeLaTeX (with polyglossia, for the Greek edition) and the fonts
*Linux Libertine O* and *DejaVu Sans Mono*.

```sh
cd en
xelatex cretan-network-report-en.tex && xelatex cretan-network-report-en.tex
cd ../el
xelatex cretan-network-report-el.tex && xelatex cretan-network-report-el.tex
```

The Greek edition uses the figures, Fortran code and numeric data of `en/`; only its list
of towns (`el/data/vertices.tex`) is its own.

Figure 1 is `en/figures/crete-main-towns.pdf`, drawn by `en/tools/crete_map.py`; see its
header for how to download the data and rebuild it. `en/tools/translit.py` holds the ELOT 743
transliteration used for the names.

## Licence

The contents of this folder are licensed under [CC BY 4.0](LICENSE), with the exceptions
listed in that file. The code in the rest of the repository is licensed under the AGPL v3.
