# The Road Network of Crete
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25370682.svg)](https://doi.org/10.5281/zenodo.25370682)

Modelling the road network of Crete in the context of complex networks.

## Abstract
In this project we've constructed the road network of the biggest Greek island, Crete, as a spatial graph and analyzed its statistical properties and its structure. Doing so we found by using different metrics which node is most important in the network. Our initial question and motivation was to see if the network could be optimized in order to provide faster transportation between the nodes. But this is left for a future study. The main question we attempted to answer was if the road network of Crete is random, and by random we meant with a structure or properties close to that of the Erdos-Renyi random network.

## Is the road network of Crete random?
Only in its degree distribution; its structure is not random. The 2006 report compared only degree
distributions; the structural comparison below is new in this 2026 edition.

* **Degrees: like a random network.** The degrees of the towns fit a Poisson distribution, as
  in an Erdos-Renyi network (chi-squared test, p = 0.43; variance/mean = 0.95). The 2006 report
  found the same: its cumulative degree distribution "tends to the Poisson distribution".
* **Structure: not like a random network.** We compared Crete with 1000 Erdos-Renyi networks
  with the same numbers of nodes and edges (68 and 183), and with 1000 random rewirings of Crete
  that keep the degree of every town:

  | | Crete | Erdos-Renyi, same size | Crete rewired |
  |---|---|---|---|
  | Clustering coefficient | 0.55 | 0.08 | 0.08 |
  | Average shortest path (links) | 5.06 | 2.65 | 2.65 |
  | Diameter (links) | 14 | 5.2 | 5.1 |
  | Degree assortativity | +0.32 | -0.03 | -0.05 |

  None of the 2000 random networks reached Crete's values. Towns are linked to nearby towns,
  so the network has high clustering and long paths, like a lattice: it is a spatial network,
  neither random nor small-world (a small world would have short paths).

Run `python3 random_network_test.py` (about a minute) to reproduce the table, and
`python3 model_cretan_road_network.py circular` for the plots in `images/`, where Crete is
compared with an Erdos-Renyi network of the same size (`*matched*`) and with linking
probability 0.1 as in the 2006 report (`*0.1*`). The random networks use a fixed seed.

## The original 2006 report
This project started as a 2006 study for the *Complex Networks* course of the Department of
Physics, University of Crete. That study was written in Greek and computed in Fortran 77 and
visone. The report is in [`report/`](report/), together with:
* the original Greek PDF, and the same text typeset in LaTeX,
* an English translation typeset in LaTeX (names in Latin script, with the Greek in the list of towns),
* a list of [errata](report/ERRATA.md).

## Data
`data/` holds the dataset of the 2006 report. It has 68 towns of Crete with more than 1000
inhabitants, the roads that connect them, and the road distances in km. It was digitised by
hand from the Road Editions 1:200,000 map. See [`report/README.md`](report/README.md#data-provenance)
for how it was built, and [`report/ERRATA.md`](report/ERRATA.md) for known issues.

The data is the author's own simplified model of the network, not a copy of the map: the towns,
links and distances were chosen by applying the modelling rules of the report (towns with more
than 1000 inhabitants, one link per shortest route, road quality over length) to the map
«Κρήτη 1:200.000» (Road Editions). The files contain no map content beyond these facts.

## Dependencies
* python3
* networkx
* matplotlib
* numpy
* scipy

## Example run
Try `python3 model_cretan_road_network.py` and follow the instructions, e.g.
`python3 model_cretan_road_network.py circular`. It writes its plots to `images/`.

## AI assistance
The 2026 material (typeset editions, English translation, map, test script and code fixes) was
prepared with the help of Claude (Anthropic) and reviewed by the author.

## Contact
Questions, corrections or ideas: please [open an issue](https://github.com/mlliarm/the_road_network_of_crete/issues).

## Licence
The code is licensed under the [GNU AGPL v3](LICENSE). The report in `report/` is licensed
under [CC BY 4.0](report/LICENSE), with the exceptions listed there.

## Citation
See [`CITATION.cff`](CITATION.cff). GitHub shows it under "Cite this repository".

The project is archived on Zenodo:
- all versions (resolves to the latest): [10.5281/zenodo.25370682](https://doi.org/10.5281/zenodo.25370682)
- version 1.0.0: [10.5281/zenodo.25370683](https://doi.org/10.5281/zenodo.25370683)
