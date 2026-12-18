# Direct translation (Greek → English)

Source: the original Greek report (21 pages, OpenOffice Writer, 2006).
This is a page-by-page, sentence-by-sentence translation. Wording, emphasis, typos in
numbers and the original spelling of technical terms (e.g. "Betweeness", "Prefferential",
"arxive.org", "R=-0/9663") are kept as they appear in the original. Proper names of people
and places are left in Greek. Figures are not reproduced here; their position
is marked with `[Figure: …]`. Formulae that were images in the original are written in LaTeX.

---

<!-- page 1 -->

**PROJECT IN COMPLEX NETWORKS:**
**The road network of Κρήτη**

*Λιαρμακόπουλος Μιχαήλ*, ph2566@edu.physics.uoc.gr

Spring Semester of the academic year 2005-2006

Professors: Γ.Νεοφώτιστος, Γ.Τσιρώνης

**Contents:**

1) Introduction
2) Construction of the model
3) The network of Κρήτη, and its characteristics
   - a) Nodes and links
   - b) Degree Distribution
   - c) We computed the following quantities concerning the nodes
   - d) Clusters
4) On the three networks RND, SMW, SF and centrality measures
5) Conclusions – remarks
6) References
7) Appendix A: Plots
8) Appendix B: Fortran code
9) Appendix C: Data
   - a) AdjacencyCrete.net
   - b) Data on the geographical distances between nodes
10) Acknowledgements

29.9.2006, Ηράκλειο Κρήτης

<!-- page 2 -->

[Figure: antique map of Κρήτη, "CANDIA olim CRETA"]

## 1) Introduction

Initially, our curiosity about the structure of the road network of the city of Ηράκλειο,
and the comparison with some seemingly structured network (e.g. that of Πάτρα), led us into
this adventure, which was the project.

Next, we thought of stepping further out of the microscopic system called Ηράκλειο and
looking at the prefecture and, why not, the whole of Κρήτη, which is what we finally chose.

The aim of the project was, from the very beginning, mysterious and obscure. There seemed
to be no meaning in what we were doing, and consequently we oscillated between zero and
one. As the final aim of this initial study of this spatial network we decided on its
optimization, which, however, we can only reach after first passing through many storms.

That is, we hope that through understanding its basic properties we will be able to propose
some changes, or the creation of some nodes or links, that will increase the flow of cars
on the roads.

Furthermore, we conjecture that, in order to improve the existing road network, new quality
links must be created that will further join the existing nodes (large towns).

In what follows we will do the above (study of the network), as well as compute various
centrality measures for each node separately. Then a comparison will be made with three
model networks, in order to raise more questions and, by extension, hypotheses, and to open
new —if I may be allowed the pun— roads towards useful proposals and ideas.

## 2) Construction of the model

The criteria by which we separated the information that interested us from the information
that was useless for this study were the following.

- We extracted the data from the map «Κρήτη 1:200.000», Road Editions,
  http://www.road.gr/
- We chose *urban settlements* with more than 1000 inhabitants (the largest urban
  structures in my data source) *as nodes* (nodes) and *asphalt-paved roads as links* of
  the nodes (links).
- Each link corresponds to the shortest route from town *i* to town *j*.
- Links that connect 2 towns *i*, *j* with a length greater than the length of the route
  through town k are not counted.

<!-- page 3 -->

- We choose link quality over minimum route length (if the dilemma arises).

We did not accept the above uncritically or without the slightest reflection. The truth is
that understanding the problem and, by extension, building a model based on assumptions
that make sense was the largest and most important part of this project.

Why we chose data from a map and not, say, from a database on the internet is not at all
obvious. Research was done, but we could not find anything worthwhile. And googlemaps did
not seem to us as practical as we had hoped from the start. So we turned to the immortal
method of «pencil and paper».

Our choice of the threshold on the size of the «towns» was based on the fact that we
preferred to study the whole of Κρήτη approximately rather than a part of it in detail, and
that is because, with the analogue database we had in our hands, this was the wiser choice.
We also hope that the conclusions are not as inaccurate as they would have been had we also
taken into account settlements with fewer than 1000 inhabitants (villages etc.).

The reasoning behind the fourth assumption in order was the following. We tried to imagine
how a driver travelling from a town Α to a town Β would think. In particular, in the case
where he had the choice of also passing through a town Γ, or even a second town Δ,
following a shorter route, or of going directly from Α→Β following a long route. We
thought, then, that what interests every person travelling by private car is to reach
their destination as fast as possible*1,4. So we reduced the links between towns whose road
distances were greater than 50km.

Besides, most towns on the northern and southern side of Κρήτη are joined by the national
road network, as is also seen in *figure 1*:

[Figure: map of the national road network of Κρήτη (Lonely Planet)]

*Figure 1:* The National road network of Κρήτη

source: lonely planet

So we come to the last assumption. We considered that the travel time from town Α to town Β
depends not only on the route *but also on the quality of the link*. We then judged that
*quality* is more important than minimum length.

<!-- page 4 -->

**So, if someone finds themselves in the dilemma of choosing the long quality route
Α→Β→Γ or the short non-quality route Α→Γ, we set as a principle that they will choose the
long but quality route.** The **optimum**, of course, is to choose the short and quality
routes, but if we kept only those, our network would be very poor in links.

*1 we did not take into account the share of drivers who are out for a drive and are in no hurry.

## 3) The network of Κρήτη, and its characteristic quantities

### a) Nodes and links

The towns (nodes) that we took into account are *68* and they are connected to each other
by *172* links.

### b) Degree Distribution

- **A little theory**

Newman et al¹ defined the distribution of the degrees p_k of a given node with k links,
and from wikipedia we see that:

$$p(k) = \sum_{v\in V \,|\, \deg(v)=k} 1$$

*Relation 1:* degree distribution

where v is a link (vertex) in the set V of the links of the graph, and deg(V) is the
degree of the vertex v.

It is, however, much more useful, for reasons mentioned by other researchers¹, to use the
cumulative distribution of the link degrees (cumulative degree distribution), which is
given by relation 2:

$$P_k = \sum_{k'=k}^{\infty} p_{k'}$$

*Relation 2:* cumulative degree distribution

where P_k is the probability that the degree is greater than or equal to k.

For our network we computed the cumulative *degree distribution*, and compared it with the
degree distribution of a *random network* (with linking probability equal to 0.1), of a
*small world network* (with neighbourhood radius equal to 3 and rewiring probability 0.02)
and with a *prefferential attachment network (aka "Scale Free network"*, with number of new
links per node equal to 3). It should be noted that all three networks mentioned above had
a number of nodes equal to that of the road network of Κρήτη, and that they were created
with the program visone.

Thus we obtained the following plots, which we will comment on below.

<!-- page 5 -->

[Figure: Cumulative degree distribution, N=68 (linear scale xy) — gnuplot]

*Plot 1:* Cumulative distribution of the degree of each node, for 4 networks: road
network of Κρήτη, Random, Small World, Power Law.

First of all, we observe that the distributions of the random network and of Κρήτη look
fairly similar in shape.

We also see how the values of P(k) vary in the small world network. The probability that
someone has degree (k<=5) is equal to one. And as k increases, the probability drops
abruptly, and we reach zero for k>7.

Finally, we observe that the behaviour of the power law network keeps some elements both
of the small world distribution and of the smoothness of the Poisson.

With a gaussian fit, what we said above is seen more clearly:

[Figure: bar chart pCRT / pRND with Gauss fits]

*Plot 2:* Cumulative distribution for the network of Κρήτη (pCRT) and the Erdos-Renyi
random network (pRND). Let it be noted that the network of Κρήτη «fits» the Poisson
distribution less well than the random network (χ² = 1.5Ε–4, R²=0.99737 for the pCRT and
χ² = 7.2Ε-5, R²=0,99888 for the pRND).

<!-- page 6 -->

[Figure: bar chart pRND / pSMW / pPRL with Gauss fits]

*Plot 3:* Cumulative distribution for the random, small world and scale free network
(pRND, pSMW, pPRL). We observe here better than in plot 1 that indeed the scale free
network initially resembles the small world but then shows behaviour similar to the random
one. We made a gaussian fit for the random and the scale free network and saw a difference
of 4 orders of magnitude in χ². (plots 2, 3 are shown at a larger size in appendix A)

Some further questions concern the similarity of the distribution of the power law network
with that of the random network. In the end, however, they are not related at all (and
therefore visone's Prefferential attachment network generator was indeed creating scale
free networks), which is seen in the following plot:

[Figure: log-log plot pPRL with linear fit, pRND with Gauss fit]

*Plot 4:* Comparison of the distributions of the random (pRND) network and of the scale
free network

<!-- page 7 -->

(pPRL) to verify the correct functioning of visone. With the linear fit we made to the
pPRL we found that R=-0/9663, Sd=0,1514 and log(P)=0.4921 –1.51632*log(k).

*2 Plot 1 was made with gnuplot, while 2, 3, 4 as well as their analysis with Origin© v.6.0.

### c) We computed the following quantities concerning the nodes

*Centrality measures:*

- *Betweeness centrality:*
  $$C_B(v) = \sum_{s\neq v\neq t\in V} \frac{\sigma_{st}(v)}{\sigma_{st}}$$
- *Closeness centrality:*
  $$C_C(v) = \frac{1}{\sum_{t\in V} d_G(v,t)}.$$
- *Pagerank:*
  $$PR(p_i) = \frac{1-d}{N} + d \sum_{p_j\in M(p_i)} \frac{PR(p_j)}{L(p_j)}$$

As well as the Hubs and degrees (of given vertex v) of the network of Κρήτη.

Thus, with the help of visone, we obtained the following:

*Table 1a:* the nodes with the highest centrality

| #Rank:        | 1  | 2  | 3  |
|---------------|----|----|----|
| Betweeness C. | 26 | 30 | 42 |
| Closeness C.  | 30 | 26 | 42 |
| Pagerank      | 52 | 26 | 49 |

| #Rank  | 1  | 2  | 3  | 4  | 5  | 6  |
|--------|----|----|----|----|----|----|
| Hubs   | 49 | 52 | 51 | 54 | 55 | 46 |
| Degree | 52 | 49 | 54 | 26 | 51 | 46 |

And according to the correspondence between towns and node numbering that we made at the
beginning, we have:

*Table 1b:* the towns with the highest centrality

| #Rank:        | 1          | 2       | 3            |
|---------------|------------|---------|--------------|
| Betweeness C. | Ρέθυμνο    | Πέραμα  | Γάζι         |
| Closeness C.  | Πέραμα     | Ρέθυμνο | Γάζι         |
| Pagerank      | Αρκαλοχώρι | Ρέθυμνο | Πάνω Αρχάνες |

<!-- page 8 -->

| #Rank  | 1            | 2            | 3        | 4        | 5        | 6        |
|--------|--------------|--------------|----------|----------|----------|----------|
| Hubs   | Πάνω Αρχάνες | Αρκαλοχώρι   | Πεζά     | Καστέλλι | Επισκοπή | Ηράκλειο |
| Degree | Αρκαλοχώρι   | Πάνω Αρχάνες | Καστέλλι | Ρέθυμνο  | Πεζά     | Ηράκλειο |

### d) Clusters

We used the program UCinet and, with the Newman-Girvan algorithm, we divided the graph of
the road network of Κρήτη into 4, 5 and 6 subgroups. We observed that for at least 4
clusters the network was somewhat reminiscent of the structure of Κρήτη by prefecture. So
the question arose for us whether, and in which case, the clusters of the Newman-Girvan
method divide our network in such a way that it corresponds to the subdivision of Κρήτη
into prefectures. And, by extension, what the maximum agreement between the two ways of
subdividing Κρήτη could be (prefectures vs. clusters by New-Gir).

[Figure: network graph of Κρήτη coloured by cluster]

*Figure 2:* The network of Κρήτη divided into 4 clusters

## 4) On the three networks RND, SMW, SF and centrality measures

We computed the above also for the following networks, in order to infer which nodes would
be central in these cases and to see what would happen if the road network of Κρήτη had one
of the following structures.

- Random network

<!-- page 9 -->

- Small world
- Prefferential attachments (Scale Free)

It was more out of curiosity that we posed this question to ourselves, and now, a few days
after the initial presentation, we recognise that it is not of major importance, so we do
not present the results again here.

*3 for the creation and export of the graphs of the Random, small world, prefferential
attachment networks and of the network of Κρήτη (see powerpoint) we used the software visone.
*4 the computations were done in Fortran77.

## 5) Conclusions – remarks

Just as every journey leaves you wiser at the end, even if you do not reach the destination
you were aiming for, so we too learned quite a lot from this project.

First of all, we learned to pose the right questions, and then we approach their answer by
making a few reasonable assumptions. On these we based our model.

Next, we showed that the cumulative distribution of the network of Κρήτη tends to the
Poisson distribution, with a small deviation, and we compared it with that of a random
network.

Furthermore, we verified the correct functioning of visone, about which we had doubts,
confirming the power law of scale free networks, in the case where N=68 and with a number
of new links per node equal to 3.

Then we computed the betweeness & closeness centralities as well as the pagerank & hubs of
the network of Κρήτη. The fact that in our model Αρκαλοχώρι had the largest Pagerank was not
something that caused us particular confusion, since we expected a large pagerank at one of
the nodes of the prefecture of Ηράκλειο, because of their dense connectivity.

The largest hubs were something that aroused our curiosity, and that is because we had not
found anything corresponding on the web or on arxive.org. We learned that this concept is
connected with the concept of «authorities», for which, however, we found for our network
exactly the same values as for the hub, and therefore it is not at all asymmetric compared
with the WWW ³

## 6) References

1. The structure and function of complex networks, M. E. J. Newman
2. Albert, R., & Barabasi, A.L. (2002). Statistical mechanics of complex networks. Review
   of Modern Physics, vol. 74, pp. 47-97. (*)
3. Jon M. Kleinberg, ACM Computing Surveys 31(4), December 1999,
   http://www.acm.org/surveys/Formatting.html. Copyright © 1999 by the Association for
   Computing Machinery, (link here)
4. The spatial structure of networks, M.T.Gastner, M.E.J.Newman, arXiv:cond-mat\0407680
   v1.

<!-- page 10 -->

## 7) Appendix A: Plots

[Figure: Plot 2, enlarged]

[Figure: Plot 3, enlarged]

<!-- page 11 -->

## 8) Appendix B: Fortran code

- To compute the degrees of the networks and construct the cumulative probability
  distributions, we wrote the following code.

```fortran
!        PURPOSE: Program to calculate the degrees of a network A(ai,j) and its cumulative degree
!                 distribution.
!
!        INPUT: Adjacency matrix A ←file: adjacency***.dat, ***=CRT,SMW,RND,PRL
!               A file with the #of vertices with degree(k) ←file: abcIN***.dat
!
!        OUTPUT: Degree distribution =#of vertices with degree(k) as a function of k → file
!                degrOUT.dat
!
!----------------------------------------------------------------------------------------------
      program degree
      implicit none
      integer i,j,n,ndegrees
      parameter (n=68,ndegrees=7)
      integer adj(1:n,1:n),degr(1:n),NumK(1:n)
      real*8 sum1,cdf
      external cdf

      open(1,file='adjacencySMW.dat')
      open(2,file='degrOUT.dat')
      open(3,file='abcINSMW.dat')
      do i=1,n
       read(1,*) (adj(i,j),j=1,n)
      enddo
      close(1)

         do i=1,n
          degr(i)=0
          NumK(i)=0
         enddo

       do i=1,n
        do j=1,n
         degr(i)=degr(i) +adj(i,j)
        enddo
        print*,degr(i)
       enddo

       do i=1,n
        write(2,*) degr(i)
       enddo
       close(2)

      do i=1,ndegrees
       read(3,*) NumK(i)
      enddo
      close(3)

      do i=1,n
       write(4,*) real(NumK(i))/n,i
       write(15,*) cdf(NumK,n,i),i
      enddo

!      print*, cdf(NumK,n,5),cdf(NumK,n,8)
      close(4)
      stop
      end

!     cumulative distribution function
      real*8 function cdf(NK,n,kmax)
      implicit none
      integer n,i,kmax
      integer NK(1:n)
      real*8 sum1

      do i=1,kmax-1
       sum1=sum1+NK(i)
      enddo

      cdf=(n-sum1)/real(N)
      return
      end
```

## 9) Appendix C: Data

### a) AdjacencyCrete.net

(Vertices shown in **bold** were bold in the original.)

```
*Vertices 68
```

- **1 "Παλαιόχωρα"**
- 2 "Έλος"
- 3 "Κίσσαμος"
- 4 "Δραπανιάς"
- 5 "Κάντανος"
- 6 "Καμπανός"
- 7 "Βουκολιές"
- 8 "Κολυμπάρι"
- 9 "Γεράνι"
- 10 "Αλικιανός"
- 11 "Γαλατάς"
- 12 "Βαμβακόπουλο"
- 13 "Μουρνιές"
- **14 "Χανιά"**
- 15 "Λούλος"
- 16 "Σούδα"
- 17 "Πιθάρι"
- 18 "Φρες"
- 19 "Καλύβες"
- 20 "Βρύσες"
- **21 "Χώρα Σφακίων"**
- 22 "Ασή Γωνιά"
- 23 "Επισκοπή"
- 24 "Κουρνάς"
- 25 "Πλακιάς"
- **26 "Ρέθυμνο"**
- 27 "Άδελε"
- 28 "Σπάλι"
- 29 "Αγ. Φωτεινή"
- 30 "Πέραμα"
- 31 "Φουρφουράς"
- 32 "Τυμπάκι"
- 33 "Μοίρες"
- 34 "Ζαρός"
- 35 "Γαράζο"
- **36 "Ανώγεια"**
- 37 "Αγίοι Δέκα"
- 38 "Γέργερη"
- 39 "Αγ. Βαρβάρα"
- 40 "Κρουσώνας"
- 41 "Τύλισος"
- 42 "Γάζι"
- 43 "Αγ. Μύρων"
- 44 "Βενεράτο"
- 45 "Προφήτης Ηλίας"
- **46 "Ηράκλειο"**
- 47 "Ασήμι"
- 48 "Πύργος"
- **49 "Πάνω Αρχάνες"**
- 50 "Αλικαρνασός"
- 51 "Πεζά"
- **52 "Αρκαλοχώρι"**
- 53 "Θραψανό"
- **54 "Καστέλλι"**
- 55 "Επισκοπή"
- 56 "Γούβες"
- 57 "Λιμένας Χερσονήσου"
- 58 "Μάλια"
- 59 "Τζερμαδιό"
- 60 "Νεάπολη"
- **61 "Άγ. Νικόλαος"**
- **62 "Ιεράπετρα"**
- 63 "Άνω Βιάνος"
- 64 "Κουτσουράς"
- 65 "Ζίρος"
- 66 "Σητεία"
- 67 "Παλαιόκαστρο"
- 68 "Βάμος"

```
*Edges
1     2     1.
1     5     1.
1     6     1.
2     1     1.
2     3     1.
2     4     1.
2     5     1.
2     7     1.
3     2     1.
3     4     1.
3     5     1.
3     8     1.
4     2     1.
4     3     1.
4     5     1.
4     7     1.
4     8     1.
5     1     1.
5     2     1.
5     3     1.
5     4     1.
5     6     1.
5     7     1.
6     1     1.
6     5     1.
6     7     1.
6     9     1.
6     10    1.
7     2     1.
7     4     1.
7     5     1.
7     6     1.
7     8     1.
7     9     1.
7     10    1.
8     3     1.
8     4     1.
8     7     1.
8     9     1.
9     10    1.
9     11    1.
9     14    1.
10    11    1.
10    12    1.
10    15    1.
11    12    1.
11    14    1.
12    14    1.
12    13    1.
12    15    1.
13    14    1.
13    15    1.
13    16    1.
14    16    1.
14    17    1.
15    16    1.
15    18    1.
15    19    1.
16    18    1.
16    19    1.
18    19    1.
18    20    1.
18    21    1.
19    20    1.
19    26    1.
20    21    1.
20    22    1.
20    23    1.
20    24    1.
20    26    1.
21    22    1.
21    25    1.
22    23    1.
22    25    1.
22    26    1.
22    28    1.
23    24    1.
23    25    1.
23    26    1.
23    28    1.
25    26    1.
25    28    1.
26    27    1.
26    28    1.
26    29    1.
26    30    1.
27    29    1.
27    30    1.
28    29    1.
28    31    1.
28    32    1.
29    30    1.
29    31    1.
29    32    1.
30    31    1.
30    36    1.
30    35    1.
30    42    1.
31    32    1.
31    33    1.
31    34    1.
32    33    1.
32    34    1.
33    34    1.
33    37    1.
33    38    1.
34    37    1.
34    38    1.
35    36    1.
35    42    1.
36    41    1.
37    38    1.
37    39    1.
37    47    1.
38    39    1.
39    43    1.
39    44    1.
39    45    1.
39    49    1.
39    51    1.
39    52    1.
40    42    1.
40    43    1.
41    42    1.
42    43    1.
42    46    1.
43    46    1.
43    44    1.
44    45    1.
44    47    1.
44    48    1.
44    52    1.
45    47    1.
45    48    1.
45    49    1.
46    49    1.
46    50    1.
46    51    1.
46    52    1.
46    53    1.
46    54    1.
46    55    1.
47    48    1.
47    49    1.
47    51    1.
47    52    1.
48    49    1.
48    51    1.
48    52    1.
49    50    1.
49    51    1.
49    52    1.
49    53    1.
49    54    1.
49    55    1.
49    56    1.
50    51    1.
50    52    1.
50    54    1.
50    55    1.
50    56    1.
51    52    1.
51    53    1.
51    54    1.
51    55    1.
52    53    1.
52    54    1.
52    55    1.
52    63    1.
53    54    1.
53    55    1.
54    55    1.
54    56    1.
54    57    1.
54    58    1.
54    59    1.
55    56    1.
56    57    1.
56    59    1.
57    58    1.
57    59    1.
58    59    1.
58    60    1.
59    60    1.
60    61    1.
61    62    1.
61    66    1.
62    63    1.
62    64    1.
62    66    1.
64    65    1.
64    66    1.
64    67    1.
65    66    1.
65    67    1.
66    67    1.
68    18    1.
68    19    1.
68    20    1.
68    26    1.
```

### b) Data on the geographical distances between nodes

- in ready-made matrix form d(i,j) for input into a program that will compute the average
  path length, where the indices i,j take values in the interval [1,68].
- the lengths are in km.

```
d(1,2)=29.0
d(1,5)=18.0
d(1,6)=26.0
d(2,3)=20.7
d(2,4)=21.2
d(2,5)=16.0
d(3,4)=6.5
d(3,5)=30.0
d(3,8)=18.0
d(4,5)=24.5
d(4,7)=17.0
d(4,8)=15.0
d(5,6)=21.0
d(5,7)=31.0
d(6,7)=46.0
d(6,9)=56.0
d(6,10)=40.5
d(7,8)=11.5
d(7,9)=14.5
d(7,10)=18.0
d(8,9)=9.5
d(9,10)=12.0
d(10,11)=7.5
d(10,12)=9.0
d(10,15)=35.5
d(11,12)=2.0
d(11,14)=2.5
d(12,13)=2.1
d(12,14)=1.5
d(12,15)=8.0
d(13,14)=3.0
d(13,15)=8.0
d(13,16)=8.0
d(14,16)=2.5
d(14,17)=1.5
d(15,16)=15.0
d(15,18)=32.0
d(15,19)=23.0
d(16,19)=12.0
d(16,18)=22.0
d(18,19)=10.0
d(18,20)=6.0
d(18,21)=40.0
d(18,68)=8.
d(19,26)=43.0
d(19,68)=7.
d(20,21)=36.0
d(20,22)=42.0
d(20,23)=18.5
d(20,24)=15.0
d(20,26)=26.5
d(20,68)=3.8
d(21,22)=34.0
d(21,25)=36.0
d(22,23)=16.5
d(22,25)=28.5
d(22,26)=34.5
d(22,28)=40.5
d(23,24)=6.0
d(23,25)=28.5
d(23,26)=20.5
d(23,28)=38.3
d(25,26)=30.5
d(25,28)=15.0
d(26,27)=7.5
d(26,28)=26.3
d(26,29)=33.0
d(26,30)=25.5
d(26,68)=30.
d(27,28)=35.0
d(27,29)=23.0
d(27,30)=21.5
d(28,29)=20.0
d(28,31)=28.5
d(28,32)=36.5
d(29,30)=28.5
d(29,31)=17.
d(30,31)=40.
d(30,35)=12.
d(30,36)=33.
d(30,42)=51.
d(31,32)=24.5
d(31,33)=44.5
d(31,34)=33.5
d(32,33)=10.5
d(32,34)=27.5
d(33,34)=12.
d(33,37)=8.5
d(33,38)=17.5
d(34,37)=13.5
d(34,38)=6.5
d(35,36)=17.5
d(35,42)=40.
d(36,41)=22.
d(37,38)=15.
d(37,39)=13.
d(37,47)=13.
d(38,39)=7.5
d(39,43)=15.
d(39,44)=10.
d(39,45)=27.
d(39,47)=22.
d(39,49)=32.
d(39,51)=31.
d(39,52)=44.
d(40,42)=16.
d(40,43)=10.
d(41,42)=6.
d(42,43)=19.5
d(42,46)=4.
d(43,44)=10.5
d(43,46)=15.5
d(44,45)=12.
d(44,47)=26.
d(44,48)=36.5
d(44,52)=36.5
d(45,46)=16.5
d(45,47)=32.
d(45,48)=36.5
d(45,49)=14.
d(46,49)=16.
d(46,50)=1.2
d(46,51)=16.
d(46,52)=29.5
d(46,53)=28.
d(46,54)=31.
d(47,48)=10.5
d(47,49)=33.
d(47,51)=33.5
d(47,52)=29.5
d(48,49)=31.5
d(48,51)=32.
d(48,52)=27.1
d(49,50)=16.
d(49,51)=12.5
d(50,51)=17.
d(50,52)=28.5
d(50,53)=26.
d(50,54)=29.5
d(50,55)=13.5
d(50,56)=14.5
d(51,52)=14.
d(51,54)=18.5
d(51,55)=16.
d(51,56)=16.
d(52,53)=5.
d(52,54)=14.
d(52,55)=16.5
d(53,54)=6.5
d(53,55)=18.5
d(54,55)=17.
d(54,56)=29.5
d(55,56)=17.
d(48,63)=36.
d(52,63)=30.
d(54,57)=20.
d(54,58)=22.5
d(54,59)=33.
d(56,57)=16.5
d(56,59)=36.5
d(57,58)=9.5
d(58,59)=19.5
d(58,60)=14.
d(60,61)=13.
d(61,62)=35.
d(61,66)=66.
d(62,63)=41.9
d(62,64)=21.5
d(62,66)=59.
d(64,65)=25.5
d(64,66)=34.5
d(64,67)=50.5
d(65,66)=27.
d(65,67)=39.5
d(66,67)=12.

!    endofdata
```

## 10) Acknowledgements

To those who put up with me this summer (and all these years), to my parents who made me a
human being, to my brother who teaches me how to think although he is younger, and to my
chosen friends, male and female (you know who you are).

Last but not least, to my professors, who gave me the opportunity, through the course, to
measure myself against whatever demons I hide inside me. As well as for the useful help &
encouragement they were able to provide me in what was essentially a self-study course.
