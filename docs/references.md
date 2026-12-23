---
title: "Neighbor embedding bibliography"
subtitle: "An annotated reading list, 1964–2026"
bibliography: references.bib
csl: references.csl
suppress-bibliography: true
output:
  html_document:
    theme: cosmo
    math_method: katex
    css: references.css
    toc: true
    toc_float:
      collapsed: true
---

[Documentation index](index.html) · [Previous page: Visualization](visualization.html)

These are the papers behind the options in `sneer`, along with work I found interesting when
trying to understand what makes a neighbor embedding work. For the original construction, start
with [SNE](#stochastic-neighbor-embedding-sne) and
[t-SNE](#t-distributed-stochastic-neighbor-embedding-t-sne). To see how much of the input survives
in the map, start with [neighborhood preservation](#neighborhood-preservation).

The list includes papers and preprints available through December 2026. Coverage of parametric and
out-of-sample methods such as [LION-tSNE](https://arxiv.org/abs/1708.04983) and graph layout
methods such as [tsNET](https://doi.org/10.1111/cgf.13187) is selective. [Download the
bibliography as BibTeX](references.bib).

## Embedding Methods

`sneer` implements metric MDS, Sammon mapping and several members of the SNE family through
[JSE](#jensen-shannon-embedding-jse). The later sections compare what happens when you change the
normalization, the shape of the output space, or the information you ask the map to preserve.

### Review

[@vandermaaten2009-review]

A tour of the methods that SNE and t-SNE were compared with, including a particularly useful
discussion of how those methods behave on artificial and real data.

[@debodt2025]

The newer review gives several methods the same data to work on. Figure 6 is a good place to
start. With 3,450 human genotypes to arrange, which features of the map survive a change from
PCA to t-SNE or UMAP? The [non-metric MDS paper](#non-metric-mds) returns to these same data.

[@peel2000]

[@deridder2003]

Two earlier uses of the t-distribution as a replacement for a Gaussian in a mixture model. Peel
and McLachlan use it for robust clustering, and de Ridder and Franc use it to fit local subspaces.
You can trace this connection through the Tilburg review and the references in de Ridder and
Franc.

[@priam2018]

Surveys the SNE family and draws connections with generative and probabilistic models.

### Metric multidimensional scaling (MDS) {#metric-multi-dimensional-scaling-mds}

[@borg2005]

[@hughes2002]

The book covers the choice of stress function in detail. Hughes and Lowe are worth reading
alongside it if a least-squares map of apparently unstructured data seems to have grown a pattern.

[@tenenbaum2000]

On a Swiss roll, two points on adjacent layers can be close in space and far apart along the
sheet. Isomap estimates the distance along the sheet by finding shortest paths on a neighbor
graph, then applies classical MDS to those distances. The smallvis experiment takes the same
shortest-path distances and fits them by minimizing metric stress.
[Geodesic MMDS](https://jlmelville.github.io/smallvis/package/articles/mmds.html#geodesic-mmds).

[@roweis2000]

Locally linear embedding (LLE) unrolls the sheet another way. It finds weights that reconstruct
each point from its neighbors, then looks for map coordinates in which those same weights still
reconstruct each point well.

[@dzwinel2019]

How much distance information does MDS need? IVHD gives each point a few nearest neighbors with
target distance zero and a few randomly chosen points with target distance one. Those pairs
supply the forces for the layout. Once the graph is built, even the original neighbor distances
can be discarded.

[@minch2023]

Minch and co-workers strip down t-SNE and UMAP to see how much each needs from the input graph.
On 7,000 MNIST digits they give every neighbor the same weight. With 10 or 20 neighbors per
digit, the simplified t-SNE gives neighborhood quality curves close to the original (Figure 1).

### Non-metric MDS

[@kruskal1964]

Suppose you trust the order of the dissimilarities but have no particular faith in their sizes.
Kruskal fits a monotone transformation of the dissimilarities and measures how closely the map
distances follow those fitted targets. Stress measures how much of a mismatch is left.

[@damrich2026]

Hughes and Lowe got a ring from noise by fitting squared distances. Damrich and Kobak ask what
happens when high-dimensional noise makes ordinary distances nearly equal. Their order can still
carry useful information. To fit non-metric MDS on larger datasets, the authors estimate the
monotone transformation on the first mini-batch of each epoch and reuse it for the rest. On the
human genotypes, triplet accuracy goes from 0.86 with metric MDS to 0.96 with non-metric MDS.

### Sammon Mapping

[@sammon1969]

### Stochastic Neighbor Embedding (SNE)

[@hinton2002]

The input probabilities answer a question for each point separately. If that point picked a
neighbor, how likely would it be to pick each of the other points? SNE tries to reproduce those
choices in the map.

### Symmetric Stochastic Neighbor Embedding (SSNE)

[@cook2007]

In the symmetric version, each pair has one joint probability. The authors also allow an object to
appear in several maps, so a single position needn’t account for all its neighbors.

[@vandermaaten2012]

The multiple-maps t-SNE paper follows up that last idea. Its word-association example shows why it
helps to let a word appear in different neighborhoods according to which meaning is in play.

### t-Distributed Stochastic Neighbor Embedding (t-SNE)

[@vandermaaten2008]

The Student kernel gives moderately separated points more room in the map. The paper also gives
the optimization recipe that later work keeps revisiting, especially the use of [early
exaggeration](#early-exaggeration).

### Heavy-Tailed Symmetric Stochastic Neighbor Embedding (HSSNE)

[@yang2009]

[@vandermaaten2009]

The parametric t-SNE paper independently considers a similar heavy-tailed kernel. It describes
three strategies for choosing the degrees of freedom, including learning them along with the
embedding.

[@debodt2018-tt]

tt-SNE uses Student kernels in both spaces. The choice of tail weight draws on the estimate of
intrinsic dimension in [multiscale JSE](#multiscale-embedding). In a two-dimensional output space
the resulting kernel is very close to the usual t-SNE kernel.

[@kobak2020]

The authors vary the tail weight in FIt-SNE. Heavier tails can reveal subclusters, although
optimization also takes longer. [Code and examples](https://github.com/dkobak/finer-tsne).
[Preprint](https://arxiv.org/abs/1902.05804).

[@kahloot2019]

Kahloot and Ekler try heavier tails on small NORB, CIFAR-10 and CIFAR-100, among other datasets.
They favor a somewhat heavier tail in those experiments. [Code and
results](https://github.com/kkahloots/Improving-t-SNE-Visualization-and-Clustering).

### Inhomogeneous t-SNE

[@kitazono2016]

### Weighted Symmetric Stochastic Neighbor Embedding (ws-SNE)

[@yang2014]

### Neighbor Retrieval Visualizer (NeRV)

[@venna2010]

NeRV treats visualization as a retrieval problem. Which neighbors would you miss by looking at the
map, and which apparent neighbors would it lead you to retrieve by mistake? Its cost lets you
choose how much each error matters.

### Jensen-Shannon Embedding (JSE)

[@lee2013]

### Elastic Embedding (EE)

[@carreiraperpinan2010]

Elastic embedding separates an attractive term from a repulsive term and leaves the output weights
unnormalized. The [ws-SNE paper](#weighted-symmetric-stochastic-neighbor-embedding-ws-sne) makes
the connection with symmetric SNE explicit. See also the [elastic embedding
gradient](experimental-gradients.html#elastic-embedding).

The [t-distributed elastic embedding experiments](https://jlmelville.github.io/smallvis/package/articles/tee.html)
use t-SNE’s heavy-tailed output kernel and keep EE’s adjustable repulsion strength. Starting with
weak repulsion and increasing it during the fit shifts the
[balance of attraction and repulsion](#attraction-and-repulsion) much as
[early exaggeration](#early-exaggeration) does in t-SNE.

### LargeVis

[@tang2016]

LargeVis constructs a neighbor graph in the input space and samples edges and negative examples to
fit the layout. As in elastic embedding, the output weights can be evaluated without summing over
all pairs. [Gradient derivation](experimental-gradients.html#largevis) · [Authors’
code](https://github.com/lferry007/LargeVis) · [Archived R
implementation](https://cran.r-project.org/package=largeVis).

### UMAP

[@mcinnes2018]

UMAP constructs a weighted graph from local neighborhoods using fuzzy sets. The layout uses
sampled attractive and repulsive updates much like LargeVis. The distinction between its stated
objective and the updates it actually makes is taken up [below](#attraction-and-repulsion).

[@mcinnes2018-software]

The shorter software paper accompanies the [Python implementation](https://github.com/lmcinnes/umap).

### NCVis

[@artemenkov2020]

NCVis reaches an implementation similar to LargeVis and UMAP by a different route.
Noise-contrastive estimation gives it both a cost function and a reason for the way it samples
pairs. [Code](https://github.com/stat-ml/ncvis).

### xSNE

[@strickert2012]

Strickert uses ranks to define neighborhood probabilities without searching for a bandwidth at a
chosen perplexity. [xSNE software](https://mloss.ratschlab.org/software/view/418/index.html).

### Doubly Stochastic Neighbor Embedding on Spheres (DOSNES)

[@lu2019]

In a graph with widely varying node degrees, highly connected nodes can crowd the center of a
t-SNE plot. DOSNES balances the affinity matrix so its rows and columns each sum to one and
constrains the output points to a sphere. [Preprint](https://arxiv.org/abs/1609.01977).

### Hyperbolic embeddings

[@nickel2017]

A Poincaré ball gives a branching hierarchy room to grow with distance from its root. Nickel and
Kiela use this geometry to learn representations of symbolic hierarchies.

[@zhou2021]

Zhou and Sharpee make the connection to t-SNE directly. They compare Euclidean and hyperbolic
distances in gene-expression data and use a hyperbolic metric for the t-SNE map. See the [gradient
guide’s discussion of output distances](gradients.html#euclidean-output-distances).

[@guo2022]

CO-SNE takes data already in a Poincaré ball and embeds it in a Poincaré disk. A term
matching each point’s distance from the origin helps keep the root of a hierarchy near the
center and its descendants farther out.

[@skrodzki2024]

Barnes–Hut t-SNE groups distant points in a quadtree to approximate their repulsion. Skrodzki
and co-workers show how to do the same calculation in a Poincaré disk. The trick is deciding
when a whole cell of the tree is far enough away in the hyperbolic metric.

### Global t-SNE (g-SNE)

[@zhou2022]

Global t-SNE adds a second KL divergence to the usual local one. Its input and output weights grow
with distance, giving far-apart pairs a say in the layout. [Gradient
derivation](gradients.html#g-sne-force-constant) · [Code](https://github.com/gyrheart/gsne) ·
[2018 preprint](https://doi.org/10.1101/331611).

### Stochastic cluster embedding (SCE)

[@yang2023]

Yang and co-workers introduce a scale factor for the low-dimensional similarities. Estimating that
scale during optimization changes the balance of attraction and repulsion and can bring out
clusters that t-SNE leaves merged. The [SCE force constant](gradients.html#sce-force-constant)
shows where the scale enters the update. [2021 preprint](https://arxiv.org/abs/2108.08003).

### Preserving density

[@narayan2021]

Two point clouds can have quite different densities and still occupy about the same area in a
t-SNE map. Den-SNE and densMAP add a term that rewards agreement between the log local radii
around corresponding points in the input and the map.

[@melville2022-leopold]

A little shameless self-promotion here. I wrote LEOPOLD as a lightweight approximation to
densMAP for `uwot`. It uses both points’ input neighborhood radii to scale their distance in
UMAP’s output kernel. For the same similarity, two points from dense neighborhoods can then
sit closer together on the map. The
[drnb experiments](https://jlmelville.github.io/drnb/articles/leopold.html)
show what happens as you turn up `dens_scale` on MNIST and on two clusters surrounded by noise.

[@poorna2026]

ScaleMAP puts the local scale back into the distance calculation. It divides each displacement
in the map by the geometric mean of the two points’ input neighborhood radii. The same change
works in UMAP and PaCMAP, so you can compare what happens to density under two different sets
of forces.

### Preserving larger-scale structure

[@vandermaaten2012-triplets]

Stochastic triplet embedding starts with judgments such as “A is more like B than C.”
Its t-distributed version uses a heavy-tailed kernel to model the probability of each judgment.
TriMap takes up a related question when the input is a dataset from which we can sample the
comparisons ourselves.

[@amid2019]

TriMap samples triplets. For an anchor and two other points, the constraint asks which of the two
should be closer to the anchor. A comparison can therefore carry information about a distant point
as well as a near neighbor.

[@wang2021]

The PaCMAP paper compares the forces in t-SNE, UMAP and TriMap, then uses three kinds of pairs in
its own method. Mid-near pairs have their greatest influence early on, when moving whole
neighborhoods relative to one another is still relatively easy.

[@jeon2025]

UMATO lays out a small set of hubs first, then uses them as anchors while fitting local
neighborhoods. How many hubs should get a say in that first layout? In the authors’ experiments,
local neighborhood scores favor fewer hubs than the measures of global structure do.

[@moon2019]

PHATE builds a diffusion process on the neighbor graph before applying multidimensional scaling to
distances between diffusion potentials. Its branching examples are a useful comparison if the
feature you hope to see is a transition between groups.

[@trofimov2023]

Join pairs of points closer than some distance and see which points are connected. Now do
the same in the map. With just seven points, Figure 2 shows how to keep track of disagreements
as you increase the distance. Trofimov and co-workers show how to differentiate the
Representation Topology Divergence and use it to train an autoencoder. For a slightly larger
example, see the mammoth in Figure 1. [Preprint](https://arxiv.org/abs/2302.00136).

[@lambert2022]

Four points give you six distances. SQuadMDS normalizes these distances by their sum, separately
in the input and the map, and tries to match the resulting proportions. Reshuffling the quartets
gives each point a succession of different partners. The hybrid adds the quartet gradient to
t-SNE's to give distant groups a say in where they end up.

[@kury2026]

What if t-SNE had to remember its PCA initialization? DREAMS adds a penalty for moving away
from a scaled PCA layout throughout optimization. You can vary the penalty to explore the
trade-off between local neighborhoods and the larger PCA arrangement. Compare this with
[changing just the starting coordinates](#initialization).

## Perplexity

The [qSNE paper](#quasi-newton) plots neighborhood entropy against bandwidth for each point. Its
staircase-shaped examples motivate choosing perplexity locally, so different parts of a dataset
can be viewed at different scales.

[@vladymyrov2013]

The authors call these input probabilities “entropic affinities” and show how to find the
bandwidths more efficiently at a specified perplexity.

[@cao2017]

Cao and Wang compare perplexities using a penalized version of the final embedding cost.

[@schubert2017]

Schubert and Gertz use local intrinsic dimensionality to adjust input distances. They also
symmetrize the conditional probabilities with a geometric mean. With sparse affinities this
retains an edge only if each endpoint includes the other among its neighbors.

[@vanassel2023]

Giving every point the same perplexity is easy enough until you average the conditional
probabilities with their transpose. SNEkhorn solves for a symmetric affinity matrix with a
lower bound on the entropy of each row. Under their assumptions, all but at most one row reach
the requested perplexity. In their experiments, even that last row cooperated.

[@gove2022]

Gove and co-workers run a grid search over perplexity, exaggeration and learning rate. Their
preferred settings depend in part on whether you care about keeping the single nearest
neighbor or the ranks of neighbors farther down the list. They also try predicting good
settings from properties of the input graph.

[@lin2024]

Suppose you know which part of a dataset is signal. Should you reward a map for faithfully
preserving the noise as well? Lin and Fukuyama compare settings against the known signal in
simulations and estimate the signal with PCA in their real-data examples. The neighborhood
size you prefer can change with the target.

### Intrinsic dimension

[@pesin1993]

[@granata2016]

Pesin gives the mathematical background for correlation dimension. Granata and Carnevale estimate
dimension from how neighborhoods grow with graph distance. The [intrinsic dimensionality
guide](dimensionality.html) explores the related question of what neighborhood growth looks like
when size is measured by perplexity.

[@sun2014]

What does a point's neighborhood look like as you turn up the precision of its Gaussian kernel?
Sun and Marchand-Maillet follow the whole path, integrating the square root of the Fisher
information along it. They compare these path lengths with those for data of known dimension.
The smallvis derivation uses the Fisher information at one precision to estimate a local
dimension. [Smallvis derivation](https://jlmelville.github.io/smallvis/package/articles/idp-theory.html#some-related-literature).

[@levina2004]

Levina and Bickel estimate dimension from the distances to a point's nearest neighbors. That
makes a handy comparison for a perplexity-based estimate when all you have saved is a short
neighbor list.

[@mackay2005]

Suppose you want a single dimension for the whole dataset. MacKay and Ghahramani pool the
local estimates by averaging their reciprocals and then inverting. Their example on a
five-dimensional manifold shows how much that order of operations matters with few neighbors.

[@zu2022]

SpaceMAP uses the dimension estimates above to decide what a distance means. Two neighborhoods
with the same radius can contain very different numbers of points. Zu and Tao use the ratio of
local to global intrinsic dimension to transform distances in the near neighborhood. The global
estimate also sets how quickly similarities fall off with distance in the map.

[@lai2026]

What’s left of the data once the t-SNE plot looks like a disk? In Figure 4 Lai and Lijffijt
sample a flat 128-dimensional space, embed the points and then give each point a random
angle, keeping its distance from the center of the disk. For both t-SNE and PaCMAP the
correlation between input and map distances drops from 0.15 to 0.13. Much of what little
survived was how central each point was in the original data.

## Multiscale Embedding

[@lee2014-multiscale]

[@lee2015]

These papers combine neighborhoods of different widths so the choice of one perplexity doesn’t
decide which scales the map can represent.

[@debodt2018-tt]

The multiscale t-SNE construction is particularly simple. Average the input probabilities over
perplexities and use the ordinary t-SNE output kernel. The same paper’s [tt-SNE
variant](#heavy-tailed-symmetric-stochastic-neighbor-embedding-hssne) changes the kernel too.

[@debodt2022]

The follow-up combines subsampling at different scales with tree approximations. This makes it
possible to keep large neighborhoods in the calculation as the number of observations grows.

[@huang2026]

Another way to fit a map at several scales is to change which coordinates the optimizer can
use. Here the first coordinates are combinations of low-frequency graph Laplacian eigenvectors.
Adding higher frequencies lets the optimizer move individual neighborhoods. You can watch fine
detail emerge while keeping the same input graph.

## Optimization

[@jacobs1988]

Delta-bar-delta is the antecedent of t-SNE’s adaptive gains. Each coordinate can take a different
step size, depending on how consistently its gradient points in one direction.

[@janet1998]

A variation on the adaptive learning-rate idea.

[@nam2004]

The original SNE objective was notoriously hard to optimize. Nam and co-workers fit a local
quadratic model and restrict the step to a region where that model is a reasonable approximation.

### Majorization-Minimization

[@yang2015]

Yang and co-workers compare majorization-minimization, L-BFGS, spectral directions and momentum on
the same datasets. Spectral directions generally reached a lower cost in less time than L-BFGS,
although they diverged in a couple of cases. There’s a wrinkle in interpreting the comparison with
momentum. The authors describe a line search, use default optimizer settings, and report overflow
even on COIL-20, which the original t-SNE paper embedded successfully.

### Quasi-Newton

[@hakkinen2020]

Häkkinen and co-workers use L-BFGS for full t-SNE. On their 10,000-point benchmarks they report
roughly an order of magnitude fewer iterations to reach comparable objective values, with a higher
cost per iteration. They also show a full-resolution map of 173,374 cells. [qSNE
software](https://bitbucket.org/anthakki/qsne/).

The choice of embedding seems to matter here. Vladymyrov and Carreira-Perpiñán found L-BFGS worked
well with a [fast multipole approximation](#distance-approximations) for elastic embedding, while
[spectral directions](#spectral-directions) were faster for t-SNE. That latter result is closer to
the [majorization-minimization comparison](#majorization-minimization).

Lee and co-workers also used L-BFGS with multiscale SNE and JSE, on smaller datasets and without
comparing optimizers.

### Nesterov Accelerated Gradient

[@nesterov1983]

The original acceleration result concerns smooth convex optimization. Sutskever and co-workers
give the momentum formulation used in many implementations.

[@sutskever2013]

[@lambert2023]

This paper suggests that using Nesterov momentum with a high momentum coefficient (0.995), and
scaling the gradient at each step so it has a constant RMS means you don't need to use early
exaggeration. I think you [still need early exaggeration](https://jlmelville.github.io/smallvis/package/articles/gradient-scaling.html).
But if you keep it (and turn down the momentum a bit during the early exaggeration phase), the
combination of Nesterov momentum and gradient scaling results in an optimizer that can be *twice*
as efficient as the standard Delta-Bar-Delta optimization, i.e. you get the same results at 500
iterations with the Lambert optimization, compared to 1000 iterations with the default t-SNE
optimization.

In Table 1 Lambert and co-workers compare one run with the best of twelve combinations of
learning rate and exaggeration using the [area under the $R_{NX}$ curve](analysis.html#rnx_auc_embed).
On COIL-20 the best exaggeration factor for the standard optimizer was 1. So it dispensed
with early exaggeration too.

### Adaptive Restart

[@odonoghue2015]

[Preprint](https://arxiv.org/abs/1204.3982).

[@su2016]

### Early Exaggeration

[@linderman2019-clustering]

For clustered affinities, Linderman and Steinerberger connect the early iterations to spectral
clustering. Their analysis includes fixed-step gradient descent with learning rate 1 and
exaggeration proportional to the number of points, a rather different regime from the usual t-SNE
defaults. [Preprint](https://arxiv.org/abs/1706.02582).

[@arora2018]

Arora, Hu and Kothari ask a stronger question. Under what separation and concentration conditions
on the input clusters will t-SNE produce visibly separated groups? Their guarantees make those
assumptions explicit.

[@cai2022]

Cai and Ma follow the dynamics beyond early exaggeration. In their analysis the first stage
resembles power iteration on a graph Laplacian, followed by a phase in which repulsion drives
groups apart. [2021 preprint](https://arxiv.org/abs/2105.07536v1).

[@belkina2019]

Belkina and co-workers monitor the relative drop in KL divergence to decide when to end early
exaggeration. For the cytometry and transcriptomics datasets they study, they see relatively
little change across exaggeration factors between 4 and 20.

They also set the learning rate to $n / \alpha$, where $n$ is the number of observations and
$\alpha$ is the exaggeration factor. With $\alpha=12$, for instance, this exceeds the Barnes–Hut
implementation’s usual learning rate of 200 once there are more than 2,400 observations.
[Preprint](https://doi.org/10.1101/451690).

For another approach to setting the learning rate, see [bigMap](#other-fast-t-sne-methods).

[@lee2026]

Lee and co-workers start t-SNE with four representatives from a binary tree. Split each
representative into its two children, rescale the map and run t-SNE again. By the time every
point is present, the coarser layouts have already supplied an initialization. On their
test datasets this preserves more global structure than starting with early exaggeration.

### Attraction and repulsion

[@bohm2022]

Böhm, Berens and Kobak vary the strength of attraction throughout optimization. Strong attraction
produces layouts resembling Laplacian eigenmaps. On their examples UMAP falls near moderately
exaggerated t-SNE along this spectrum. The comparison is based on the layouts produced by the
two algorithms. [2020 preprint](https://arxiv.org/abs/2007.08902v1).

[@damrich2021]

Damrich and Hamprecht derive the effective loss from UMAP’s actual sampling scheme. Negative
sampling greatly reduces the weight of repulsion relative to the published all-pairs
cross-entropy, which helps explain UMAP’s position on the spectrum.
[Preprint](https://arxiv.org/abs/2103.14608).

[@damrich2023]

Damrich and co-workers get from t-SNE to a UMAP-like layout by changing how the output
similarities are normalized. Noise-contrastive estimation can learn the normalization constant.
Fix it instead, as negative sampling does, and the same data can end up in much tighter
clusters. [Paper](https://openreview.net/pdf?id=B8a1FcY0vi) ·
[Code](https://github.com/berenslab/contrastive-ne).

[@draganov2023]

ActUp puts the two algorithms in the same implementation so you can swap their parts one at a
time. In their experiments, normalizing the input and output similarities is enough to turn a
UMAP-like layout into a t-SNE-like one.

[@islam2026]

An attractive UMAP update can leave two points farther apart. If the points are close and the
step is large enough, they move past each other. Islam and Fleischer work out when this happens
and show how reducing the learning rate changes which pairs move closer together.

[@calder2026]

Calder and co-workers study a rescaled t-SNE objective as the number of points grows. Under
their assumptions, attraction becomes a gradient regularization term and repulsion a penalty
on crowding in the output density. Their one-dimensional example admits a smooth minimizer
and, in a relaxed sense, infinitely many discontinuous ones.

### Spectral Directions

[@vladymyrov2012]

[@vandermaaten2010]

This advocates a similar approach to spectral directions, although with a slightly different line
search and without enforcing positive definiteness of the inverse Hessian approximation.

## Evaluation

### Precision–recall and ROC curves {#precision-recall-auc-and-receiver-operating-characteristic-area-under-the-curve}

[@davis2006]

[@keilwagen2014]

In `sneer`, you can treat each point as a query and ask how well distance in the map retrieves
other points with the same label. Davis and Goadrich explain the relationship between ROC and
precision–recall curves. Keilwagen and co-workers show why the interpolation between operating
points matters when calculating area under a precision–recall curve.

### Neighborhood Preservation

[@venna2001]

Trustworthiness asks how far down the original neighbor ranking you have to go to find an apparent
neighbor from the map. Continuity asks the same question with the input and map exchanged.

[@chen2009]

Chen and Buja’s local continuity meta-criterion starts with the fraction of shared neighbors at a
given neighborhood size and subtracts the overlap expected by chance.

[@hamilton2026]

Which neighborhoods are we asking the map to preserve? Hamilton and co-workers compare each
cell’s neighbor lists at successive stages of a single-cell analysis using Jaccard distance.
The neighbors can change substantially at the PCA step alone. In the smallvis comparison on
`macosko2015`, reducing the data to 100 principal components retained only 12% of each cell’s
original 15 neighbors on average.
[Neighborhood overlap after PCA](https://jlmelville.github.io/smallvis/package/articles/pacmap.html#overlap-with-exact-nearest-neighbors).

[@huang2022]

Huang and co-workers compare six methods on transcriptomic data. Alongside neighborhood scores
they ask whether the map preserves the distance ordering of randomly chosen triplets. PaCMAP
does well on both kinds of measure in their comparisons. They also vary the preprocessing to see
how much of each result depends on the data handed to the embedding method.

[@lee2009]

The co-ranking matrix records both ranks for every pair. That lets you see whether a map
introduces false neighbors, loses original neighbors, or does both at a particular scale.

[@lee2010]

The follow-up asks how to compare maps when their ranking depends on the neighborhood size.
For the area under the $R_{NX}$ curve used in `sneer`, see the
[multiscale JSE paper](#multiscale-embedding) and the [guide to quality measures](analysis.html).

The [qSNE paper](#quasi-newton) proposes a pointwise information-loss score computed from the
input entropy and the contribution to KL divergence. It approaches one as the divergence grows. On
the authors’ examples it tracks the fraction of neighbors retained, particularly at local scales.

[@snoeck2026]

Even if we give up on preserving distances, can a scatterplot recover every edge of the input
neighborhood graph using a single distance threshold? Snoeck and co-workers show that for most
graphs, and typically for sparse regular graphs too, the number of dimensions needed grows with
the number of points.

[@bergam2026]

Can you work backwards from two well-separated islands on a t-SNE map to the strength of the
clustering in the input? Bergam and co-workers construct inputs with different degrees of
separation that share a t-SNE solution. The gap you see in the plot cannot settle the question.

### Pairwise distances

[@heiser2020]

Heiser and Lau use earth mover’s distance to compare the distributions of pairwise distances in
the input and the map. You could shuffle which point gets which map position and the distribution
of distances would stay the same.
On MNIST, with the distance normalization used in smallvis, random starting coordinates with a
standard deviation of 0.0001 gave a smaller earth mover’s distance than the PCA layout.
[Smallvis validation comparison](https://jlmelville.github.io/smallvis/package/articles/pacmap2.html#validation).

[@smelser2026]

Multiply both coordinates of every point by ten. You’ve kept all the same neighbors, but
what’s happened to the “normalized” stress? In Figure 1 you can get all six possible rankings
of MDS, t-SNE and a random layout of `iris` just by changing the scale. Smelser and co-workers
minimize stress over the scale factor for each map. They also look at what rescaling does to
t-SNE’s KL divergence. [Preprint](https://arxiv.org/abs/2510.08660).

### Choosing quality measures

[@machado2025]

How dreadful can you make a plot look and still get a good score for
[trustworthiness](#neighborhood-preservation)? Machado and co-workers start with a t-SNE
plot and train a neural network to produce a new map that scores well on an approximation
to trustworthiness. In Figure 4a most of the points have piled up in one corner. The drop
in actual trustworthiness is 0.018.
[Paper and supplement](https://diglib.eg.org/items/ade3539c-d3a4-4cf9-857a-d64c26cf6ac6).

[@bae2025]

One solution is to report several scores. But if they rank the maps in much the same order,
you might be giving the same property several votes. Bae and co-workers rank 300 maps of
each of 96 datasets, cluster the measures by how well their rankings agree and pick one
measure from each cluster. [Preprint](https://arxiv.org/abs/2507.02225).

### How reliable is this group?

[@jeon2022]

Pick a group on the map and look for its members in the input. Are they still together?
Steadiness measures this direction of the comparison. Cohesiveness starts with a group in the
input and asks whether its members stay together on the map. The authors repeatedly sample
groups to measure both kinds of distortion and use the results to locate apparent merges and
splits on the map.

[@jeon2024]

A map gets full marks for separating two classes by color. Did the classes separate that neatly
in the input? Label-Trustworthiness and Label-Continuity compare how well labels form clusters
in both spaces, so a map can lose credit for pulling apart classes that originally overlapped. A good
question to bring to the [single-cell examples](#dont-use-t-sne-or-umap-at-all).

[@ros2026]

What about the empty space *between* the groups? Ros and co-workers use a Delaunay
triangulation of the map. For each triangle, find the same three points in the input and
work out the area of the triangle they form there. The Gap Index compares each triangle’s
share of the total area in the two spaces. In Figure 5b t-SNE has kept all five clusters
separate. Coloring in the triangles shows which gaps have widened and which have narrowed.
[Preprint](https://arxiv.org/abs/2607.28324).

[@quadri2021]

There’s also the matter of how many clusters you can see in the first place. Try counting
them in Figure 1b as Quadri and Rosen change the opacity of the points. You can also change
how distinct the groups look by varying the [point size](visualization.html#cex) in `sneer`.
[Preprint](https://arxiv.org/abs/2007.13872).

### How reliable is this point?

[@johnson2022]

EMBEDR scores each cell’s neighborhood in repeated embeddings, then does the same after
resampling each feature independently. This gives each cell its own comparison with chance. In
some datasets, different parts of the same map favor different perplexities.

[@sun2023]

DynamicViz fits the layout again on bootstrap samples and aligns the results so you can watch
individual points move. A group that looks compact in one run can be surprisingly mobile once
you vary which observations go into it.

[@xia2024]

scDEED compares each cell’s ordered neighborhoods before and after embedding, then repeats the
calculation on permuted data. Count the cells whose agreement is unusually poor and you have a
way to choose between two settings that give equally convincing plots.

[@liu2025]

Hold the rest of the map fixed and ask where one point should go. Sometimes it has two quite
plausible homes. Liu and co-workers’ perturbation score measures how far it moves when you
perturb the input. Their singularity score looks at sensitivity to infinitesimal changes via
the curvature of the loss at that point.

[@vanderhoorn2026]

Why choose just one of those homes? In Figure 1 a street number 1 that a classifier has
mistaken for a 7 ends up among the sevens in a UMAP plot. Van der Hoorn and co-workers split
the corresponding vertex in the neighbor graph so that one copy of the image can appear
among the ones and another among the sevens. Compare the word associations in
[multiple-maps t-SNE](#symmetric-stochastic-neighbor-embedding-ssne).
[Preprint](https://arxiv.org/abs/2605.23540).

[@jung2026]

GhostUMAP2 makes extra copies of a point too, this time to see whether they end up together.
Start the copies within a radius $r$ of the point in the initial layout. After optimizing
UMAP, are they all still within a distance $d$ of it? You can change your mind about $d$
without having to run UMAP again. [Paper](https://idclab.skku.edu/assets/GhostUMAP2.pdf).

[@nylund2026]

If you ran UMAP 1,000 times and got pretty much the same plot each time, would you believe
it? In Figure 2 the median of the aligned maps reproduces the same patches of high and low
density as a single run. The data are a sample from a single three-dimensional Gaussian.
Nylund and co-workers try perturbing the input as well as varying the random seed.

## Scaling up {#miscellany}

### Approximating interactions {#distance-approximations}

Exact t-SNE has two expensive pairwise calculations. In the input space, neighbor search can
restrict the attractive interactions to a sparse graph. In the map, even distant points contribute
repulsion.

[@dong2011]

NN-Descent builds the input graph by testing a simple idea. Two points that share a neighbor
might also be good neighbors for each other. A closer neighbor found in one round supplies
candidates for the next. Smallvis uses NN-Descent for its
[approximate neighbor search](https://jlmelville.github.io/smallvis/package/reference/smallvis.html#arg-nn).

For the repulsion calculation, Barnes–Hut groups distant points in a tree so their combined
force can be approximated in one go. [Rtsne](https://cran.r-project.org/package=Rtsne) wraps the
C++ implementation.

[@vandermaaten2013]

[@yang2013]

[@vandermaaten2014]

Section 4.3 tries using one cell–cell interaction for all the pairs of points in two distant
cells. The catch is that each time you do this, you have to find the points in both cells and
give each its share of the force. In the paper's timing and accuracy comparison, Barnes–Hut
comes out slightly ahead despite doing more force calculations.

[@dehnen2000]

Dehnen's gravity code offers a way around that bookkeeping. Accumulate each mutual interaction
at the two cells, then pass the results down the tree once. This inspired the smallvis mutual
tree, which uses the spread of points in each cell to approximate t-SNE's Cauchy repulsion.
[Smallvis repulsion methods](https://jlmelville.github.io/smallvis/package/reference/smallvis.html#repulsion-methods).

[@dehnen2014]

When is a pair of cells far enough apart? Dehnen estimates the force error from their multipole
moments and uses that estimate to decide which pairs to open. The paper also shows how to share
the traversal among workers. Both are worth a look if you're implementing a mutual tree.

[@vladymyrov2014]

This paper uses the Fast Multipole Method (FMM) and finds it superior to Barnes-Hut when used in
combination with L-BFGS for optimizing elastic embedding.

[@parviainen2016]

[@linderman2019-fft]

FIt-SNE interpolates the repulsive forces on a grid and evaluates the grid convolution with a fast
Fourier transform. For a fixed grid the interpolation work is linear in the number of points. The
transform itself depends on the grid size. [FIt-SNE code](https://github.com/KlugerLab/FIt-SNE).
[Preprint](https://arxiv.org/abs/1712.09005).

[@vanderuit2022]

Van de Ruit, Billeter and Eisemann build one hierarchy over the embedded points and a second
over the locations where they sample the field. Section 3 shows how their GPU implementation
accumulates contributions in the field hierarchy, skipping empty space. At the end, each point
gets its force by interpolation.

[@essmann1995]

Equation 4.9 gets a force from a mesh by differentiating the weights that spread a particle
over nearby grid nodes. The same trick lets us get t-SNE repulsion from one scalar convolution.
There's a [worked example in the gradient guide](gradients.html#mesh-gradient).

[@debodt2018-bh]

The authors compare Barnes–Hut and exact t-SNE by measuring neighbor retrieval over several
datasets. Their results support the usual approximation setting of $\theta=0.5$.

[@chan2018]

A GPU implementation of Barnes–Hut t-SNE. [t-SNE-CUDA
code](https://github.com/CannyLab/tsne-cuda). [Preprint](https://arxiv.org/abs/1807.11824).

[@policar2024-software]

The Python library brings together Barnes–Hut and FFT interpolation, PCA initialization,
multiscale affinities and placement of new points in an existing map. [openTSNE
code](https://github.com/pavlin-policar/openTSNE) · [2019 preprint](https://doi.org/10.1101/731877).

### Splitting near and far interactions

[@springel2005]

[@hardy2009]

[@jiang2025]

These methods use gravity and electrostatics kernels, but offer precedents for dividing the
work when some parts of a map are much denser than others.
Springel's GADGET-2 combines a mesh for long-range gravity with a tree for the short-range
remainder. Hardy, Stone and Schulten make a smooth electrostatic kernel that agrees with the
original beyond a cutoff, so only nearby pairs need a correction. Jiang and Greengard repeat
the split across a hierarchy of length scales. For t-SNE, Hardy's construction suggests a
particularly simple experiment. Smooth the Cauchy kernel inside a chosen radius, do the
convolution on a coarse grid, and add back the difference for pairs inside that radius.

### Other Fast t-SNE Methods

Many of these methods are intended for interactive data analysis.

[@kim2018]

PixelSNE uses the resolution of the display to limit the precision needed in the layout. [PixelSNE
code](https://github.com/awesome-davian/PixelSNE). [Preprint](https://arxiv.org/abs/1611.02568).

[@pezzotti2016]

[@pezzotti2017]

Approximated t-SNE (A-tSNE) uses a forest of randomized k-d trees to find approximate neighbors.
The user can refine the affinities in regions of interest while the layout is running.

[@pezzotti2020]

The GPU evaluates approximate repulsive interactions on a texture. The WebGL implementation lets
the optimization run in a browser. [TensorFlow.js
implementation](https://github.com/tensorflow/tfjs-tsne).
[Preprint](https://arxiv.org/abs/1805.10817).

[@garriga2018]

The [archived bigMap R package](https://cran.r-project.org/package=bigMap) distributes t-SNE
across workers. Its optimization drops early exaggeration and the usual switch in momentum.

Garriga and Bartumeus call one difficulty the “big crowd problem.” The pair probabilities share a
fixed total mass, so their average shrinks as the dataset grows. Another factor in the gradient,
$w_{ij}(\mathbf y_i-\mathbf y_j)$, shrinks for widely separated points as the map expands. They
set the learning rate to $\log(n-1)(Y_{\max}-Y_{\min})/2$, where $n$ is the number of points and
$Y_{\max}-Y_{\min}$ is the current extent of the map. That makes the initialization interesting
too. Starting in a very small cloud would give a very small initial learning rate. Their
implementation spreads the points over a disk of radius one.

[@garriga2024]

The follow-up to bigMap asks how large a chunk of the data each worker needs to see. The
workers run t-SNE briefly on overlapping chunks, pool their coordinates and reshuffle the points.
On a Sierpiński fractal, smaller chunks run faster but lose some of the local structure.

## Costs and divergences {#divergences}

The [ws-SNE paper](#weighted-symmetric-stochastic-neighbor-embedding-ws-sne) also discusses
equivalences between divergences.

[@agrawal2021]

Agrawal, Ali and Boyd describe an embedding by specifying which pairs to score, a penalty for
each pair’s distance on the map, and constraints on the coordinates. For instance, minimizing
squared distances along graph edges would let every point collapse to the same spot. Requiring
centered coordinates with unit covariance gives a spectral embedding.

[@cichocki2010]

Cichocki and Amari relate several families of divergences. The next paper combines the alpha and
beta parameters in a single family, which turns up again in AB-SNE.

[@cichocki2011]

Generalizes divergences (including the Kullback-Leibler divergence used in the SNE family) to
non-normalized weights.

[@bunte2012]

If you like divergences, this paper has you covered. The authors apply Bregman, $f$- and
$\gamma$-divergences to COIL-20 and the Olivetti faces.

[@narayan2015]

Considers using the generalized $\alpha, \beta$-divergence (as discussed in the Cichocki paper
above) as a generalization of t-SNE.

[@im2018]

The experiments compare members of the $f$-divergence family, including the KL and Jensen–Shannon
divergences. KL works well on the clustered examples. Other choices do better on some manifolds
and hierarchies.

The [Theano implementation](https://github.com/jiwoongim/ft-SNE) uses learning-rate and momentum
schedules, and omits early exaggeration. The default momentum switches back to a larger value
after the first 10% of the run.

### Why Do Probability-Based Embeddings Work?

[@lee2011]

[@lee2014]

Lee and Verleysen investigate two properties of probability-based methods. Normalization can make
the similarities insensitive to an additive shift in squared distances. Their other property,
“plasticity,” describes the freedom to change certain distances without paying for it in the
objective.

[@demartines1997]

Curvilinear component analysis (CCA) has two interesting features here. A cutoff can suppress the
contribution of distant pairs to the gradient, and random pairwise updates give it a stochastic
optimizer. Lee and Verleysen single out the first property in their 2014 paper.

[@agrafiotis2002]

Despite its name, stochastic proximity embedding (SPE) is closer to CCA than to SNE. Both work
with pairwise distances, although the conditions under which a pair can stop contributing differ.
The [R implementation of SPE](https://cran.r-project.org/package=spe) is in the CRAN archive.

## Reading and comparing maps

[@jeon2026]

If you used t-SNE to find two groups, would you also use it to judge how far apart they
were? Jeon and co-workers found plenty of examples of t-SNE and UMAP being used to assess
distances between groups. Over 40% of the 136 visual analytics papers they reviewed gave
no explicit reason for the choice of dimensionality reduction method. So they went and
asked researchers how they chose. [Preprint](https://arxiv.org/abs/2506.08725).

### Initialization

[@belkin2003]

Laplacian eigenmaps give a set of coordinates directly from eigenvectors of a neighborhood graph.
This is the spectral layout behind one common way to initialize UMAP, and a useful point of
comparison for [exaggerated t-SNE](#attraction-and-repulsion).

[@gerber2007]

On a long, narrow strip, the first two nontrivial eigenvectors can both describe position along
its length. Points across the width can then start at the same place in a two-dimensional map.
Gerber and co-workers call these repeated eigendirections and fit one coordinate at a time.

[@goldberg2008]

Goldberg and co-workers show how the normalization constraints in Laplacian eigenmaps, LLE and
related methods can favor such a collapsed solution even on a rectangle. The
[smallvis spectral notes](https://jlmelville.github.io/smallvis/package/articles/spectral.html#repeated-eigendirections-and-other-problems)
illustrate why two distinct eigenvectors can still tell you about only one direction.

[@coifman2006]

Diffusion maps turn a walk on the neighbor graph into coordinates. There's a detail worth
checking if you implement the density correction. Once you reweight the affinity matrix, you
have to calculate its row sums again to get the transition probabilities. The
[smallvis spectral article](https://jlmelville.github.io/smallvis/package/articles/spectral.html#anisotropic-diffusion)
works through both sets of degrees.

[@berry2016]

A single Gaussian bandwidth can leave points in a sparsely sampled region with very few
neighbors. Berry and Harlim let the bandwidth grow where the data thin out. They work out how
that choice changes both the limiting diffusion operator and the error in estimating it from a
finite sample.

[@cheng2024]

Cheng, Tan and Wu take each point's distance to its $k$th neighbor as its local scale.
Even the choice of how to combine the scales at the two ends of an edge affects the convergence
rate of the graph Laplacian. The paper works out when a smooth choice helps.
[Journal version](https://doi.org/10.1016/j.acha.2026.101919).

[@kobak2019]

Lots to mull over in this paper, but the starting positions are particularly interesting. The
authors scale the first two principal components to give t-SNE a small, deterministic initial
layout that carries some large-scale structure into the optimization.
[Preprint](https://doi.org/10.1101/453449).

[@becht2019]

Becht and co-workers compare t-SNE and UMAP on single-cell data. Among the advantages they report
for UMAP is better preservation of global structure.

[@kobak2021]

Kobak and Linderman repeat the comparison with matched starting coordinates. In their experiments,
much of the apparent difference in global structure follows the initialization.
[Preprint](https://doi.org/10.1101/2019.12.19.877522).

### Adding New Points

[@policar2023]

Placing new points in a fixed t-SNE map is also discussed in *The art of using t-SNE for
single-cell transcriptomics*. Here the reference map lets the authors compare samples from
different sources despite batch effects. [Preprint](https://doi.org/10.1101/671404).

[@huang2024]

A neural network gives you a map for new points, but what does it cost in the original layout?
Huang and co-workers trace some of the lost local detail to pairs that the network fails to
push apart. ParamRepulsor deliberately picks difficult negative pairs and gives nearby ones a
stronger push.

### Mapping batches together

[@akhmetova2026]

Two batches of cells can measure the same biological variation and still make poor neighbors
for one another. OT-tSNE uses entropic optimal transport to distribute the cross-batch affinity
across both samples before fitting a joint map. The synthetic examples show how nearest-neighbor
matching can go wrong even when the batch effect is orthogonal to the signal.

### Defining Neighbors

[@zelnikmanor2004]

Zelnik-Manor and Perona give each point a local scale, its distance to its $k$th neighbor, and
divide the squared distance between two points by the product of their scales. PaCMAP uses this
rule to rank candidate neighbors, taking each point’s scale from the mean distance to its fourth,
fifth and sixth neighbors.

[@radovanovic2010]

Every point chooses 15 neighbors, but how often does it get chosen? Radovanović and co-workers
count how many lists each point appears in and show why a few points can become hubs in high
dimensions. In the smallvis experiment on 20 Newsgroups, one document appears in 71% of all
15-neighbor lists.

[@schnitzer2012]

Schnitzer and co-workers test how much local and global distance scaling reduce hubness. On
20 Newsgroups, ranking neighbors with PaCMAP’s local scaling brings the maximum down to 9%.
[Smallvis hubness table](https://jlmelville.github.io/smallvis/package/articles/pacmap.html#hubness).
[Do Hubs Hurt?](https://jlmelville.github.io/drnb/articles/do-hubs-hurt.html) tries a related
experiment on `macosko2015`. Choosing neighbors after PCA and then measuring their distances in
the original space was enough to recover the appearance of the map made with PCA.

[@dalmia2021]

A mutual nearest-neighbor graph keeps an edge only when the two points choose each other. That can
split the graph into disconnected pieces. Dalmia and Sia use edges from a minimum spanning tree to
reconnect them before running UMAP. I wonder whether this would also be useful for spectral
initialization.

[@wangberg2022]

SASNE first calculates biharmonic distances on a neighborhood graph, then uses them as input
to t-SNE. The authors find that large perplexities improve distance-rank preservation in their
examples and use 90% of the number of points as their default.

[@saidi2026]

Like [Isomap](#metric-multi-dimensional-scaling-mds), EmbedOR uses shortest paths on a
neighbor graph. Saidi and co-workers use Ollivier–Ricci curvature to make it expensive to
take a shortcut across an edge bridging two groups. You can also draw the pairs that are
close by this distance on an existing t-SNE plot to see where it might have split a group.
[Preprint](https://arxiv.org/abs/2509.03703).

[@sidartaoliveira2026]

TopoMetry chooses neighbors twice. The first graph supplies spectral coordinates for the cells.
The authors then find neighbors in those coordinates and use the new graph to lay out the map.
That intermediate space can have many more than two dimensions, so a cell can change neighbors
before the two-dimensional layout even begins.

[@wang2025]

LocalMAP lets the partially fitted map revise the PaCMAP graph. It reduces the pull of neighbor
pairs that have ended up far apart and looks for fresh repulsive pairs among points that ended
up close. The cluster plots show why it can be worth revisiting even a carefully constructed
input graph.

### Interpreting single-cell maps {#dont-use-t-sne-or-umap-at-all}

[@amir2013]

viSNE is an early example of using t-SNE on single-cell cytometry data. The authors overlay
individual marker measurements on the same map to see which measurements distinguish nearby cell
populations.

[@chari2023]

Chari and Pachter fit single-cell data to the outline of an elephant and ask which quality
measures can tell the elephant from a t-SNE plot. The [2021 preprint by Chari, Banerjee and
Pachter](https://www.biorxiv.org/content/10.1101/2021.08.25.457696v1) also explores a
semi-supervised autoencoder with a larger output dimension.

The preprint prompted a lively discussion. [Authors’
thread](https://twitter.com/lpachter/status/1431325969411821572) · [Pavlin Poličar’s
response](https://twitter.com/pavlinpolicar/status/1441061149118644226) · [Dmitry Kobak’s
response](https://twitter.com/hippopedoid/status/1437421945956470785) and
[follow-up](https://twitter.com/hippopedoid/status/1441029520237158407).

[@lause2024]

Lause, Berens and Kobak take the elephant seriously enough to measure it again. Pairwise
distance correlations give the elephant and the ordinary maps similar marks. On neighbor recall
and the fraction of 2D neighbors of the same cell type, t-SNE and UMAP come out ahead. The
papers make a useful pair to read with your own evaluation metric in mind.

[@ma2026]

A continuous path of cell states can break into islands at small perplexities. NESS compares
neighborhoods across embeddings made with different random initializations of the same data.
It uses their agreement to choose a neighborhood size and construct a refined embedding. The
differentiation examples show what is at stake if you want to follow a transition through a map.

### Mapping a literature

[@gonzalezmarquez2022]

How many of an abstract's nearest neighbors survive the trip from words to a point on a map?
The authors follow 19 million biomedical papers through TF-IDF, truncated SVD and t-SNE. The
map picks out recognizable fields even after many individual papers have lost their neighbors.

[@gonzalezmarquez2024]

The follow-up embeds 21 million abstracts with PubMedBERT and t-SNE. On the [interactive
map](https://static.nomic.ai/pubmed.html) you can search for a paper you know and see which
field you land in. The paper follows the growth of COVID-19 research across specialties, so you
can see what a publication date adds to a map built from words.

### Web Pages

[@olah2014]

Several ways to map the same set of handwritten digits, which makes it easier to see what changes
with the method.

[@wattenberg2016]

Interactive examples show how perplexity and optimization time change what you see, even when you
know exactly how the input data were generated.

[Documentation index](index.html) · [Previous page: Visualization](visualization.html)
