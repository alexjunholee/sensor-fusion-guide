# Ch.9 — Place Recognition

Even tightly coupled multi-sensor odometry accumulates trajectory drift over long runs wherever absolute references such as GNSS are absent (→ Chapter 8). Correcting that accumulated drift requires the robot to recognize previously visited locations. **Place recognition** identifies these revisit candidates, which then pass through geometric verification to provide constraints for loop closure (→ Chapter 10).

> Place recognition asks whether the robot has seen the current location before.
> It generates loop closure candidates and also supports multi-session SLAM (merging maps built across separate runs) and relocalization.

---

## 9.1 Problem Definition

### 9.1.1 Place Recognition vs Loop Closure Detection

**Place Recognition (PR)** is a standalone retrieval problem: given a current sensor observation, which entry in a database depicts the same physical place? It can be posed and evaluated independently of any SLAM graph or trajectory estimator.

**Loop Closure Detection**, by contrast, operates inside a SLAM pipeline to verify whether the robot has actually returned to a previously visited location. Place recognition retrieves visually or geometrically similar candidate frames, and the loop closure pipeline applies geometric verification so that only matches passing that check are admitted into the pose graph.

```
Loop Closure Detection Pipeline:
┌─────────────┐    ┌────────────────┐    ┌───────────────────┐    ┌─────────────┐
│  Current    │───→│ Place          │───→│ Geometric         │───→│ Pose Graph  │
│  observation│    │ Recognition    │    │ Verification      │    │ Update      │
│  (query)    │    │ (candidate     │    │ (geometric        │    │ (optimize)  │
│             │    │  retrieval)    │    │  verification)    │    │             │
└─────────────┘    └────────────────┘    └───────────────────┘    └─────────────┘
```

Search complexity must also be accounted for. Comparing a query's global descriptor against all $N$ past frames (exact search) costs $O(N)$ per query and $O(N^2)$ across an entire sequence. To keep real-time SLAM from stalling as trajectories grow, systems use inverted indexes, trees, or approximate nearest neighbor (ANN) indexes to reduce average query cost. The actual speedup depends on the descriptor distribution and the recall loss the system can tolerate.

### 9.1.2 Retrieval Pipeline

Most place recognition systems follow the standard information retrieval workflow: compressing high-dimensional sensor observations into fixed-length vectors, indexing them, retrieving the closest candidates at query time, and passing them to geometric verification.

1. **Encoding**: Convert each observation (image, point cloud, or both) into a fixed-length **global descriptor** summarizing the entire observation.
2. **Indexing**: Register all database descriptors in a fast search index such as a kd-tree or FAISS.
3. **Retrieval**: Retrieve the top-$k$ database descriptors closest to the query descriptor in distance.
4. **Re-ranking & Verification**: Apply geometric verification to the retrieved candidates to filter out false matches that merely look similar and confirm the final match.

At the core of the retrieval step is nearest-neighbor search across the database $\mathcal{D}$:

$$
q^* = \arg\min_{q \in \mathcal{D}} d(\mathbf{f}(\text{query}), \mathbf{f}(q))
$$

Here $\mathbf{f}(\cdot)$ maps an observation to its global descriptor vector, and $d(\cdot, \cdot)$ measures descriptor distance (typically L2 or cosine distance).

### 9.1.3 Evaluation Metrics

Evaluating a place recognition method requires balancing retrieval accuracy against false-positive cost, so three criteria are commonly tracked.

**Recall@N**: The fraction of queries whose top-$N$ closest candidates in descriptor space include at least one true match. It is a standard metric reported across VPR papers such as NetVLAD, AnyLoc, and SALAD.

$$
\text{Recall@N} = \frac{|\{q : \text{top-}N \text{ candidates contain the correct match for query } q\}|}{|\text{total queries}|}
$$

Here **Recall@1** measures the fraction of queries where the very first retrieved candidate is correct. However, a SLAM system passes top-$k$ candidates to geometric verification within its latency and false-positive budget, so Recall@$k$, precision-recall curves, and query latency should all be evaluated together.

**Precision-Recall Curve**: Plots the precision-recall trade-off as the descriptor similarity threshold varies. Unlike general image search, in SLAM a single accepted false-positive loop closure can severely distort the entire pose graph, making threshold selection that preserves high precision critical even at some cost to recall.

**Ground Truth Definition**: The criterion for whether two frames depict the "same place" is not fixed; each dataset's annotation protocol sets it based on spatial distance, field-of-view overlap, or pose difference. Some outdoor VPR benchmarks use a 25 m GPS radius as the positive threshold, but applying that value directly to smaller-scale datasets such as indoor rooms or narrow alleys skews evaluation. In the code below, `threshold_m=25.0` is likewise an illustrative value to demonstrate how the calculation works.

```python
import numpy as np
from scipy.spatial.distance import cdist

def compute_recall_at_n(query_descriptors, db_descriptors, 
                         query_positions, db_positions,
                         n_values=[1, 5, 10], threshold_m=25.0):
    """
    Compute Recall@N.
    
    query_descriptors: (Q, D) — query descriptors
    db_descriptors: (M, D) — database descriptors
    query_positions: (Q, 2 or 3) — GPS/GT positions of queries
    db_positions: (M, 2 or 3) — GPS/GT positions of database entries
    n_values: N values for Recall@N
    threshold_m: distance threshold (meters) to count as the same place
    """
    # Descriptor similarity matrix (L2 distance)
    desc_dists = cdist(query_descriptors, db_descriptors, metric='euclidean')
    
    # True distance matrix
    geo_dists = cdist(query_positions, db_positions, metric='euclidean')
    
    recalls = {}
    for n in n_values:
        correct = 0
        for q in range(len(query_descriptors)):
            # Top-N indices by descriptor distance
            top_n_indices = np.argsort(desc_dists[q])[:n]
            
            # Correct if any of the top-N is within the geographic threshold
            min_geo_dist = geo_dists[q, top_n_indices].min()
            if min_geo_dist < threshold_m:
                correct += 1
        
        recalls[f"Recall@{n}"] = correct / len(query_descriptors)
    
    return recalls
```

Running this function returns a dictionary of Recall@N values for each $N$, showing how recall rises as the candidate pool widens. In real systems, this retrieval pipeline is adapted to the physical characteristics of camera imagery and LiDAR scans.

---

## 9.2 Visual Place Recognition (VPR)

Visual Place Recognition (VPR) identifies places from a single camera image or a sequence of images. The field has progressed from local-feature frequency histograms (BoW) to cluster-residual aggregation (VLAD), differentiable end-to-end learning (NetVLAD), and more recently large-scale pre-trained vision foundation models.

### 9.2.1 Classical Method: Bag of Words (BoW)

An early breakthrough in VPR came from adapting text-retrieval techniques to images in **[Video Google (Sivic & Zisserman, 2003)](https://www.robots.ox.ac.uk/~vgg/publications/2003/Sivic03/)**, using a Bag of Visual Words model. Just as documents can be summarized by word counts, images are converted into frequency vectors of "visual words" for fast comparison. The pipeline has five steps:

1. **Visual Vocabulary Construction**: Local features (such as SIFT or ORB) are extracted from a large image set and clustered via k-means in descriptor space into $K$ clusters. Each cluster center serves as a "visual word."
2. **Image Representation**: Each local feature in an incoming image is hard-assigned to its nearest visual word, and word counts are accumulated into a $K$-dimensional histogram.
3. **TF-IDF Weighting**: Using raw counts alone lets common textures such as foliage or asphalt dominate the score. To prevent this, counts are weighted using TF-IDF (Term Frequency – Inverse Document Frequency) from text retrieval:

$$
w_{i,d} = \underbrace{\frac{n_{i,d}}{n_d}}_{\text{TF}} \cdot \underbrace{\log \frac{N}{N_i}}_{\text{IDF}}
$$

Here $n_{i,d}$ is the number of times visual word $i$ appears in image $d$, $n_d$ is the total number of visual words in image $d$, $N$ is the total number of database images, and $N_i$ is the number of images containing visual word $i$. The TF term emphasizes words frequent in the current image, while the IDF term assigns higher weight to words rare across the database as more discriminative cues.

4. **Inverted Index**: Each visual word stores a list of image IDs in which it appears. At query time, instead of scanning the entire database, only candidate images sharing at least one query word are inspected.
5. **Similarity Ranking**: Candidates are ranked by cosine similarity between their TF-IDF vectors and the query vector:

$$
\text{sim}(\mathbf{v}_q, \mathbf{v}_d) = \frac{\mathbf{v}_q \cdot \mathbf{v}_d}{\|\mathbf{v}_q\| \cdot \|\mathbf{v}_d\|}
$$

A widely used implementation in real-time SLAM systems is **DBoW2**. To search large vocabularies quickly, DBoW2 uses a hierarchical k-means tree, and both the ORB-SLAM series and VINS-Mono adopt it for loop-candidate retrieval. The `SimpleBoW` class below distills how a flat vocabulary, inverted index, and dynamic IDF updates work together:

```python
import numpy as np
from collections import defaultdict

class SimpleBoW:
    """
    Simplified implementation of Bag of Visual Words.
    """
    def __init__(self, vocabulary):
        """
        vocabulary: (K, D) — descriptors of K visual words (k-means centers)
        """
        self.vocabulary = vocabulary  # (K, D)
        self.K = len(vocabulary)
        self.inverted_index = defaultdict(list)  # word_id -> [(img_id, tf)]
        self.idf = np.ones(self.K)
        self.N = 0  # number of images in the database
        self.db_words = {}  # img_id -> word_ids. TF-IDF vectors are recomputed at query time with the current IDF
    
    def quantize(self, descriptors):
        """Quantize local descriptors to the nearest visual word."""
        # (N_desc, D) vs (K, D) → (N_desc, K) distance matrix
        dists = np.linalg.norm(
            descriptors[:, None, :] - self.vocabulary[None, :, :], axis=2
        )
        word_ids = np.argmin(dists, axis=1)
        return word_ids
    
    def compute_bow_vector(self, descriptors):
        """Compute the image's BoW vector (with TF-IDF weighting)."""
        return self.bow_from_words(self.quantize(descriptors))
    
    def bow_from_words(self, word_ids):
        """Compute the TF-IDF vector from a list of quantized words using the current IDF."""
        
        # Term Frequency
        tf = np.zeros(self.K)
        for w in word_ids:
            tf[w] += 1
        tf /= len(word_ids)  # normalize
        
        # TF-IDF
        tfidf = tf * self.idf
        
        # L2 normalization
        norm = np.linalg.norm(tfidf)
        if norm > 0:
            tfidf /= norm
        
        return tfidf
    
    def add_to_database(self, img_id, descriptors):
        """Add an image to the database."""
        word_ids = self.quantize(descriptors)
        self.db_words[img_id] = word_ids   # store only the words, not the vector
        self.N += 1
        
        # Update inverted index
        unique_words = np.unique(word_ids)
        for w in unique_words:
            self.inverted_index[w].append(img_id)
        
        # Recompute IDF
        for w in range(self.K):
            n_w = len(set(self.inverted_index[w]))  # number of images containing this word
            self.idf[w] = np.log(self.N / (n_w + 1e-6))
    
    def query(self, descriptors, top_k=5):
        """Retrieve the database images most similar to the query image."""
        q_vector = self.compute_bow_vector(descriptors)
        
        # Narrow candidates with the inverted index: only images sharing at least one query word
        candidates = set()
        for w in np.unique(self.quantize(descriptors)):
            candidates.update(self.inverted_index[w])
        
        scores = {}
        for img_id in candidates:
            db_vector = self.bow_from_words(self.db_words[img_id])   # computed with the current IDF
            scores[img_id] = np.dot(q_vector, db_vector)
        
        # Sort by similarity
        sorted_results = sorted(scores.items(), key=lambda x: x[1], reverse=True)
        return sorted_results[:top_k]
```

Although BoW is fast and straightforward to implement, quantizing similar features into integer word IDs loses substantial fine-grained information from the original descriptors. Its tolerance to illumination and viewpoint changes is also bounded by the underlying local features (such as SIFT or ORB), and retrieval quality is sensitive to the choice of vocabulary size $K$.

### 9.2.2 VLAD and Fisher Vector

To recover the descriptor detail lost to quantization, residual aggregation methods accumulate **residuals** relative to cluster centers instead of merely counting how often each visual word occurs.

In **[VLAD (Vector of Locally Aggregated Descriptors, Jégou et al., 2010)](https://doi.org/10.1109/CVPR.2010.5540039)**, each cluster $k$ sums the difference vectors between its assigned features and the cluster center $\mathbf{c}_k$:

$$
\mathbf{V}_k = \sum_{i: \text{NN}(\mathbf{x}_i) = k} (\mathbf{x}_i - \mathbf{c}_k)
$$

Concatenating all $D$-dimensional cluster residual vectors $\mathbf{V}_k$ yields the full VLAD descriptor $\mathbf{V} = [\mathbf{V}_1^T, \mathbf{V}_2^T, \ldots, \mathbf{V}_K^T]^T$ of dimension $K \times D$. Even when word frequencies match, differences in how features are distributed around a center produce different residual sums, preserving far richer cues than BoW.

Its counterpart **Fisher Vector** models visual words with a Gaussian Mixture Model (GMM) instead of fixed centers. It records first- and second-order statistics for each Gaussian component normalized by the square root of the Fisher Information Matrix, doubling dimensionality to $2KD$.

Which method retrieves better depends on the evaluation metric, dataset, and normalization settings. [Jégou et al. (2010)](https://inria.hal.science/inria-00548637/document) interpreted VLAD as a simplified form of Fisher Vector and compared VLAD against mean-only Fisher Vector at equal dimensionality in Table 1. On Holidays mAP, the two were virtually identical at 2,048 dimensions (0.496 vs 0.497), while at 8,192 dimensions VLAD (0.526) outperformed Fisher Vector (0.495).

### 9.2.3 NetVLAD: The Baseline for Learning-Based VPR

While VLAD aggregates residuals effectively, it remained a hand-crafted pipeline built around separately trained k-means centers. **[NetVLAD (Arandjelović et al., 2016)](https://arxiv.org/abs/1511.07247)** redesigned VLAD aggregation as a **differentiable CNN layer**, allowing the entire network from feature extraction through aggregation to be trained end-to-end for place recognition.

The obstacle was that classical VLAD's hard assignment (1 if $\text{NN}(\mathbf{x}_i) = k$, else 0) is a step function and therefore non-differentiable. NetVLAD replaces it with a smooth softmax **Soft Assignment** to enable backpropagation:

$$
\bar{a}_k(\mathbf{x}_i) = \frac{e^{\mathbf{w}_k^T \mathbf{x}_i + b_k}}{\sum_{k'} e^{\mathbf{w}_{k'}^T \mathbf{x}_i + b_{k'}}}
$$

Expanding VLAD's Euclidean distance weighting $e^{-\alpha\|\mathbf{x}_i - \mathbf{c}_k\|^2}$ and canceling common terms produces a linear form with $\mathbf{w}_k = 2\alpha\mathbf{c}_k$ and $b_k = -\alpha\|\mathbf{c}_k\|^2$. NetVLAD decouples $\mathbf{w}_k$, $b_k$, and the cluster centers $\mathbf{c}_k$ as independent learnable parameters so cluster assignments adapt directly for place discrimination.

Once the soft weights are computed, the weighted residuals are summed into a differentiable matrix output:

$$
\mathbf{V}(j, k) = \sum_{i=1}^{N} \bar{a}_k(\mathbf{x}_i) (x_i(j) - c_k(j))
$$

Intra-normalizing each column of this $D \times K$ matrix, flattening it into a 1D vector, and applying L2 normalization produces the final global descriptor.

For training, NetVLAD used Google Street View Time Machine imagery spanning multiple years of the same streets, adopting **weakly supervised** learning because only GPS coordinates are available. Nearby GPS positions do not guarantee overlapping views, since cameras at the same spot may face opposite directions. Geographically proximate frames are therefore grouped as potential positives, and the frame closest in feature space is chosen as $p^+$. Conversely, distant frames that still look confusingly similar serve as hard negatives $p^-$, and a triplet ranking loss pushes them apart:

$$
\mathcal{L} = \sum_{(q, p^+, p^-)} \max\left(0, m + d(\mathbf{f}(q), \mathbf{f}(p^+)) - d(\mathbf{f}(q), \mathbf{f}(p^-))\right)
$$

Here $m$ is the minimum distance margin enforced between positive and negative pairs. According to the paper, AlexNet+NetVLAD trained this way reached 81.0% Recall@1 on Pitts250k-test, a 47% relative improvement over off-the-shelf AlexNet+VLAD (55.0%), while the best VGG-16 results were reported only in plots.

### 9.2.4 AnyLoc: Foundation-Model-Based Universal VPR

After NetVLAD, VPR research largely pursued stronger losses and backbones trained on dedicated place recognition datasets. **[AnyLoc (Keetha et al., RA-L 2024)](https://arxiv.org/abs/2308.00688)** took the opposite approach, asking whether representations extracted from a large self-supervised foundation model (DINOv2) can recognize places across diverse environments without any VPR-specific training.

The AnyLoc pipeline has three steps:

1. **DINOv2 Feature Extraction**: Extract the attention module's value facet from layer 31 of DINOv2 ViT-G/14 as **dense patch features**. Preserving per-patch spatial features rather than collapsing an image into a single global CLS token is central to the design, and the authors report that dense features performed better on average across their evaluated datasets. However, the optimal layer, facet, and performance gap vary by backbone and dataset.
2. **VLAD Aggregation**: Cluster the extracted patch features with k-means to build a visual vocabulary, then form a global descriptor using unsupervised hard-assignment VLAD.
3. **Domain-Specific Vocabularies**: Projecting patch-derived descriptors with PCA revealed clear clusters across environment types (Urban, Indoor, Aerial, SubT, Degraded, and Underwater). AnyLoc therefore builds a separate visual vocabulary per domain rather than a single global one, so deploying into a new domain requires verifying which vocabulary fits best.

The underlying [DINOv2 (Oquab et al., 2023)](https://arxiv.org/abs/2304.07193) encoder was self-supervised on 142 million curated images (LVD-142M). Although these features held up well across varied benchmarks without ever seeing place recognition labels, they can still confuse locations under repetitive building facades, extreme viewpoint shifts, or unfamiliar sensor domains outside the training distribution.

On the authors' selected benchmarks, AnyLoc reported the following Recall@1 improvements over specialized VPR baselines (MixVPR and CosPlace):
- Day-night changes: 5% / 11%
- Seasonal changes: 9% / 8%
- Long-term revisits (e.g., 1-year and 5-year gaps): 21% / 28%
- Opposing viewpoints: 21% / 30%
- Extreme viewpoint shifts (90° and 180°): 39% / 49%
- Overall including unstructured environments: up to 4× over existing baselines

Robustness is also preserved when compressing the high-dimensional VLAD vector for deployment: the paper reports that reducing 49K dimensions down to 512 dimensions via PCA-whitening maintained comparable performance. The script below sketches this workflow conceptually; note that `get_intermediate_layers` is a simplified stand-in that returns block output tokens, whereas extracting the value facet from a specific attention layer requires registering a PyTorch forward hook.

```python
import numpy as np

def anyloc_pipeline(images, dino_model, n_clusters=64, desc_dim=512):
    """
    Conceptual implementation of the AnyLoc pipeline.
    
    1. Extract dense features from DINOv2
    2. Build a visual vocabulary with k-means
    3. VLAD aggregation
    4. PCA dimensionality reduction
    """
    # Step 1: Dense feature extraction (ViT patch tokens)
    all_patch_features = []
    image_patch_features = []
    
    for img in images:
        # DINOv2 forward: patch tokens of shape (1, N_patches, D_feat)
        patch_tokens = dino_model.get_intermediate_layers(img, n=1)[0]
        # These are the output tokens of the last block. Using the value facet
        # of a specific layer — AnyLoc's key finding — requires hooking the
        # attention module.
        image_patch_features.append(patch_tokens)
        all_patch_features.append(patch_tokens)
    
    # Step 2: Build k-means visual vocabulary
    all_features = np.concatenate([p.reshape(-1, p.shape[-1]) for p in all_patch_features], axis=0)  # (N_total_patches, D_feat)
    from sklearn.cluster import KMeans
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    kmeans.fit(all_features)
    centers = kmeans.cluster_centers_  # (K, D_feat)
    
    # Step 3: Compute VLAD descriptor for each image
    vlad_descriptors = []
    D_feat = centers.shape[1]
    
    for patches in image_patch_features:
        # Hard assignment
        patches = patches.reshape(-1, patches.shape[-1])   # (1, N, D) → (N, D)
        assignments = kmeans.predict(patches)  # (N_patches,)
        
        # VLAD: sum residuals for each cluster
        vlad = np.zeros((n_clusters, D_feat))
        for i, patch_feat in enumerate(patches):
            k = assignments[i]
            vlad[k] += patch_feat - centers[k]
        
        # Intra-normalization (normalize each cluster vector individually)
        for k in range(n_clusters):
            norm = np.linalg.norm(vlad[k])
            if norm > 0:
                vlad[k] /= norm
        
        # Flatten + L2 normalization
        vlad_flat = vlad.flatten()
        vlad_flat /= (np.linalg.norm(vlad_flat) + 1e-10)
        
        vlad_descriptors.append(vlad_flat)
    
    vlad_descriptors = np.array(vlad_descriptors)
    
    # Step 4: PCA dimensionality reduction
    from sklearn.decomposition import PCA
    pca = PCA(n_components=desc_dim, whiten=True)
    reduced_descriptors = pca.fit_transform(vlad_descriptors)
    
    # Final L2 normalization
    norms = np.linalg.norm(reduced_descriptors, axis=1, keepdims=True)
    reduced_descriptors /= (norms + 1e-10)
    
    return reduced_descriptors  # (N_images, desc_dim)
```

### 9.2.5 EigenPlaces

Another line of learned VPR is **[CosPlace (Berton et al., 2022)](https://arxiv.org/abs/2204.02287)** and its successor **[EigenPlaces (Berton et al., 2023)](https://arxiv.org/abs/2308.10832)**. Rather than relying on costly triplet loss and hard-negative mining on large datasets, CosPlace simplifies training into a classification problem over grid-based place cells.

Building on this design, EigenPlaces structures its training classes geometrically to make learned descriptors invariant across large viewpoint changes. It runs PCA on the training camera positions within each place cell, instead of in descriptor space, to find a first principal component that generally follows the road direction. It then defines classes from multiple viewpoints aimed at focal points perpendicular to that axis (looking toward roadside facades). For forward-facing datasets, it also adds a frontal class aimed along the road axis.

### 9.2.6 Expanding the Use of Foundation Models

Since AnyLoc, several vision and multimodal foundation models have been adopted for VPR:

- **CLIP**: Jointly trained on text and images in a shared embedding space, CLIP enables semantic place retrieval from natural-language descriptions such as "city street" or "forest trail." However, in AnyLoc's comparison across foundation models under the authors' tested configurations and datasets, DINOv2 features achieved stronger place discrimination.
- **SAM (Segment Anything)**: [SegVLAD (Garg et al., ECCV 2024)](https://arxiv.org/abs/2409.18049) decomposes images into semantic segments with SAM and groups neighboring segments into SuperSegments. It then applies DINOv2 features and VLAD to each SuperSegment so places are matched at the region level rather than over the whole image.
- **DINOv2 + Learned Aggregation**: Rather than feeding pre-trained features into unsupervised VLAD, a growing line of work lightly trains only the aggregation head for VPR. SALAD (§9.7.4), discussed later, reformulates NetVLAD assignment as optimal transport. SelaVPR (Lu et al., ICLR 2024) adapts pre-trained models directly to the VPR task to improve accuracy.

### 9.2.7 SeqSLAM and Sequence Matching

Even with expressive descriptors, single images remain indistinguishable in some settings, such as identical suburban blocks or corridors, or across severe day-night transitions. **[SeqSLAM (Milford & Wyeth, 2012)](https://doi.org/10.1109/ICRA.2012.6224623)** overcomes this limitation using the ordering of **continuous image sequences** rather than isolated frames.

Although a single view can be ambiguous, a sequence such as "left turn → park → crosswalk" is distinctive. SeqSLAM first reduces each frame to a simple low-dimensional vector (such as normalized low-resolution patches) and builds a pairwise distance matrix between the query sequence and the database. It then searches this matrix for diagonal paths with the smallest cumulative cost within velocity-constrained slope limits:

$$
S_{\text{seq}}(q_s, d_s) = \min_{\text{path}} \sum_{i=0}^{L-1} d(\mathbf{f}(q_{s+i}), \mathbf{f}(d_{s+\delta(i)}))
$$

Here $L$ is the sequence length and $\delta(i)$ parameterizes the path offset to absorb speed differences between runs. Because the ordering of visited places remains unchanged even when day turns to night or summer turns to winter, SeqSLAM achieves strong robustness. Later work, SeqNet (Garg & Milford, RA-L 2021), extends this idea by encoding an entire sequence into a single learned descriptor.

---

## 9.3 LiDAR Place Recognition

While camera-based place recognition offers rich appearance cues, its performance degrades sharply in darkness or severe backlighting. By contrast, 3D LiDAR emits its own laser pulses to measure 3D geometry directly and is largely unaffected by ambient lighting. However, it still faces challenges when seasonal foliage changes vegetation volume or when viewpoint and occlusion patterns shift significantly.

### 9.3.1 Handcrafted Method: Scan Context

Among non-learned methods, **[Scan Context (Kim & Kim, 2018)](https://doi.org/10.1109/IROS.2018.8593953)** is widely used in practical LiDAR SLAM systems. It compresses a complex 3D point cloud into a single 2D matrix that preserves spatial layout as a global descriptor and integrates into LiDAR SLAM pipelines without training. Note that the public LIO-SAM repository defaults to radius search with ICP verification, while Scan Context integration is distributed in separate repositories such as SC-LIO-SAM.

Constructing the Scan Context matrix takes three steps:

1. **Polar Grid Partitioning**: Divide the sensor-centered 2D horizontal plane into $N_s$ azimuthal sectors and $N_r$ radial rings to form an $N_s \times N_r$ polar grid (the original paper uses $60 \times 20$).
2. **Maximum Height Encoding**: Record the maximum $z$-coordinate of points falling into each grid bin as its representative value, preserving the silhouette of tall permanent structures such as building facades, trees, and utility poles:

$$
\mathbf{SC}(i, j) = \max_{p \in \text{bin}(i,j)} z(p)
$$

3. **Sensor-Centered (Egocentric) Representation**: Because the grid is defined in the sensor frame, revisiting the same place with a different heading (yaw) circularly shifts the matrix along the sector axis. Comparing two scans therefore involves shifting the sector axis step by step to find the best rotational alignment. When revisiting in the opposite direction, however, yaw rotation is accompanied by a lateral lane offset and altered occlusions; the original paper handles this with root shifting augmentation.

Exhaustively rotating and comparing every Scan Context matrix slows down retrieval as the database grows. Search therefore runs in two stages (Ring Key → Sector Key). First, averaging along the sector axis for each ring (column) produces an $N_r$-dimensional vector $\mathbf{k}_r = [\bar{h}_1, \bar{h}_2, \ldots, \bar{h}_{N_r}]$, called the **Ring Key**. Because sector averaging makes the Ring Key invariant to robot yaw, a kd-tree quickly filters out promising candidates.

Next, matching **Sector Keys** (ring-axis averages per sector) estimates a coarse rotational shift, and full per-sector cosine-distance scoring evaluates only shifts around that offset. To illustrate the full definition clearly, the equation and code below sweep all sectors:

$$
d(\mathbf{SC}_q, \mathbf{SC}_d) = \min_{s \in [0, N_s)} \frac{1}{N_s}\sum_{i=1}^{N_s}\left(1 - \frac{\mathbf{c}^q_i \cdot \mathbf{c}^d_{i+s}}{\|\mathbf{c}^q_i\|\,\|\mathbf{c}^d_{i+s}\|}\right)
$$

The reference class below implements polar max-height binning alongside two-stage Ring Key filtering and circular row-shift scoring:

```python
import numpy as np

class ScanContext:
    """
    Scan Context descriptor generation and matching.
    """
    def __init__(self, n_sectors=60, n_rings=20, max_range=80.0):
        self.n_sectors = n_sectors
        self.n_rings = n_rings
        self.max_range = max_range
        self.database = []
        self.ring_keys = []
    
    def make_scan_context(self, point_cloud):
        """
        3D point cloud → Scan Context matrix.
        
        point_cloud: (N, 3) — x, y, z coordinates
        """
        sc = np.zeros((self.n_sectors, self.n_rings))
        
        # Polar conversion
        x, y, z = point_cloud[:, 0], point_cloud[:, 1], point_cloud[:, 2]
        ranges = np.sqrt(x**2 + y**2)
        angles = np.arctan2(y, x)  # [-pi, pi]
        angles = (angles + np.pi) / (2 * np.pi)  # normalize to [0, 1]
        
        # Remove out-of-range points
        valid = ranges < self.max_range
        ranges, angles, z = ranges[valid], angles[valid], z[valid]
        
        # Compute bin indices
        sector_idx = np.clip((angles * self.n_sectors).astype(int), 0, self.n_sectors - 1)
        ring_idx = np.clip((ranges / self.max_range * self.n_rings).astype(int), 0, self.n_rings - 1)
        
        # Max height per bin
        for i in range(len(z)):
            si, ri = sector_idx[i], ring_idx[i]
            sc[si, ri] = max(sc[si, ri], z[i])
        
        return sc
    
    def make_ring_key(self, sc):
        """Ring key: mean height of each ring."""
        return np.mean(sc, axis=0)  # (n_rings,)
    
    def add_to_database(self, point_cloud):
        """Add a scan to the database."""
        sc = self.make_scan_context(point_cloud)
        rk = self.make_ring_key(sc)
        self.database.append(sc)
        self.ring_keys.append(rk)
    
    def query(self, point_cloud, top_k=5, n_candidates=20):
        """
        Retrieve the database scans most similar to the query scan.
        """
        sc_query = self.make_scan_context(point_cloud)
        rk_query = self.make_ring_key(sc_query)
        
        # Stage 1: Candidate selection via ring key
        rk_dists = [np.linalg.norm(rk_query - rk) for rk in self.ring_keys]
        candidate_indices = np.argsort(rk_dists)[:n_candidates]
        
        # Stage 2: Scan Context row-shift matching
        scores = []
        for idx in candidate_indices:
            sc_db = self.database[idx]
            min_dist = float('inf')
            for shift in range(self.n_sectors):
                sc_shifted = np.roll(sc_db, shift, axis=0)
                # Mean of per-sector (row) cosine distances — the distance defined in the original paper
                num = np.sum(sc_query * sc_shifted, axis=1)
                den = np.linalg.norm(sc_query, axis=1) * np.linalg.norm(sc_shifted, axis=1) + 1e-9
                dist = np.mean(1.0 - num / den)
                min_dist = min(min_dist, dist)
            scores.append((idx, min_dist))
        
        scores.sort(key=lambda x: x[1])
        return scores[:top_k]
```

Building on this design, **[Scan Context++](https://arxiv.org/abs/2109.13494)** extends structural descriptors to handle larger heading rotations and lateral lane offsets when roll and pitch variations stay bounded, and pairs place retrieval with a 1-DOF relative alignment estimate.

### 9.3.2 M2DP and ESF

Before Scan Context, several handcrafted 3D global descriptors were proposed:

- **M2DP (He et al., 2016)** projects a point cloud onto multiple 2D planes at different orientations to build point-density signature matrices, then compresses them via singular value decomposition (SVD) into a 192-dimensional descriptor.
- **ESF (Ensemble of Shape Functions)** summarizes 3D shape using histograms of distance, angle, and area-ratio distributions among randomly sampled points.

Compared with Scan Context, both preserve less relative spatial layout, but they build rotation invariance directly into a short descriptor vector for low comparison cost.

### 9.3.3 Learning-based: PointNetVLAD

Following NetVLAD's success with cameras, **[PointNetVLAD (Uy & Lee, 2018)](https://arxiv.org/abs/1804.03492)** brought end-to-end learning to 3D point clouds by combining a PointNet backbone for per-point features with a NetVLAD layer for global descriptor aggregation. Training uses lazy triplet and lazy quadruplet losses that tighten the margin between the hardest positive ($p^+$) and the hardest negative ($p^-$):

$$
\mathcal{L} = \max(0, m + \max_{p^+} d(q, p^+) - \min_{p^-} d(q, p^-))
$$

Because PointNet processes each point independently before global pooling, however, it has limited ability to capture fine local geometric structure among neighboring points.

### 9.3.4 MinkLoc3D

To address PointNet's inability to model local neighborhood geometry, **[MinkLoc3D (Komorowski, 2021)](https://arxiv.org/abs/2011.04530)** ([code](https://github.com/jac99/MinkLoc3D)) converts point clouds into a sparse voxel grid and applies sparse 3D convolutions via the Minkowski Engine. This builds dense geometric context across neighboring 3D regions, followed by lightweight Generalized Mean (GeM) pooling instead of VLAD to produce the global descriptor.

### 9.3.5 OverlapTransformer: Range-Image-Based

Instead of 3D sparse convolutions, another line of work unfolds LiDAR's physical acquisition geometry into 2D images for faster inference. **[OverlapTransformer (Ma et al., 2022)](https://arxiv.org/abs/2203.03397)** converts a rotating LiDAR scan into a 2D **range image** of size $(h, w)$, where $h$ is the laser beam count and $w$ is horizontal angular resolution. A lightweight CNN extracts local feature maps, a Transformer encoder captures global context across azimuth columns, and a NetVLAD layer aggregates them into a global descriptor. In the paper (RA-L/IROS 2022), the authors report extracting yaw-invariant descriptors within 2 ms per frame.

Earlier work from the same group, **[OverlapNet](https://github.com/PRBonn/OverlapNet)**, also takes range images as input to predict both scan overlap and relative yaw angle between scan pairs.

### 9.3.6 BEV-Based Methods

Whereas range images follow cylindrical sensor projection, another approach projects 3D point clouds orthogonally from above into a 2D Bird's Eye View (BEV) image so standard 2D image retrieval techniques can be applied directly. For example, **BEVPlace** converts point clouds into BEV images and extracts NetVLAD-style global descriptors to compare road and building layouts.

---

## 9.4 Cross-Modal Place Recognition

Sections 9.2 and 9.3 assumed that the sensor used to build the map matches the sensor used for localization. In practical robot deployments, however, the sensor configurations at mapping time and query time often differ.

### 9.4.1 Why Cross-Modal PR Is Needed

Single-modality retrieval cannot solve scenarios such as the following:
- A low-cost camera-only robot or vehicle localizing against a high-precision map previously built by a high-end LiDAR
- An autonomous car equipped with LiDAR+Camera and a camera-only delivery robot verifying that they share the same location
- An aerial camera drone relocalizing inside a ground vehicle's LiDAR map

Bridging observations from different sensors into a shared location is the task of **cross-modal place recognition**.

### 9.4.2 Domain Gap in Cross-Modal PR

Cross-modal PR is challenging because LiDAR point clouds and camera images differ fundamentally in both physical information and data structure:

| Property | LiDAR point cloud | Camera image |
|------|---------------------|-------------|
| Data structure | Unstructured 3D point set | Structured 2D grid |
| Information | Geometry | Appearance |
| Illumination dependence | Low | Very high |
| Texture | None | Rich |
| Density | Point spacing grows with range (density per unit surface area falls with the square of range and also depends on incidence angle) | Uniform in the image plane |

This mismatch in representation and sensing properties, known as the **domain gap**, pushes descriptors from a LiDAR encoder and a camera encoder apart even when observing the exact same place.

### 9.4.3 (LC)²: LiDAR-Camera Cross-Modal PR

**[(LC)² (Lee et al., RA-L 2023)](https://arxiv.org/abs/2304.08660)** avoids forcing raw 2D RGB images and 3D point clouds directly into one space, instead aligning both modalities through an intermediate **2.5D depth image** representation. LiDAR scans are converted into range images and stereo or monocular camera images into disparity images so both pass through modality-specific encoders as 2.5D geometric inputs.

Training proceeds in two stages. In Stage 1, both encoders are trained from scratch using an overlap-weighted contrastive loss so LiDAR depth and camera disparity representations from the same place converge in embedding space. In Stage 2, the pooling layer is replaced with NetVLAD and the network is fine-tuned with a triplet margin loss to sharpen retrieval discrimination. The resulting matches feed directly into the pose graph as loop factors. The equation below omits the overlap-weight term from Stage 1's contrastive loss to show the underlying structure:

$$
\mathcal{L}_{\text{contrastive}} = \sum_{(l, c) \in \mathcal{P}^+} \| \mathbf{f}_L(l) - \mathbf{f}_C(c) \|^2 + \sum_{(l, c) \in \mathcal{P}^-} \max(0, m - \| \mathbf{f}_L(l) - \mathbf{f}_C(c) \|)^2
$$

Here $\mathbf{f}_L$ is the LiDAR encoder, $\mathbf{f}_C$ is the camera encoder, and $\mathcal{P}^+$ and $\mathcal{P}^-$ denote positive and negative cross-modal pairs from matching and distinct locations.

### 9.4.4 ModaLink

In contrast to (LC)²'s intermediate depth conversion, **[ModaLink (Xie et al., IROS 2024)](https://arxiv.org/abs/2403.18762)** focuses on fast, lightweight direct retrieval of large-scale LiDAR point-cloud databases from camera images.

### 9.4.5 Modality-Agnostic Descriptor Approach

Beyond pairing specific sensor combinations directly, a more general goal is to construct **modality-agnostic descriptors** that produce the same vector for a given place regardless of which sensor observed it. Research along this line follows three main directions:

- **Knowledge Distillation**: A multimodal descriptor (such as LiDAR+Camera) serves as a teacher, distilling its embedding space into a lightweight student network that uses only a camera or only LiDAR.
- **Canonical Representation**: Observations from any sensor are converted into a shared canonical layout, such as a BEV grid or semantic layout, before comparison.
- **Foundation-Model-Based**: [DXPR (Han et al., arXiv 2026)](https://arxiv.org/abs/2609.09005) converts both camera images and LiDAR scans into depth images and shares a single vision foundation model backbone to learn a common global descriptor for both sensors.

---

## 9.5 Multi-Session & Long-Term Place Recognition

Even after aligning sensor modalities, time remains a variable: a single day or a change of seasons can make the same place look entirely different.

### 9.5.1 Challenges of Long-Term VPR

During long-term robot operation, a location's appearance changes continuously. Day-to-night transitions invert scene contrast through shadows and artificial lighting, while leafy summer street trees become bare branches or snow-covered contours in winter. Visibility shifts between clear skies and fog, alongside permanent structural changes such as construction, demolition, and roadwork, push descriptors of the same place apart and degrade retrieval recall.

### 9.5.2 Strategies for Seasonal/Time-of-Day/Weather Changes

Four main strategies help mitigate appearance drift over time and weather:

- **Multi-condition training data**: Train descriptors on images of the same places captured across varied times of day and weather conditions, as NetVLAD did with multi-year Google Street View Time Machine imagery.
- **Domain-invariant features**: Extract structural cues less sensitive to lighting. Semantic segmentation maps capturing the layout of buildings, roads, and sky are relatively robust to illumination shifts, though in severe night or backlighting where the segmenter itself fails, the label map degrades as well.
- **Foundation-model features**: As shown in AnyLoc (§9.2.4), large-scale self-supervised DINOv2 features preserve higher recall across day-night and seasonal changes than earlier specialized VPR models.
- **Sequence matching**: Even when single-frame visual similarity drops, matching sequences of consecutive frames as in SeqSLAM absorbs frame-level appearance swings.

### 9.5.3 Map Update Strategies

Because the environment itself changes physically, a map cannot be built once and frozen; long-term systems update their place databases as revisits arrive:

- **Experience-based maps**: Store multiple observations of the same place across different times of day and seasons rather than discarding older ones, querying against the past experience closest to current conditions. This handles condition shifts well, though map storage and search scope grow over long deployments.
- **Adaptive descriptors**: Blend newly verified observations incrementally into existing descriptors, for example via an exponential moving average, to track current appearance.
- **Change detection**: When permanent structural changes such as building demolition are detected, invalidate stale map entries in that area and rebuild them.

### 9.5.4 Lifelong Place Recognition

For a robot to remember places across its operational lifetime in a city or campus without memory and search latency growing unboundedly, it must compress and curate stored information. Systems must gracefully forget outdated observations while absorbing new environmental changes without catastrophically forgetting prior knowledge, connecting place recognition directly to continual and incremental learning.

---

## 9.6 Geometric Verification & Re-ranking

Global descriptor retrieval serves only as a fast first-stage filter for visually or geometrically similar candidates. Along repetitive tree-lined roads or similar office corridors, distinct places frequently produce close descriptors, a failure known as perceptual aliasing. Before inserting a loop constraint into the pose graph, local features or 3D point clouds must be registered directly to verify geometric consistency.

### 9.6.1 PnP + RANSAC (Visual)

Camera-based candidates undergo three steps of geometric verification:

1. **Local Feature Matching**: Match local features between the query and candidate images using methods such as SuperPoint+LightGlue or ORB with brute-force matching.
2. **2D-3D PnP Pose Estimation**: Pair 3D map points linked to the candidate's keypoints with the query's 2D keypoints to form 2D-3D correspondences, then solve **Perspective-n-Point (PnP)** to estimate the camera pose. When the 3D points lie in the global map frame, PnP returns the query camera's map-frame pose directly, so the relative pose to the candidate is obtained by composing it with the candidate keyframe's known pose.
3. **RANSAC Inlier Check**: Run this estimation inside a **RANSAC** loop to filter out outlier correspondences, accepting a true loop only when the surviving inlier count exceeds a threshold.

```python
import numpy as np

def geometric_verification_visual(query_keypoints, db_keypoints_3d, 
                                    K, ransac_threshold=5.0,
                                    min_inliers=30):
    """
    Visual geometric verification: PnP + RANSAC.
    
    query_keypoints: (N, 2) — 2D keypoints in the query image
    db_keypoints_3d: (N, 3) — matched 3D points from the database
    K: (3, 3) — camera intrinsic parameters
    """
    import cv2
    
    # Estimate camera pose via PnP + RANSAC
    success, rvec, tvec, inliers = cv2.solvePnPRansac(
        db_keypoints_3d.astype(np.float32),
        query_keypoints.astype(np.float32),
        K.astype(np.float32),
        distCoeffs=None,
        reprojectionError=ransac_threshold,
        confidence=0.99,
        iterationsCount=1000
    )
    
    if not success or inliers is None:
        return False, None, 0
    
    n_inliers = len(inliers)
    is_verified = n_inliers >= min_inliers
    
    # solvePnP's (rvec, tvec) is the transform from the 3D-point frame to the camera.
    # If the 3D points are in the map frame, T is the map→query-camera transform, and the relative
    # pose to the candidate must be obtained by composing it with the candidate's pose.
    R, _ = cv2.Rodrigues(rvec)
    T = np.eye(4)
    T[:3, :3] = R
    T[:3, 3] = tvec.flatten()
    
    return is_verified, T, n_inliers
```

### 9.6.2 3D-3D Registration (LiDAR)

For LiDAR candidates, verification measures rigid-body alignment quality directly in 3D space rather than via 2D projection:

1. **3D-3D Correspondence Search**: Find 3D-3D correspondences between the two point clouds using methods such as FPFH, FCGF, or GeoTransformer.
2. **Initial Relative Transform Estimation**: Estimate an initial relative transformation with **RANSAC**, or solve it directly from correspondence confidence without RANSAC as in GeoTransformer (§5.8.5), which finds reliable correspondences even when scan overlap is narrow.
3. **ICP Refinement and Verification**: Refine this initial transform coarse-to-fine with **ICP**, and accept or reject the candidate based on the fraction of points aligned within a distance threshold (`fitness`):

```python
def geometric_verification_lidar(query_cloud, db_cloud, 
                                   voxel_size=0.5, 
                                   distance_threshold=0.5,
                                   fitness_threshold=0.3):
    """
    LiDAR geometric verification: FPFH + RANSAC + ICP.
    """
    import open3d as o3d
    
    # Downsample
    q_down = query_cloud.voxel_down_sample(voxel_size)
    d_down = db_cloud.voxel_down_sample(voxel_size)
    
    # Normal estimation
    q_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30))
    d_down.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*2, max_nn=30))
    
    # FPFH feature extraction
    q_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        q_down, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*5, max_nn=100))
    d_fpfh = o3d.pipelines.registration.compute_fpfh_feature(
        d_down, o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size*5, max_nn=100))
    
    # RANSAC-based registration
    result_ransac = o3d.pipelines.registration.registration_ransac_based_on_feature_matching(
        q_down, d_down, q_fpfh, d_fpfh,
        mutual_filter=True,
        max_correspondence_distance=distance_threshold * 2,
        estimation_method=o3d.pipelines.registration.TransformationEstimationPointToPoint(),
        ransac_n=3,
        criteria=o3d.pipelines.registration.RANSACConvergenceCriteria(100000, 0.999)
    )
    
    # ICP refinement
    result_icp = o3d.pipelines.registration.registration_icp(
        q_down, d_down,
        distance_threshold,
        result_ransac.transformation,
        o3d.pipelines.registration.TransformationEstimationPointToPlane()
    )
    
    is_verified = result_icp.fitness > fitness_threshold
    
    return is_verified, result_icp.transformation, result_icp.fitness
```

### 9.6.3 Spatial Re-ranking

Running full geometric verification on every candidate is expensive, so systems often re-rank the descriptor candidate list using spatial and geometric cues first:

- **Spatial proximity prior**: Candidates near the robot's current SLAM pose estimate receive higher priority, though this is valid only while odometry drift remains small.
- **Inlier-count re-ranking**: Candidates with more surviving inliers after initial feature matching or lightweight geometric estimation are ranked higher.
- **Pose consistency check**: The relative pose obtained from registration is compared against accumulated odometry. Using Mahalanobis distance normalized by the odometry covariance rather than Euclidean distance is essential, because genuine long loops naturally accumulate drift proportional to loop length; ignoring uncertainty magnitude would discard the very long-loop candidates needed most.

---

## 9.7 Foundation-Model, Semantic, and 4D Radar Place Recognition

Recent place recognition research moves beyond raw pixel and point descriptors to draw on the representational power of general-purpose foundation models, semantic scene layout, and all-weather radar sensors.

### 9.7.1 Foundation-Model-Based PR

Current VPR research pursues both domain-specific fine-tuning and zero-shot reuse of foundation models as in AnyLoc. AnyLoc relies on DINOv2 ViT-g, which has 1.1 billion parameters and is too heavy for real-time execution on embedded robot hardware, so practical work favors lighter backbones and partial fine-tuning. For instance, SALAD (§9.7.4) improves performance by fine-tuning only the last four blocks of the much smaller DINOv2 ViT-B. EffoVPR (§9.7.4), by contrast, uses internal self-attention features of foundation models for re-ranking without extra training.

### 9.7.2 Semantic Place Recognition

Rather than relying on pixel intensities or local point distributions, semantic place recognition describes locations by objects and their spatial layout, such as "a large tree beside a red building." Approaches compare the spatial arrangement of semantic segmentation maps, build scene graphs from object detections, or retrieve places from natural-language queries with CLIP. Because semantic labels such as "tree" remain unchanged even when leaf color shifts, these representations resist seasonal and lighting changes. However, segmentation errors directly corrupt the place signature, and visually repetitive neighborhoods with similar layouts remain hard to separate.

### 9.7.3 4D Radar Place Recognition

As 4D imaging radar with elevation resolution becomes more common, radar place recognition has gained traction. Methods encode 4D radar point clouds into Scan Context variants, extract global descriptors from range-Doppler images with CNNs, or perform cross-modal retrieval between radar and cameras. Radar offers a fallback when rain, snow, or fog degrades both cameras and LiDAR simultaneously, though sparse point clouds and coarse angular resolution still limit fine geometric discrimination.

### 9.7.4 Recent Research (2024–2025)

- **[SALAD (Izquierdo & Civera, 2024)](https://arxiv.org/abs/2311.15937)**: Reformulates NetVLAD's soft assignment as an optimal transport problem and introduces a "dustbin" cluster to discard uninformative features such as sky and road surfaces. The paper (CVPR 2024) reports that this single-stage model, built on a fine-tuned DINOv2 backbone, outperforms both earlier single-stage methods and two-stage methods with geometric re-ranking on public VPR benchmarks.
- **[EffoVPR (Tzachor et al., ICLR 2025)](https://arxiv.org/abs/2405.18065)**: Uses internal features from self-attention layers of foundation models such as DINOv2 directly for re-ranking without additional training. According to the paper, global features pooled from internal ViT layers maintain strong retrieval accuracy even when compressed to 128 dimensions.

### 9.7.5 Technical Lineage Summary

Tracing the visual, LiDAR, and cross-modal place recognition lineages together shows how each generation overcame the limitations of its predecessor:

```
Visual Place Recognition lineage:

Sivic (2003) Video Google [BoW]
    ↓ quantization → residual
Jégou (2010) VLAD
    ↓ hand-crafted → CNN end-to-end
Arandjelović (2016) NetVLAD [triplet, soft-assignment]
    ↓ triplet → classification
Berton (2022) CosPlace, (2023) EigenPlaces
    ↓ VPR-specific → Foundation Model
Keetha (2024) AnyLoc [DINOv2 + VLAD, zero-shot]
    ↓ assignment optimization + FM fine-tuning
Izquierdo (2024) SALAD [optimal transport + DINOv2]

LiDAR Place Recognition lineage:

Kim (2018) Scan Context [handcrafted, spatial]
    ↓ handcrafted → learned
Uy (2018) PointNetVLAD [PointNet + NetVLAD]
    ↓ PointNet → sparse convolution
Komorowski (2021) MinkLoc3D [sparse conv + GeM]
    ↓ 3D point → 2D range image
Ma (2022) OverlapTransformer [range image + transformer]

Cross-Modal:
Lee (2023) (LC)² [LiDAR range image ↔ Camera disparity]
```

Once place recognition and geometric verification produce a relative pose estimate confirming that the robot has returned to a past keyframe, that constraint must be added to the SLAM graph to correct accumulated trajectory and map drift. Registering loop constraints, defending against false positives, and optimizing the global pose graph follow in Chapter 10 (→ Chapter 10).
